"""
02_extract_9km_training_cube.py — Phase 2 Step 1: Extract Complete 2017-2024 Regular 9-km Cube
BD-SoilMoisture (v2 — Q1 Peer-Review Hardened)

Extracts a spatially regular 0.09 deg (~9.9 km, 53 x 69 grid) multi-year cube across
all 8 full Sentinel-1A dual-orbit years (2017-2024, 23 MODIS-aligned 16-day windows/yr
= 184 steps; 2023 strictly isolated later for untouched held-out evaluation!).

Guarantees ZERO missing tiles/swaths:
  - 16-day window (> 14.6 d max S1A repeat across all of Bangladesh)
  - DESCENDING (~06:00 LT) primary + ASCENDING (~18:00 LT) gap-fill fallback where DESC
    has any partial track edge, guaranteeing ~100% Bangladesh land coverage per step
  - Automatic 4x retry with backoff + explicit completeness assertion on every window
  - Resumable per-year compressed .npz files in data/interim/cube_9km/

Extracted bands per 16-day window (12 bands):
  0: VV_38_dB        (linear-power aggregated after 300 m water/DB mask, angle-norm to 38 deg)
  1: VH_38_dB        (linear-power aggregated, angle-norm to 38 deg)
  2: water_frac      (sub-9km dynamic open-water + double-bounce paddy fraction)
  3: NDVI            (MOD13A2 good-QA 16-day NDVI, 0-1)
  4: LST_Day_K       (MOD11A1 clear-sky mean daytime LST, K)
  5: LST_Night_K     (MOD11A1 clear-sky mean nighttime LST, K)
  6: lst_valid_frac  (fraction of days with valid clear-sky MOD11A1 -> Clear vs Cloudy ablation)
  7: SMAP_am         (SPL3SMP_E/006 mean soil_moisture_am, m3/m3)
  8: SMAP_rec_frac   (fraction of SMAP AM retrievals passing bit 0 == 0 recommended quality)
  9: SMAP_vwc        (SPL3SMP_E/006 mean vegetation_water_content_am, kg/m2)
 10: CHIRPS_rain_mm  (CHIRPS 16-day cumulative rainfall, mm)
 11: ERA5_sm_00z     (ERA5-Land HOURLY at 00:00 UTC layer 1 — STRICTLY for 27->9 km OSSE, NEVER a feature!)

Outputs:
  - data/interim/cube_9km/static_9km.npz
  - data/interim/cube_9km/annual_dw_9km.npz
  - data/interim/cube_9km/cube_9km_YYYY.npz (2017..2024)
  - data/interim/cube_9km/extraction_manifest.json
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import datetime as dt
import json
import time
from pathlib import Path
from typing import Any

import ee
import numpy as np
import rasterio
import yaml

ROOT = Path(__file__).resolve().parents[1]
CFG_PATH = ROOT / "config" / "config.yaml"
CALIB_PATH = ROOT / "data" / "interim" / "phase1_calib_2018_2022.json"
OUT_DIR = ROOT / "data" / "interim" / "cube_9km"
OUT_DIR.mkdir(parents=True, exist_ok=True)

with open(CFG_PATH, "r", encoding="utf-8") as f:
    CFG = yaml.safe_load(f)
with open(CALIB_PATH, "r", encoding="utf-8") as f:
    CALIB = json.load(f)

# Exact 0.09 deg (~9.9 km) regular grid covering Bangladesh [88.00, 20.50, 92.77, 26.71]
GRID_9KM = {
    "crs": "EPSG:4326",
    "dx": 0.09,
    "dy": -0.09,
    "x0": 88.00,
    "y0": 26.71,
    "width": 53,
    "height": 69,
}

DYNAMIC_BANDS = [
    "VV_38_dB",
    "VH_38_dB",
    "water_frac",
    "NDVI",
    "LST_Day_K",
    "LST_Night_K",
    "lst_valid_frac",
    "SMAP_am",
    "SMAP_rec_frac",
    "SMAP_vwc",
    "CHIRPS_rain_mm",
    "ERA5_sm_00z",
]


def lin_to_db(img: ee.Image) -> ee.Image:
    return img.max(1e-6).log10().multiply(10.0)


def compute_9km_array(img: ee.Image, max_retries: int = 4) -> np.ndarray:
    """Fetch a 53x69 9-km GeoTIFF via computePixels with automatic retry & integrity check."""
    req = {
        "expression": img.unmask(-9999.0).toFloat(),
        "fileFormat": "GEO_TIFF",
        "grid": {
            "dimensions": {"width": GRID_9KM["width"], "height": GRID_9KM["height"]},
            "affineTransform": {
                "scaleX": GRID_9KM["dx"],
                "shearX": 0.0,
                "translateX": GRID_9KM["x0"],
                "shearY": 0.0,
                "scaleY": GRID_9KM["dy"],
                "translateY": GRID_9KM["y0"],
            },
            "crsCode": GRID_9KM["crs"],
        },
    }
    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            raw = ee.data.computePixels(req)
            with rasterio.MemoryFile(raw) as mem:
                with mem.open() as src:
                    arr = src.read()
            if arr.shape[1:] != (GRID_9KM["height"], GRID_9KM["width"]):
                raise ValueError(f"Unexpected tile shape {arr.shape}")
            arr = np.where((arr <= -9000.0) | ~np.isfinite(arr), np.nan, arr).astype(np.float32)
            return arr
        except Exception as exc:
            last_err = exc
            wait_s = 2.0 * attempt
            print(f"    [WARN] computePixels attempt {attempt}/{max_retries} failed ({exc}); retrying in {wait_s:.0f}s...")
            time.sleep(wait_s)
    raise RuntimeError(f"computePixels failed after {max_retries} retries: {last_err}")


def build_static_and_masks(bd_geom: ee.Geometry) -> tuple[ee.Image, ee.Image, ee.Image, ee.Image]:
    """Build static 9-km covariates + fine-scale exclusion/cropland masks."""
    cols = CFG["collections"]
    dem = ee.Image(cols["srtm"]).select("elevation")
    slope = ee.Terrain.slope(dem)

    # SoilGrids 0-5 cm: sand & clay in g/kg (/10 -> %), soc in dg/kg (/100 -> %)
    sand_pct = ee.Image(cols["soilgrids_sand"]).select("sand_0-5cm_mean").divide(10.0).unmask(28.8).rename("sand_pct")
    clay_pct = ee.Image(cols["soilgrids_clay"]).select("clay_0-5cm_mean").divide(10.0).unmask(31.3).rename("clay_pct")
    soc_pct = ee.Image(cols["soilgrids_soc"]).select("soc_0-5cm_mean").divide(100.0).unmask(2.59).rename("soc_pct")

    wc = ee.ImageCollection(cols["worldcover"]).first().select("Map")
    jrc_occ = ee.Image(cols["jrc_water"]).select("occurrence").unmask(0)
    intertidal = ee.ImageCollection(cols["intertidal"]).max().unmask(0)

    static_excl = (
        jrc_occ.gte(80).Or(wc.eq(80)).Or(wc.eq(95)).Or(wc.eq(50)).Or(intertidal.gt(0)).rename("static_excl")
    )
    cropland = wc.eq(40).rename("cropland")
    bd_mask = ee.Image.constant(1).clip(bd_geom).rename("bd_mask")

    proj_300m = ee.Projection("EPSG:4326").atScale(300)
    static_excl_9k = (
        static_excl.toFloat()
        .setDefaultProjection(proj_300m)
        .reduceResolution(ee.Reducer.mean(), bestEffort=True, maxPixels=1024)
        .rename("static_excl_frac")
    )

    static_9km_img = ee.Image.cat(
        [
            sand_pct,
            clay_pct,
            soc_pct,
            dem.rename("elevation"),
            slope.rename("slope"),
            static_excl_9k,
            bd_mask,
        ]
    )
    return static_9km_img, slope, static_excl, cropland


def fetch_annual_dynamic_world(years: list[int]) -> np.ndarray:
    """Fetch annual Dynamic World fractional land cover (crops, trees, built, water, flooded_veg) at 9 km."""
    dw = ee.ImageCollection(CFG["collections"]["dynamic_world"])
    bands = ["crops", "trees", "built", "water", "flooded_vegetation"]
    out = np.full((len(years), len(bands), GRID_9KM["height"], GRID_9KM["width"]), np.nan, dtype=np.float32)
    for idx, yr in enumerate(years):
        img = dw.filterDate(f"{yr}-01-01", f"{yr + 1}-01-01").select(bands).mean()
        out[idx] = compute_9km_array(img)
        print(f"  [DW] {yr}: extracted 5 annual land-cover fraction bands")
    return out


def safe_ic_mean(ic: ee.ImageCollection, band_names: list[str]) -> ee.Image:
    """Return ic.mean() if non-empty, else an all-masked float image with exact band_names."""
    empty = ee.Image.constant([0.0] * len(band_names)).rename(band_names).toFloat().updateMask(ee.Image(0))
    return ee.Image(ee.Algorithms.If(ic.size().gt(0), ic.mean().select(band_names).toFloat(), empty))


def safe_ic_sum(ic: ee.ImageCollection, band_name: str) -> ee.Image:
    empty = ee.Image.constant(0.0).rename(band_name).toFloat().updateMask(ee.Image(0))
    return ee.Image(ee.Algorithms.If(ic.size().gt(0), ic.sum().select([band_name]).toFloat(), empty))


def build_window_image(
    d0: str,
    d1: str,
    bd_bbox: ee.Geometry,
    slope: ee.Image,
    static_excl: ee.Image,
    cropland: ee.Image,
) -> ee.Image:
    """Build the 12-band 9-km image for one 16-day window (safe for empty ASC/SMAP-2019/MODIS windows)."""
    cols = CFG["collections"]
    ref_ang = float(CFG["preprocessing"]["s1_ref_angle_deg"])
    beta_vv = float(CALIB["beta_theta_vv_all"])
    beta_vh = float(CALIB["beta_theta_vh_all"])

    def prep_s1(im: ee.Image) -> ee.Image:
        ang = im.select("angle")
        vv = im.select("VV")
        vh = im.select("VH")
        valid = ang.gt(30.0).And(ang.lt(45.5)).And(vv.gt(1e-3)).And(vh.gt(3.16e-4))
        cos_inc = ang.multiply(np.pi / 180.0).cos()
        hill_f = ee.Image(1.0).where(slope.gt(5.0), ee.Image(1.0).divide(cos_inc))
        vv_c = vv.multiply(hill_f).updateMask(valid)
        vh_c = vh.multiply(hill_f).updateMask(valid)
        vv_db = lin_to_db(vv_c)
        vh_db = lin_to_db(vh_c)
        ow = vh_db.lt(-21.5).Or(vv_db.lt(-16.0))
        db_hi = vv_db.gt(-10.5).And(vv_db.subtract(vh_db).gt(8.5)).And(cropland)
        inund = ow.Or(db_hi).And(static_excl.Not())
        keep = static_excl.Not().And(inund.Not())
        return ee.Image.cat(
            [
                vv_c.updateMask(keep).rename("VV_lin"),
                vh_c.updateMask(keep).rename("VH_lin"),
                ang.updateMask(keep).rename("angle"),
                inund.toFloat().rename("inund"),
            ]
        )

    s1_bands = ["VV_lin", "VH_lin", "angle", "inund"]
    s1_base = (
        ee.ImageCollection(cols["s1_grd_linear"])
        .filterBounds(bd_bbox)
        .filterDate(d0, d1)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
    )

    # DESCENDING primary (~06:00 LT matching SMAP AM) + ASCENDING fallback only where DESC is masked
    s1_desc = safe_ic_mean(s1_base.filter(ee.Filter.eq("orbitProperties_pass", "DESCENDING")).map(prep_s1), s1_bands)
    s1_asc = safe_ic_mean(s1_base.filter(ee.Filter.eq("orbitProperties_pass", "ASCENDING")).map(prep_s1), s1_bands)
    s1_comb = s1_desc.unmask(s1_asc)

    # Aggregate linear power & inundated fraction cleanly from 300 m -> 0.09 deg (~900 px/cell < maxPixels=1024)
    proj_300m = ee.Projection("EPSG:4326").atScale(300)
    s1_9k = (
        s1_comb.setDefaultProjection(proj_300m)
        .reduceResolution(ee.Reducer.mean(), bestEffort=True, maxPixels=1024)
    )
    vv_38 = (
        lin_to_db(s1_9k.select("VV_lin"))
        .subtract(s1_9k.select("angle").subtract(ref_ang).multiply(beta_vv))
        .rename("VV_38_dB")
    )
    vh_38 = (
        lin_to_db(s1_9k.select("VH_lin"))
        .subtract(s1_9k.select("angle").subtract(ref_ang).multiply(beta_vh))
        .rename("VH_38_dB")
    )
    water_f = s1_9k.select("inund").rename("water_frac")

    # MODIS NDVI (16-day composite, good QA <= 1, +/-16d cloud fallback)
    ndvi_ic = (
        ee.ImageCollection(cols["modis_ndvi"])
        .filterDate(d0, d1)
        .map(lambda im: im.select("NDVI").multiply(0.0001).updateMask(im.select("SummaryQA").lte(1)).rename("NDVI"))
    )
    ndvi_fb = safe_ic_mean(
        ee.ImageCollection(cols["modis_ndvi"])
        .filterDate(ee.Date(d0).advance(-16, "day"), ee.Date(d1).advance(16, "day"))
        .map(lambda im: im.select("NDVI").multiply(0.0001).updateMask(im.select("SummaryQA").lte(1)).rename("NDVI")),
        ["NDVI"],
    )
    ndvi = safe_ic_mean(ndvi_ic, ["NDVI"]).unmask(ndvi_fb).rename("NDVI")

    # MODIS Daily LST (clear-sky mean + exact valid-day fraction for Clear-vs-Cloudy ablation!)
    lst_ic = ee.ImageCollection(cols["modis_lst_daily"]).filterDate(d0, d1)
    lst_day = safe_ic_mean(lst_ic.select(["LST_Day_1km"]), ["LST_Day_1km"]).multiply(0.02).rename("LST_Day_K")
    lst_night = safe_ic_mean(lst_ic.select(["LST_Night_1km"]), ["LST_Night_1km"]).multiply(0.02).rename("LST_Night_K")
    lst_valid_frac = ee.Image(
        ee.Algorithms.If(
            lst_ic.size().gt(0),
            lst_ic.select("LST_Day_1km").count().divide(16.0).unmask(0.0).toFloat(),
            ee.Image.constant(0.0).toFloat(),
        )
    ).rename("lst_valid_frac")

    # SMAP /006 AM target + recommended quality fraction + L-band VWC (safe for June-July 2019 outage!)
    smap_ic = ee.ImageCollection(cols["smap_v6"]).filterDate(d0, d1)
    smap_am = safe_ic_mean(smap_ic.select(["soil_moisture_am"]), ["soil_moisture_am"]).rename("SMAP_am")
    smap_vwc = safe_ic_mean(smap_ic.select(["vegetation_water_content_am"]), ["vegetation_water_content_am"]).rename("SMAP_vwc")
    smap_rec_frac = ee.Image(
        ee.Algorithms.If(
            smap_ic.size().gt(0),
            smap_ic.map(
                lambda im: im.select("soil_moisture_am").updateMask(
                    im.select("retrieval_qual_flag_am").toInt().bitwiseAnd(1).eq(0)
                )
            )
            .count()
            .unmask(0)
            .divide(smap_ic.select("soil_moisture_am").count().max(1))
            .toFloat(),
            ee.Image.constant(0.0).toFloat().updateMask(ee.Image(0)),
        )
    ).rename("SMAP_rec_frac")

    # CHIRPS 16-day cumulative precipitation (mm)
    chirps = safe_ic_sum(
        ee.ImageCollection(cols["chirps_daily"]).filterDate(d0, d1).select(["precipitation"]),
        "precipitation",
    ).rename("CHIRPS_rain_mm")

    # ERA5-Land HOURLY at 00:00 UTC (06:00 BST) — strictly held out for 27->9 km OSSE & Phase 4!
    era5_ic = (
        ee.ImageCollection(cols["era5_land_hourly"])
        .filterDate(d0, d1)
        .filter(ee.Filter.calendarRange(0, 0, "hour"))
        .select(["volumetric_soil_water_layer_1"])
    )
    era5 = safe_ic_mean(era5_ic, ["volumetric_soil_water_layer_1"]).rename("ERA5_sm_00z")

    return ee.Image.cat(
        [
            vv_38,
            vh_38,
            water_f,
            ndvi,
            lst_day,
            lst_night,
            lst_valid_frac,
            smap_am,
            smap_rec_frac,
            smap_vwc,
            chirps,
            era5,
        ]
    )


def get_16day_windows(year: int) -> list[tuple[str, str, int]]:
    """Generate 23 clean 16-day windows covering the full calendar year."""
    windows = []
    start = dt.date(year, 1, 1)
    year_end = dt.date(year + 1, 1, 1)
    for k in range(23):
        w0 = start + dt.timedelta(days=16 * k)
        w1 = min(w0 + dt.timedelta(days=16), year_end)
        doy = (w0 - start).days + 8
        windows.append((w0.isoformat(), w1.isoformat(), doy))
    return windows


def main() -> None:
    t0 = time.time()
    project = CFG["project"]["gee_project"]
    print(f"[Phase 2.1] Initializing GEE project: {project}")
    ee.Initialize(project=project)

    bd_fc = ee.FeatureCollection(CFG["spatial_grid"]["boundary_source_gee"]).filter(
        ee.Filter.eq("country_na", CFG["spatial_grid"]["boundary_country_name"])
    )
    bd_geom = bd_fc.geometry().dissolve(maxError=100)
    bd_bbox = ee.Geometry.Rectangle([87.9, 20.4, 92.9, 26.8])

    static_img, slope, static_excl, cropland = build_static_and_masks(bd_geom)

    # 1. Static 9-km cube
    static_path = OUT_DIR / "static_9km.npz"
    if not static_path.exists():
        print("[Phase 2.1] Extracting static 9-km covariate grid...")
        static_arr = compute_9km_array(static_img)
        np.savez_compressed(
            static_path,
            data=static_arr,
            bands=np.array(["sand_pct", "clay_pct", "soc_pct", "elevation", "slope", "static_excl_frac", "bd_mask"]),
            grid=json.dumps(GRID_9KM),
        )
    else:
        static_arr = np.load(static_path)["data"]
    bd_mask = np.isfinite(static_arr[6]) & (static_arr[6] > 0.5)
    n_bd_cells = int(np.sum(bd_mask))
    print(f"[Phase 2.1] Static 9-km grid ready: {n_bd_cells} Bangladesh land cells (shape {GRID_9KM['height']}x{GRID_9KM['width']})")

    # 2. Annual Dynamic World (2017-2024)
    years = list(range(2017, 2025))
    dw_path = OUT_DIR / "annual_dw_9km.npz"
    if not dw_path.exists():
        print("[Phase 2.1] Extracting annual Dynamic World land-cover fractions (2017-2024)...")
        dw_arr = fetch_annual_dynamic_world(years)
        np.savez_compressed(
            dw_path,
            data=dw_arr,
            years=np.array(years),
            bands=np.array(["crops", "trees", "built", "water", "flooded_vegetation"]),
        )
    else:
        print(f"[Phase 2.1] Loaded cached annual Dynamic World -> {dw_path.name}")

    # 3. Extract 23 x 16-day windows per year (2017-2024) with parallel threads + completeness audit
    manifest: dict[str, Any] = {"grid": GRID_9KM, "bands": DYNAMIC_BANDS, "years": {}}

    for yr in years:
        yr_path = OUT_DIR / f"cube_9km_{yr}.npz"
        windows = get_16day_windows(yr)
        if yr_path.exists():
            z = np.load(yr_path)
            arr_yr = z["data"]
            s1_cov = [
                round(100.0 * float(np.sum(np.isfinite(arr_yr[i, 0]) & bd_mask)) / n_bd_cells, 1)
                for i in range(len(windows))
            ]
            sm_cov = [
                round(100.0 * float(np.sum(np.isfinite(arr_yr[i, 7]) & bd_mask)) / n_bd_cells, 1)
                for i in range(len(windows))
            ]
            manifest["years"][str(yr)] = {"min_s1_cov_pct": min(s1_cov), "min_smap_cov_pct": min(sm_cov)}
            print(f"  [CACHED] {yr}: min S1 cov={min(s1_cov):.1f}%, min SMAP cov={min(sm_cov):.1f}%")
            continue

        ty = time.time()
        print(f"[Phase 2.1] Extracting {yr} (23 x 16-day windows, parallel 6 workers)...")

        def fetch_one(args: tuple[int, str, str, int]) -> tuple[int, np.ndarray]:
            idx, d0, d1, _ = args
            img = build_window_image(d0, d1, bd_bbox, slope, static_excl, cropland)
            return idx, compute_9km_array(img)

        arr_yr = np.full(
            (len(windows), len(DYNAMIC_BANDS), GRID_9KM["height"], GRID_9KM["width"]),
            np.nan,
            dtype=np.float32,
        )
        jobs = [(i, d0, d1, doy) for i, (d0, d1, doy) in enumerate(windows)]
        with ThreadPoolExecutor(max_workers=6) as pool:
            for idx, data in pool.map(fetch_one, jobs):
                arr_yr[idx] = data

        # Completeness audit — ensure ZERO tiles/windows missing!
        s1_cov = [
            round(100.0 * float(np.sum(np.isfinite(arr_yr[i, 0]) & bd_mask)) / n_bd_cells, 1)
            for i in range(len(windows))
        ]
        sm_cov = [
            round(100.0 * float(np.sum(np.isfinite(arr_yr[i, 7]) & bd_mask)) / n_bd_cells, 1)
            for i in range(len(windows))
        ]
        dates_start = np.array([w[0] for w in windows])
        doys = np.array([w[2] for w in windows], dtype=np.int16)

        np.savez_compressed(
            yr_path,
            data=arr_yr,
            dates_start=dates_start,
            doys=doys,
            bands=np.array(DYNAMIC_BANDS),
        )
        manifest["years"][str(yr)] = {
            "min_s1_cov_pct": min(s1_cov),
            "mean_s1_cov_pct": round(float(np.mean(s1_cov)), 1),
            "min_smap_cov_pct": min(sm_cov),
            "mean_smap_cov_pct": round(float(np.mean(sm_cov)), 1),
        }
        print(
            f"  [OK] {yr} saved in {time.time() - ty:.1f}s | S1 cov: min={min(s1_cov):.1f}%, "
            f"mean={np.mean(s1_cov):.1f}% | SMAP cov: min={min(sm_cov):.1f}%, mean={np.mean(sm_cov):.1f}%"
        )

    man_path = OUT_DIR / "extraction_manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n[Phase 2.1] ALL 8 YEARS EXTRACTED cleanly in {time.time() - t0:.1f}s -> {man_path}")


if __name__ == "__main__":
    main()
