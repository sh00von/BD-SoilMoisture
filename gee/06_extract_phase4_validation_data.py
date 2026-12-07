"""
06_extract_phase4_validation_data.py — Phase 4A: Extract Independent Validation Datasets
BD-SoilMoisture (v2 — Q1 Peer-Review Hardened)

Extracts TWO independent validation bundles from GEE (NEVER used in model training!):
  1. Multi-Model Collocation Reference Cube (2016-2025, 230 x 16-day S1 cycle windows,
     regular 53 x 69 9-km grid, strictly matched to 00:00 UTC = 06:00 BST):
       - ERA5-Land HOURLY (00:00 UTC, 0-7 cm, m3/m3)
       - GLDAS-Noah T3H   (00:00 UTC, 0-10 cm, SoilMoi0_10cm_inst / 100 -> m3/m3)
       - NCEP CFSv2 FOR6H (00:00 UTC, 0-5 cm, m3/m3)
       - SMAP L4 SPL4SMGP/008 (00:00-03:00 UTC, 0-5 cm sm_surface, m3/m3)
  2. Independent Sub-9-km (0.01 deg, 475 x 620) Optical & Thermal Moisture Proxies (2023):
       - Sentinel-2 SR (cloud-masked via SCL) NDMI & OPTRAM STR (Sadeghi et al., 2017)
       - Landsat-8/9 C02 L2 (cloud-masked via QA_PIXEL) Surface Temp (ST_B10) & NDVI -> TVDI
     for Feb 2023 (Boro irrigation), May 2023 (pre-monsoon dry), and Nov 2023 (post-monsoon).

Outputs:
  - data/interim/validation/collocation_refs_YYYY.npz (2016..2025)
  - data/interim/validation/sub9km_optical_thermal_2023.npz
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import datetime as dt
import json
import time
from pathlib import Path

import ee
import numpy as np
import rasterio
import yaml

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))
OUT_DIR = ROOT / "data" / "interim" / "validation"
OUT_DIR.mkdir(parents=True, exist_ok=True)

GRID_9KM = {"crs": "EPSG:4326", "dx": 0.09, "dy": -0.09, "x0": 88.00, "y0": 26.71, "width": 53, "height": 69}
W1 = int(CFG["spatial_grid"]["width"])
H1 = int(CFG["spatial_grid"]["height"])
DX1 = float(CFG["spatial_grid"]["crs_transform"][0])
X01 = float(CFG["spatial_grid"]["crs_transform"][2])
DY1 = float(CFG["spatial_grid"]["crs_transform"][4])
Y01 = float(CFG["spatial_grid"]["crs_transform"][5])


def safe_ic_mean(ic: ee.ImageCollection, band: str, out_name: str, scale: float = 1.0) -> ee.Image:
    empty = ee.Image.constant(-9999.0).rename(out_name).toFloat().updateMask(ee.Image(0))
    return ee.Image(
        ee.Algorithms.If(
            ic.size().gt(0),
            ic.select([band]).mean().multiply(scale).rename(out_name).toFloat(),
            empty,
        )
    )


def compute_9km_retry(img: ee.Image, n_bands: int, max_retries: int = 4) -> np.ndarray:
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
    last_err = None
    for att in range(1, max_retries + 1):
        try:
            raw = ee.data.computePixels(req)
            with rasterio.MemoryFile(raw) as mem:
                with mem.open() as src:
                    arr = src.read()
            if arr.shape != (n_bands, GRID_9KM["height"], GRID_9KM["width"]):
                raise ValueError(f"Bad shape {arr.shape}")
            return np.where((arr <= -9000.0) | ~np.isfinite(arr), np.nan, arr).astype(np.float32)
        except Exception as exc:
            last_err = exc
            time.sleep(2.0 * att)
    raise RuntimeError(f"computePixels failed: {last_err}")


def compute_tiled_1km(img: ee.Image, n_bands: int, n_tx: int = 3, n_ty: int = 3, max_retries: int = 4) -> np.ndarray:
    xs = np.linspace(0, W1, n_tx + 1, dtype=int)
    ys = np.linspace(0, H1, n_ty + 1, dtype=int)
    specs = [(int(ys[iy]), int(ys[iy + 1]), int(xs[ix]), int(xs[ix + 1])) for iy in range(n_ty) for ix in range(n_tx)]
    expr = img.unmask(-9999.0).toFloat()

    def fetch(spec: tuple[int, int, int, int]) -> tuple[tuple[int, int, int, int], np.ndarray]:
        r0, r1, c0, c1 = spec
        req = {
            "expression": expr,
            "fileFormat": "GEO_TIFF",
            "grid": {
                "dimensions": {"width": c1 - c0, "height": r1 - r0},
                "affineTransform": {
                    "scaleX": DX1,
                    "shearX": 0.0,
                    "translateX": X01 + c0 * DX1,
                    "shearY": 0.0,
                    "scaleY": DY1,
                    "translateY": Y01 + r0 * DY1,
                },
                "crsCode": "EPSG:4326",
            },
        }
        last_err = None
        for att in range(1, max_retries + 1):
            try:
                raw = ee.data.computePixels(req)
                with rasterio.MemoryFile(raw) as mem:
                    with mem.open() as src:
                        arr = src.read()
                arr = np.where((arr <= -9000.0) | ~np.isfinite(arr), np.nan, arr).astype(np.float32)
                return spec, arr
            except Exception as exc:
                last_err = exc
                time.sleep(2.0 * att)
        raise RuntimeError(f"Tile {spec} failed: {last_err}")

    mosaic = np.full((n_bands, H1, W1), np.nan, dtype=np.float32)
    with ThreadPoolExecutor(max_workers=6) as pool:
        for (r0, r1, c0, c1), tile in pool.map(fetch, specs):
            mosaic[:, r0:r1, c0:c1] = tile
    return mosaic


def get_16day_windows(year: int) -> list[tuple[str, str, int]]:
    start = dt.date(year, 1, 1)
    end = dt.date(year + 1, 1, 1)
    wins = []
    for k in range(23):
        w0 = start + dt.timedelta(days=16 * k)
        w1 = min(w0 + dt.timedelta(days=16), end)
        doy = (w0 - start).days + max(1, (w1 - w0).days // 2)
        wins.append((w0.isoformat(), w1.isoformat(), doy))
    return wins


def extract_collocation_refs() -> None:
    """Extract 2016-2025 16-day 9-km ERA5-Land, GLDAS-Noah, CFSv2 & SMAP-L4 at 00:00 UTC."""
    print("[Phase 4A.1] Extracting 2016-2025 9-km collocation references (00:00 UTC)...")
    for yr in range(2016, 2026):
        out_p = OUT_DIR / f"collocation_refs_{yr}.npz"
        if out_p.exists():
            print(f"  [CACHED] {out_p.name}")
            continue
        ty = time.time()
        wins = get_16day_windows(yr)

        def fetch_one(args: tuple[int, str, str, int]) -> tuple[int, np.ndarray]:
            idx, d0, d1, _ = args
            era5 = safe_ic_mean(
                ee.ImageCollection("ECMWF/ERA5_LAND/HOURLY")
                .filterDate(d0, d1)
                .filter(ee.Filter.calendarRange(0, 0, "hour")),
                "volumetric_soil_water_layer_1",
                "era5",
                1.0,
            )
            gldas = safe_ic_mean(
                ee.ImageCollection("NASA/GLDAS/V021/NOAH/G025/T3H")
                .filterDate(d0, d1)
                .filter(ee.Filter.calendarRange(0, 0, "hour")),
                "SoilMoi0_10cm_inst",
                "gldas",
                0.01,  # kg m-2 over 0-10 cm -> m3 m-3!
            )
            cfsv2 = safe_ic_mean(
                ee.ImageCollection("NOAA/CFSV2/FOR6H_HARMONIZED")
                .filterDate(d0, d1)
                .filter(ee.Filter.calendarRange(0, 0, "hour")),
                "Volumetric_Soil_Moisture_Content_depth_below_surface_layer_5_cm",
                "cfsv2",
                1.0,
            )
            smap_l4 = safe_ic_mean(
                ee.ImageCollection("NASA/SMAP/SPL4SMGP/008")
                .filterDate(d0, d1)
                .filter(ee.Filter.calendarRange(0, 3, "hour")),
                "sm_surface",
                "smap_l4",
                1.0,
            )
            return idx, compute_9km_retry(ee.Image.cat([era5, gldas, cfsv2, smap_l4]), n_bands=4)

        arr = np.full((len(wins), 4, GRID_9KM["height"], GRID_9KM["width"]), np.nan, dtype=np.float32)
        with ThreadPoolExecutor(max_workers=6) as pool:
            for idx, data in pool.map(fetch_one, [(i, d0, d1, doy) for i, (d0, d1, doy) in enumerate(wins)]):
                arr[idx] = data

        np.savez_compressed(
            out_p,
            data=arr,
            dates_start=np.array([w[0] for w in wins]),
            dates_end=np.array([w[1] for w in wins]),
            doys=np.array([w[2] for w in wins], dtype=np.int16),
            bands=np.array(["era5_00z", "gldas_00z", "cfsv2_00z", "smap_l4_00z"]),
        )
        print(f"  [OK] {yr} collocation refs saved in {time.time() - ty:.1f}s")


def extract_sub9km_optical_thermal_2023() -> None:
    """Extract independent 0.01 deg Sentinel-2 NDMI/OPTRAM-STR & Landsat-8/9 LST/NDVI for 2023."""
    out_p = OUT_DIR / "sub9km_optical_thermal_2023.npz"
    if out_p.exists():
        print(f"[Phase 4A.2] Cached independent 0.01 deg proxies -> {out_p.name}")
        return

    print("\n[Phase 4A.2] Extracting independent 0.01 deg Sentinel-2 (NDMI, OPTRAM STR) & Landsat-8/9 (LST, NDVI) for 2023...")
    bd_bbox = ee.Geometry.Rectangle([87.9, 20.4, 92.9, 26.8])
    windows = {
        "feb": ("2023-02-01", "2023-02-28"),
        "may": ("2023-05-01", "2023-05-31"),
        "nov": ("2023-11-01", "2023-11-30"),
    }

    def prep_s2(im: ee.Image) -> ee.Image:
        scl = im.select("SCL")
        # Keep strictly clear vegetation (4) and bare soil (5) — exclude clouds, shadows, water!
        clean = scl.eq(4).Or(scl.eq(5))
        b8a = im.select("B8A").multiply(0.0001).clamp(0.001, 1.0)
        b11 = im.select("B11").multiply(0.0001).clamp(0.001, 1.0)
        b12 = im.select("B12").multiply(0.0001).clamp(0.005, 1.0)
        ndmi = b8a.subtract(b11).divide(b8a.add(b11)).rename("s2_ndmi")
        # Sadeghi et al. (2017) OPTRAM Shortwave Infrared Transformed Reflectance STR = (1-R)^2 / (2R)
        str_idx = ee.Image(1.0).subtract(b12).pow(2).divide(b12.multiply(2.0)).clamp(0.0, 25.0).rename("s2_str")
        return ee.Image.cat([ndmi, str_idx]).updateMask(clean)

    def prep_ls(im: ee.Image) -> ee.Image:
        qa = im.select("QA_PIXEL").toInt()
        # Exclude dilated cloud (bit 1), cirrus (bit 2), cloud (bit 3), cloud shadow (bit 4), water (bit 7)
        clear = qa.bitwiseAnd((1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 7)).eq(0)
        nir = im.select("SR_B5").multiply(0.0000275).add(-0.2).clamp(0.001, 1.0)
        red = im.select("SR_B4").multiply(0.0000275).add(-0.2).clamp(0.001, 1.0)
        lst = im.select("ST_B10").multiply(0.00341802).add(149.0).clamp(270.0, 340.0).rename("ls_lst_k")
        ndvi = nir.subtract(red).divide(nir.add(red)).clamp(-0.2, 1.0).rename("ls_ndvi")
        return ee.Image.cat([lst, ndvi]).updateMask(clear)

    save_dict: dict[str, np.ndarray] = {}
    for key, (d0, d1) in windows.items():
        ts = time.time()
        s2_comp = (
            ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterBounds(bd_bbox)
            .filterDate(d0, d1)
            .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 40))
            .map(prep_s2)
            .median()
        )
        ls_ic = (
            ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")
            .merge(ee.ImageCollection("LANDSAT/LC09/C02/T1_L2"))
            .filterBounds(bd_bbox)
            .filterDate(d0, d1)
            .filter(ee.Filter.lt("CLOUD_COVER", 40))
            .map(prep_ls)
            .median()
        )
        img_comb = ee.Image.cat([s2_comp, ls_ic])
        arr = compute_tiled_1km(img_comb, n_bands=4, n_tx=3, n_ty=3)
        save_dict[f"{key}_s2_ndmi"] = arr[0]
        save_dict[f"{key}_s2_str"] = arr[1]
        save_dict[f"{key}_ls_lst_k"] = arr[2]
        save_dict[f"{key}_ls_ndvi"] = arr[3]
        print(f"  [OK] {key} 2023 optical/thermal 0.01 deg proxies extracted in {time.time() - ts:.1f}s")

    np.savez_compressed(out_p, **save_dict)
    print(f"[Phase 4A.2] Saved {out_p}")


def main() -> None:
    t0 = time.time()
    ee.Initialize(project=CFG["project"]["gee_project"])
    extract_collocation_refs()
    extract_sub9km_optical_thermal_2023()
    print(f"\n[Phase 4A] ALL VALIDATION EXTRACTS COMPLETE in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
