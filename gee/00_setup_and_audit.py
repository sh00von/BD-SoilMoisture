"""
00_setup_and_audit.py — Phase 0 GEE Setup, Collection Audit & Empirical Diagnostics
BD-SoilMoisture (v2 — Q1 Peer-Review Hardened)

Audits all GEE collections in config/config.yaml over Bangladesh:
  1. Verifies GEE auth and exports public Bangladesh boundary (USDOS/LSIB_SIMPLE/2017)
     to data/raw/bd_boundary.geojson for FAIR reproducibility.
  2. Checks exact date spans, band names, 2023 counts, and 2015-2025 counts for every
     input & validation dataset (S1_GRD_FLOAT, SMAP /006 vs /005, MODIS NDVI/LST,
     SRTM, SoilGrids sand/clay/SOC, Dynamic World, WorldCover, JRC, Intertidal,
     GPM IMERG, CHIRPS, ERA5-Land HOURLY, GLDAS-Noah).
  3. Quantifies empirical Bangladesh Sentinel-1 counts by year x platform (S1A/S1B/S1C)
     x orbit direction (DESCENDING vs ASCENDING), plus point-level revisit cadence at
     4 representative Bangladesh agro-ecological zones.
  4. Quantifies SMAP /006 retrieval_qual_flag_am coverage (% Bangladesh land passing
     recommended vs attempted) and MODIS MOD11A1 valid-pixel % in Feb 2023 (dry)
     vs Aug 2023 (peak monsoon).

Outputs:
  - data/raw/bd_boundary.geojson
  - data/interim/phase0_audit_summary.json
  - data/interim/phase0_s1_revisit_counts.csv
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import ee
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
CFG_PATH = ROOT / "config" / "config.yaml"
RAW_DIR = ROOT / "data" / "raw"
INTERIM_DIR = ROOT / "data" / "interim"
RAW_DIR.mkdir(parents=True, exist_ok=True)
INTERIM_DIR.mkdir(parents=True, exist_ok=True)

with open(CFG_PATH, "r", encoding="utf-8") as f:
    CFG = yaml.safe_load(f)


def fmt_date(ms: int | float | None) -> str | None:
    if ms is None:
        return None
    return time.strftime("%Y-%m-%d", time.gmtime(ms / 1000.0))


def audit_image_collection(
    cid: str,
    geom: ee.Geometry,
    start_all: str = "2015-01-01",
    end_all: str = "2026-12-31",
    is_single_image: bool = False,
) -> dict[str, Any]:
    """Audit availability, bands, date range, and image counts for a GEE dataset."""
    out: dict[str, Any] = {"collection_id": cid, "status": "ok"}
    try:
        if is_single_image:
            img = ee.Image(cid)
            bands = img.bandNames().getInfo()
            proj = img.select(0).projection().nominalScale().getInfo()
            out.update(
                {
                    "type": "Image",
                    "bands": bands,
                    "nominal_scale_m": round(float(proj), 2),
                }
            )
            return out

        ic = ee.ImageCollection(cid).filterBounds(geom)
        ic_all = ic.filterDate(start_all, end_all)
        first = ic.limit(1, "system:time_start", True).first()
        last = ic.limit(1, "system:time_start", False).first()

        info = ee.Dictionary(
            {
                "count_all": ic_all.size(),
                "count_2023": ic.filterDate("2023-01-01", "2024-01-01").size(),
                "first_ms": ee.Algorithms.If(first, first.get("system:time_start"), None),
                "last_ms": ee.Algorithms.If(last, last.get("system:time_start"), None),
                "bands": ee.Algorithms.If(first, first.bandNames(), []),
            }
        ).getInfo()

        out.update(
            {
                "type": "ImageCollection",
                "first_date": fmt_date(info["first_ms"]),
                "last_date": fmt_date(info["last_ms"]),
                "count_2015_2026": int(info["count_all"]),
                "count_2023": int(info["count_2023"]),
                "bands": info["bands"],
            }
        )
    except Exception as exc:
        out["status"] = "error"
        out["error"] = str(exc)
    return out


def main() -> None:
    t0 = time.time()
    project = CFG["project"]["gee_project"]
    print(f"[Phase 0] Initializing GEE project: {project}")
    ee.Initialize(project=project)

    # 1. Bangladesh national boundary (public USDOS/LSIB_SIMPLE/2017)
    bd_fc = ee.FeatureCollection(CFG["spatial_grid"]["boundary_source_gee"]).filter(
        ee.Filter.eq("country_na", CFG["spatial_grid"]["boundary_country_name"])
    )
    bd_geom = bd_fc.geometry().dissolve(maxError=100)
    bd_bbox = ee.Geometry.Rectangle(CFG["spatial_grid"]["bbox"])

    bd_geojson = bd_fc.getInfo()
    boundary_path = RAW_DIR / "bd_boundary.geojson"
    with open(boundary_path, "w", encoding="utf-8") as f:
        json.dump(bd_geojson, f)
    area_km2 = bd_geom.area(maxError=100).divide(1e6).getInfo()
    print(f"[Phase 0] Saved public Bangladesh boundary -> {boundary_path} (area = {area_km2:,.1f} km2)")

    # 2. Audit all configured GEE collections & images
    cols = CFG["collections"]
    single_images = {
        "srtm",
        "soilgrids_sand",
        "soilgrids_clay",
        "soilgrids_soc",
        "jrc_water",
    }
    print("\n[Phase 0] Auditing all GEE collections/images...")
    audit_results: dict[str, Any] = {
        "gee_project": project,
        "bd_area_km2": round(float(area_km2), 2),
        "collections": {},
    }

    for key, cid in cols.items():
        res = audit_image_collection(cid, bd_bbox, is_single_image=(key in single_images))
        audit_results["collections"][key] = res
        if res["status"] == "ok":
            if res["type"] == "Image":
                print(
                    f"  [OK] {key:18s} | {cid:42s} | scale={res['nominal_scale_m']} m | "
                    f"bands({len(res['bands'])})={res['bands'][:5]}"
                )
            else:
                print(
                    f"  [OK] {key:18s} | {cid:42s} | {res['first_date']} -> {res['last_date']} | "
                    f"2023={res['count_2023']:5d} | total={res['count_2015_2026']:6d}"
                )
        else:
            print(f"  [ERR] {key:17s} | {cid:42s} | {res['error'][:120]}")

    # 3. Empirical Bangladesh Sentinel-1 revisit audit (2015-2026 by year x platform x pass)
    print("\n[Phase 0] Auditing Sentinel-1 IW VV+VH counts over Bangladesh (2015-2026)...")
    s1_base = (
        ee.ImageCollection(cols["s1_grd_linear"])
        .filterBounds(bd_geom)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
    )

    s1_rows = []
    for yr in range(2015, 2027):
        s1_y = s1_base.filterDate(f"{yr}-01-01", f"{yr + 1}-01-01")
        stats = ee.Dictionary(
            {
                "total": s1_y.size(),
                "desc": s1_y.filter(ee.Filter.eq("orbitProperties_pass", "DESCENDING")).size(),
                "asc": s1_y.filter(ee.Filter.eq("orbitProperties_pass", "ASCENDING")).size(),
                "s1a": s1_y.filter(ee.Filter.eq("platform_number", "A")).size(),
                "s1b": s1_y.filter(ee.Filter.eq("platform_number", "B")).size(),
                "s1c": s1_y.filter(ee.Filter.eq("platform_number", "C")).size(),
            }
        ).getInfo()
        row = {"year": yr, **{k: int(v) for k, v in stats.items()}}
        s1_rows.append(row)
        print(
            f"  {yr}: total={row['total']:4d} | DESC={row['desc']:4d}, ASC={row['asc']:4d} | "
            f"S1A={row['s1a']:4d}, S1B={row['s1b']:4d}, S1C={row['s1c']:4d}"
        )

    s1_df = pd.DataFrame(s1_rows)
    s1_csv = INTERIM_DIR / "phase0_s1_revisit_counts.csv"
    s1_df.to_csv(s1_csv, index=False)

    # Point-level revisit check at 4 Bangladesh zones (2019 S1A+1B era vs 2023 S1A-only vs 2025 S1C era)
    test_points = {
        "Barind_Rajshahi": [88.65, 24.65],
        "Sylhet_Haor": [91.25, 24.95],
        "Gazipur_Central": [90.40, 24.00],
        "Khulna_Coast": [89.50, 22.65],
    }
    point_revisit: dict[str, Any] = {}
    print("\n[Phase 0] Checking point-level DESCENDING S1 revisit cadence (2019 vs 2023 vs 2025)...")
    for name, coords in test_points.items():
        pt = ee.Geometry.Point(coords)
        point_revisit[name] = {}
        for yr in [2019, 2023, 2025]:
            ic_pt = (
                s1_base.filterBounds(pt)
                .filterDate(f"{yr}-01-01", f"{yr + 1}-01-01")
                .filter(ee.Filter.eq("orbitProperties_pass", "DESCENDING"))
            )
            dates = (
                ic_pt.aggregate_array("system:time_start")
                .map(lambda ms: ee.Date(ms).format("YYYY-MM-dd"))
                .distinct()
                .sort()
                .getInfo()
            )
            n_days = len(dates)
            avg_gap = round(365.0 / n_days, 2) if n_days > 0 else None
            point_revisit[name][str(yr)] = {"unique_desc_dates": n_days, "mean_revisit_days": avg_gap}
        print(
            f"  {name:16s} | 2019: {point_revisit[name]['2019']['unique_desc_dates']:2d} passes "
            f"({point_revisit[name]['2019']['mean_revisit_days']} d) | "
            f"2023: {point_revisit[name]['2023']['unique_desc_dates']:2d} passes "
            f"({point_revisit[name]['2023']['mean_revisit_days']} d) | "
            f"2025: {point_revisit[name]['2025']['unique_desc_dates']:2d} passes "
            f"({point_revisit[name]['2025']['mean_revisit_days']} d)"
        )
    audit_results["s1_point_desc_revisit"] = point_revisit

    # 4. SMAP /006 retrieval_qual_flag_am coverage + MODIS MOD11A1 cloud gap audit (Feb vs Aug 2023)
    print("\n[Phase 0] Auditing SMAP /006 quality-flag coverage & MODIS MOD11A1 monsoon cloud gaps (2023)...")
    smap_v6 = ee.ImageCollection(cols["smap_v6"])
    mod11 = ee.ImageCollection(cols["modis_lst_daily"])

    seasonal_qc: dict[str, Any] = {}
    windows = {
        "dry_feb_2023": ("2023-02-01", "2023-03-01"),
        "monsoon_aug_2023": ("2023-08-01", "2023-09-01"),
    }

    for label, (d0, d1) in windows.items():
        # SMAP /006: bit 0 == 0 means recommended quality; valid soil_moisture_am means attempted/retrieved
        smap_win = smap_v6.filterDate(d0, d1)
        smap_any = smap_win.select("soil_moisture_am").count().gt(0).unmask(0).clip(bd_geom)

        def rec_mask(img: ee.Image) -> ee.Image:
            qf = img.select("retrieval_qual_flag_am").toInt()
            sm = img.select("soil_moisture_am")
            return sm.updateMask(qf.bitwiseAnd(1).eq(0))

        smap_rec = smap_win.map(rec_mask).count().gt(0).unmask(0).clip(bd_geom)

        smap_stats = (
            ee.Image.cat([smap_any.rename("any_pct"), smap_rec.rename("rec_pct")])
            .reduceRegion(
                reducer=ee.Reducer.mean(),
                geometry=bd_geom,
                scale=9000,
                maxPixels=1e7,
            )
            .getInfo()
        )

        # MODIS MOD11A1 daily LST valid pixel fraction (mean daily valid fraction over BD)
        mod_win = mod11.filterDate(d0, d1).select("LST_Day_1km")
        n_mod = mod_win.size()
        mod_valid_frac = (
            mod_win.count()
            .divide(n_mod)
            .unmask(0)
            .clip(bd_geom)
            .reduceRegion(
                reducer=ee.Reducer.mean(),
                geometry=bd_geom,
                scale=1000,
                maxPixels=1e7,
            )
            .getInfo()
        )

        seasonal_qc[label] = {
            "smap_any_valid_area_pct": round(100.0 * float(smap_stats.get("any_pct") or 0), 2),
            "smap_recommended_area_pct": round(100.0 * float(smap_stats.get("rec_pct") or 0), 2),
            "mod11a1_mean_daily_valid_pct": round(
                100.0 * float(mod_valid_frac.get("LST_Day_1km") or 0), 2
            ),
        }
        print(
            f"  {label:18s} | SMAP any={seasonal_qc[label]['smap_any_valid_area_pct']:5.1f}% | "
            f"SMAP recommended={seasonal_qc[label]['smap_recommended_area_pct']:5.1f}% | "
            f"MOD11A1 daily valid={seasonal_qc[label]['mod11a1_mean_daily_valid_pct']:5.1f}%"
        )

    audit_results["seasonal_qc_2023"] = seasonal_qc

    # 5. Verify SoilGrids units (confirm g/kg range)
    print("\n[Phase 0] Checking SoilGrids top 0-5 cm mean values over Bangladesh (confirm g/kg scaling)...")
    sg_vals = (
        ee.Image.cat(
            [
                ee.Image(cols["soilgrids_sand"]).select("sand_0-5cm_mean").rename("sand"),
                ee.Image(cols["soilgrids_clay"]).select("clay_0-5cm_mean").rename("clay"),
                ee.Image(cols["soilgrids_soc"]).select("soc_0-5cm_mean").rename("soc"),
            ]
        )
        .reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=bd_geom,
            scale=1000,
            maxPixels=1e7,
        )
        .getInfo()
    )
    audit_results["soilgrids_raw_means_0_5cm"] = {
        k: round(float(v), 2) if v is not None else None for k, v in sg_vals.items()
    }
    print(f"  SoilGrids raw means (0-5 cm): {audit_results['soilgrids_raw_means_0_5cm']}")

    # Save full audit report
    summary_path = INTERIM_DIR / "phase0_audit_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(audit_results, f, indent=2)

    elapsed = time.time() - t0
    print(f"\n[Phase 0] DONE in {elapsed:.1f}s -> Saved {summary_path}")


if __name__ == "__main__":
    main()
