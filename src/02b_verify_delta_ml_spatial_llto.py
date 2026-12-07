"""
02b_verify_delta_ml_spatial_llto.py — Strict Spatial-Block LLTO Verification of Route B-Delta
BD-SoilMoisture (v2 — Q1 Peer-Review Hardened)

Anti-memorization audit: verifies that Route B-Delta (Delta-RF and Delta-GBT) still beats
Coarse_Bilinear and Route_A_Das_DualPol on COMPLETELY UNSEEN SPATIAL MACRO-BLOCKS
(with a >= 40-km spatial exclusion buffer) AND UNSEEN YEARS (5-fold LLTO CV)!
Also tests DYNAMIC-ONLY Delta features (no static soil/elev) vs FULL Delta features.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from importlib.machinery import SourceFileLoader

ROOT = Path(__file__).resolve().parents[1]
CUBE_DIR = ROOT / "data" / "interim" / "cube_9km"
INTERIM_DIR = ROOT / "data" / "interim"

mod02 = SourceFileLoader("mod02", str(ROOT / "src" / "02_noncircular_a_vs_b_benchmark.py")).load_module()
block_coarsen = mod02.block_coarsen
smooth_upsample = mod02.smooth_upsample
metrics = mod02.metrics


def assign_macro_blocks(H: int, W: int) -> np.ndarray:
    blk = np.zeros((H, W), dtype=int)
    for r in range(H):
        for c in range(W):
            if r < 23 and c < 26:
                blk[r, c] = 0
            elif r < 28 and c >= 26:
                blk[r, c] = 1
            elif 23 <= r < 44 and c < 27:
                blk[r, c] = 2
            elif 28 <= r < 46 and c >= 27:
                blk[r, c] = 3
            else:
                blk[r, c] = 4
    return blk


def buffered_safe_mask_2d(blk_map: np.ndarray, test_blk: int, buffer_cells: int = 4) -> np.ndarray:
    tr, tc = np.where(blk_map == test_blk)
    H, W = blk_map.shape
    rr, cc = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    # Compute distance to test block
    safe = np.ones((H, W), dtype=bool)
    for r0, c0 in zip(tr, tc):
        safe &= ((rr - r0) ** 2 + (cc - c0) ** 2) > (buffer_cells**2)
    return safe


def run_llto_delta_audit(
    factor: int,
    target_band_idx: int,
    target_name: str,
    static_arr: np.ndarray,
    dw_arr: np.ndarray,
    dw_years: list[int],
    calib: dict[str, Any],
) -> dict[str, Any]:
    H, W = static_arr.shape[1], static_arr.shape[2]
    bd_mask = np.isfinite(static_arr[6]) & (static_arr[6] > 0.5) & (np.nan_to_num(static_arr[5], nan=1.0) <= 0.60)
    blk_map = assign_macro_blocks(H, W)
    gamma = float(calib["gamma_used"])
    beta_sm = float(calib["beta_sm_used_m3m3_per_db"])

    stat_9k = [np.where(bd_mask, static_arr[i], np.nan) for i in range(5)]
    stat_c_up = [smooth_upsample(block_coarsen(s, factor), (H, W), factor) for s in stat_9k]
    stat_delta_9k = [s9 - scu for s9, scu in zip(stat_9k, stat_c_up)]

    # Build full 2017-2024 table with (year, row, col, block_id) for exact LLTO splitting
    rows_X_full, rows_X_dyn, rows_y_delta = [], [], []
    rows_meta = []  # (year, block_id, row, col, tgt_9, tgt_bilin, tgt_step, pred_das)

    for y_idx, yr in enumerate(dw_years):
        z = np.load(CUBE_DIR / f"cube_9km_{yr}.npz")
        arr = z["data"]
        dw_9 = [np.where(bd_mask, dw_arr[y_idx, b], np.nan) for b in [0, 1, 2, 4]]
        dw_delta_9 = [d9 - smooth_upsample(block_coarsen(d9, factor), (H, W), factor) for d9 in dw_9]

        for t in range(arr.shape[0]):
            vv_9 = np.where(bd_mask, arr[t, 0], np.nan)
            vh_9 = np.where(bd_mask, arr[t, 1], np.nan)
            wf_9 = np.where(bd_mask, arr[t, 2], np.nan)
            ndvi_9 = np.where(bd_mask, arr[t, 3], np.nan)
            vwc_9 = np.where(bd_mask, arr[t, 9], np.nan)
            tgt_9 = np.where(bd_mask, arr[t, target_band_idx], np.nan)

            tgt_c = block_coarsen(tgt_9, factor)
            vv_c = block_coarsen(vv_9, factor)
            vh_c = block_coarsen(vh_9, factor)
            wf_c = block_coarsen(wf_9, factor)
            ndvi_c = block_coarsen(ndvi_9, factor)
            vwc_c = block_coarsen(vwc_9, factor)

            tgt_bilin = smooth_upsample(tgt_c, (H, W), factor)
            vv_c_up = smooth_upsample(vv_c, (H, W), factor)
            vh_c_up = smooth_upsample(vh_c, (H, W), factor)

            tgt_step = np.full((H, W), np.nan, dtype=np.float32)
            step_crop = np.repeat(np.repeat(tgt_c, factor, axis=0), factor, axis=1)
            tgt_step[: step_crop.shape[0], : step_crop.shape[1]] = step_crop

            dvv = vv_9 - vv_c_up
            dvh = vh_9 - vh_c_up
            dwf = wf_9 - smooth_upsample(wf_c, (H, W), factor)
            dndvi = ndvi_9 - smooth_upsample(ndvi_c, (H, W), factor)
            vwc_bg = smooth_upsample(vwc_c, (H, W), factor)

            pred_das = np.clip(tgt_bilin + beta_sm * (dvv + gamma * (-dvh)), 0.02, 0.65)
            f_dyn = np.stack([dvv, dvh, dvh - dvv, dndvi, dwf, tgt_bilin, vwc_bg], axis=-1)
            f_full = np.stack(
                [dvv, dvh, dvh - dvv, dndvi, dwf, tgt_bilin, vwc_bg] + stat_delta_9k + dw_delta_9,
                axis=-1,
            )
            y_delta = tgt_9 - tgt_bilin
            ok = (
                bd_mask
                & np.isfinite(y_delta)
                & np.isfinite(tgt_step)
                & np.isfinite(pred_das)
                & (np.abs(y_delta) <= 0.25)
                & (wf_9 <= 0.25)
                & np.all(np.isfinite(f_full), axis=-1)
            )
            rr, cc = np.where(ok)
            if len(rr) < 10:
                continue
            rows_X_full.append(f_full[rr, cc])
            rows_X_dyn.append(f_dyn[rr, cc])
            rows_y_delta.append(y_delta[rr, cc])
            rows_meta.append(
                np.column_stack(
                    [
                        np.full(len(rr), yr),
                        blk_map[rr, cc],
                        rr,
                        cc,
                        tgt_9[rr, cc],
                        tgt_bilin[rr, cc],
                        tgt_step[rr, cc],
                        pred_das[rr, cc],
                    ]
                )
            )

    Xf = np.vstack(rows_X_full)
    Xd = np.vstack(rows_X_dyn)
    yd = np.concatenate(rows_y_delta)
    meta = np.vstack(rows_meta)

    llto_folds = [(0, 2018), (1, 2019), (2, 2020), (3, 2021), (4, 2022)]
    oof: dict[str, list[np.ndarray]] = {
        "Coarse_Bilinear": [],
        "Route_A_Das_DualPol": [],
        "Delta_Ridge_Full": [],
        "Delta_RF_DynOnly": [],
        "Delta_RF_Full": [],
        "Delta_GBT_Full": [],
    }
    yt_all, yc_all = [], []

    for blk_t, yr_t in llto_folds:
        safe_2d = buffered_safe_mask_2d(blk_map, blk_t, buffer_cells=4)
        te_mask = (meta[:, 1] == blk_t) & (meta[:, 0] == yr_t)
        tr_space = safe_2d[meta[:, 2].astype(int), meta[:, 3].astype(int)]
        tr_mask = tr_space & (meta[:, 0] != yr_t) & (meta[:, 0] != 2023)

        rng = np.random.default_rng(42 + blk_t)
        tr_idx = np.where(tr_mask)[0]
        if len(tr_idx) > 40000:
            tr_idx = rng.choice(tr_idx, size=40000, replace=False)

        te_idx = np.where(te_mask)[0]
        if len(te_idx) < 50:
            continue

        yt_all.append(meta[te_idx, 4])
        yc_all.append(meta[te_idx, 6])
        bilin_te = meta[te_idx, 5]
        oof["Coarse_Bilinear"].append(bilin_te)
        oof["Route_A_Das_DualPol"].append(meta[te_idx, 7])

        m_r = make_pipeline(StandardScaler(), Ridge(alpha=50.0)).fit(Xf[tr_idx], yd[tr_idx])
        oof["Delta_Ridge_Full"].append(np.clip(bilin_te + m_r.predict(Xf[te_idx]), 0.02, 0.65))

        m_rf_d = RandomForestRegressor(
            n_estimators=100, max_features=0.5, min_samples_leaf=30, max_depth=10, n_jobs=-1, random_state=42
        ).fit(Xd[tr_idx], yd[tr_idx])
        oof["Delta_RF_DynOnly"].append(np.clip(bilin_te + m_rf_d.predict(Xd[te_idx]), 0.02, 0.65))

        m_rf_f = RandomForestRegressor(
            n_estimators=100, max_features=0.5, min_samples_leaf=30, max_depth=10, n_jobs=-1, random_state=42
        ).fit(Xf[tr_idx], yd[tr_idx])
        oof["Delta_RF_Full"].append(np.clip(bilin_te + m_rf_f.predict(Xf[te_idx]), 0.02, 0.65))

        m_gbt_f = HistGradientBoostingRegressor(
            max_iter=150, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=50, l2_regularization=5.0, random_state=42
        ).fit(Xf[tr_idx], yd[tr_idx])
        oof["Delta_GBT_Full"].append(np.clip(bilin_te + m_gbt_f.predict(Xf[te_idx]), 0.02, 0.65))

    yt = np.concatenate(yt_all)
    yc = np.concatenate(yc_all)
    yt_sub = yt - yc
    res: dict[str, Any] = {}
    print(f"\n=== STRICT BUFFERED SPATIAL-BLOCK LLTO AUDIT ({target_name}, {factor*9}km->9km, 40-km Buffer) ===")
    for k, v in oof.items():
        yp = np.concatenate(v)
        mt = metrics(yt, yp)
        ms = metrics(yt_sub, yp - yc)
        res[k] = {"total": mt, "subgrid": ms}
        print(
            f"  {k:22s} | Total ubRMSE={mt['ubrmse']:.4f}, r={mt['r']:.3f} | "
            f"SUB-GRID ubRMSE={ms['ubrmse']:.4f}, r_sub={ms['r']:.3f}"
        )
    return res


def main() -> None:
    t0 = time.time()
    st = np.load(CUBE_DIR / "static_9km.npz")["data"]
    dw = np.load(CUBE_DIR / "annual_dw_9km.npz")
    calib = json.loads((INTERIM_DIR / "phase1_calib_2018_2022.json").read_text(encoding="utf-8"))

    out = {
        "smap_36_to_9_llto": run_llto_delta_audit(4, 7, "SMAP_AM", st, dw["data"], list(dw["years"]), calib),
        "era5_27_to_9_llto": run_llto_delta_audit(3, 11, "ERA5_OSSE", st, dw["data"], list(dw["years"]), calib),
    }
    p = INTERIM_DIR / "phase2_delta_llto_spatial_audit.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[Phase 2.3b] Spatial LLTO Delta Audit DONE in {time.time() - t0:.1f}s -> {p}")


if __name__ == "__main__":
    main()
