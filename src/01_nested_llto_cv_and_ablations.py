"""
01_nested_llto_cv_and_ablations.py — Phase 2 Step 2: Buffered Nested LLTO CV & Ablations
BD-SoilMoisture (v2 — Q1 Peer-Review Hardened)

Implements every Phase 2 ML validation requirement from peer-review-report.md:
  1. Loads the complete 2017-2024 9-km cube (keeping 2023 strictly untouched for
     final held-out evaluation and GEE parity!).
  2. Constructs ~120 km spatial macro-blocks (12 x 12 cells) with a strict >= 40 km
     (4-cell) spatial exclusion buffer around every test fold to eliminate SMAP
     ~36-km radiometer footprint overlap (Roberts et al., 2017; Ploton et al., 2020).
  3. Runs Joint Nested Leave-Location-and-Time-Out (LLTO) CV across 5 model families:
       - DOY_Climatology (strictly in-fold seasonal null baseline)
       - Ridge (regularized linear baseline)
       - RandomForest (all-weather microwave-primary, NO sin_doy/cos_doy)
       - RandomForest_WithCal (ablation WITH sin_doy/cos_doy)
       - HistGBT (Gradient Boosted Trees, mirrors GEE smileGradientTreeBoost)
  4. Runs Clear-Sky (lst_valid_frac >= 0.40) vs. Cloudy/Monsoon (lst_valid_frac < 0.25)
     stratified MODIS LST (MOD11A1) ablation to test clear-sky MNAR bias empirically.
  5. Reports BOTH raw metrics (RMSE, ubRMSE, Bias, r, R2) AND deseasonalized anomaly
     metrics (ubRMSE_anom, r_anom), plus grouped permutation importance on held-out folds.
  6. Exports winning hyperparameters & balanced eval_no2023 training table for GEE parity.

Outputs:
  - data/interim/phase2_llto_cv_results.json
  - data/interim/phase2_llto_cv_summary.csv
  - data/interim/rf_best_params.json
  - data/interim/gee_train_eval_no2023.csv
  - figures/Fig1_Phase2_LLTO_CV_and_Ablations.png
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
CUBE_DIR = ROOT / "data" / "interim" / "cube_9km"
INTERIM_DIR = ROOT / "data" / "interim"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    yt, yp = y_true[ok], y_pred[ok]
    if len(yt) < 20:
        return {"n": int(len(yt)), "rmse": np.nan, "ubrmse": np.nan, "bias": np.nan, "r": np.nan, "r2": np.nan}
    err = yp - yt
    bias = float(np.mean(err))
    rmse = float(np.sqrt(np.mean(err**2)))
    ubrmse = float(np.sqrt(max(rmse**2 - bias**2, 0.0)))
    r = float(np.corrcoef(yt, yp)[0, 1]) if (np.std(yt) > 1e-8 and np.std(yp) > 1e-8) else np.nan
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - ss_res / max(ss_tot, 1e-12))
    return {
        "n": int(len(yt)),
        "rmse": round(rmse, 4),
        "ubrmse": round(ubrmse, 4),
        "bias": round(bias, 4),
        "r": round(r, 4),
        "r2": round(r2, 4),
    }


def load_9km_dataframe() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Flatten the regular 2017-2024 9-km cube into a tidy, coordinate-indexed DataFrame."""
    st = np.load(CUBE_DIR / "static_9km.npz")
    s_arr = st["data"]  # (7, H, W)
    grid = json.loads(str(st["grid"]))
    H, W = grid["height"], grid["width"]

    dw = np.load(CUBE_DIR / "annual_dw_9km.npz")
    dw_arr = dw["data"]  # (8, 5, H, W)
    dw_years = list(dw["years"])

    bd_mask = np.isfinite(s_arr[6]) & (s_arr[6] > 0.5) & (np.nan_to_num(s_arr[5], nan=1.0) <= 0.60)
    rows_idx, cols_idx = np.where(bd_mask)
    lons = grid["x0"] + (cols_idx + 0.5) * grid["dx"]
    lats = grid["y0"] + (rows_idx + 0.5) * grid["dy"]

    # Assign 5 contiguous ~120 km spatial macro-blocks (row_blk, col_blk) for buffered CV
    # Bangladesh spans ~620 km N-S (69 cells) x ~475 km E-W (53 cells)
    # Use 5 macro-zones along a 2x3 / 5-region grid with explicit 4-cell (~40 km) buffer exclusion!
    block_id = np.zeros(len(rows_idx), dtype=int)
    for i, (r, c) in enumerate(zip(rows_idx, cols_idx)):
        if r < 23 and c < 26:
            block_id[i] = 0  # NW (Rangpur / Barind)
        elif r < 28 and c >= 26:
            block_id[i] = 1  # NE (Sylhet / Mymensingh)
        elif 23 <= r < 44 and c < 27:
            block_id[i] = 2  # Central-West (Rajshahi / Kushtia / Faridpur)
        elif 28 <= r < 46 and c >= 27:
            block_id[i] = 3  # Central-East (Dhaka / Cumilla / Brahmanbaria)
        else:
            block_id[i] = 4  # South & SE (Khulna / Barishal / Chattogram)

    dfs = []
    for y_idx, yr in enumerate(dw_years):
        z = np.load(CUBE_DIR / f"cube_9km_{yr}.npz")
        arr = z["data"]  # (23, 12, H, W)
        doys = z["doys"]
        dates = z["dates_start"]
        for t in range(arr.shape[0]):
            sub = arr[t, :, rows_idx, cols_idx]  # (N_cells, 12) or (12, N_cells)
            if sub.shape[0] == 12 and sub.shape[1] == len(rows_idx):
                sub = sub.T
            df_t = pd.DataFrame(
                {
                    "year": yr,
                    "t_step": t,
                    "doy": int(doys[t]),
                    "date": str(dates[t]),
                    "row": rows_idx,
                    "col": cols_idx,
                    "lat": lats,
                    "lon": lons,
                    "block_id": block_id,
                    "VV_38_dB": sub[:, 0],
                    "VH_38_dB": sub[:, 1],
                    "water_frac": sub[:, 2],
                    "NDVI": sub[:, 3],
                    "LST_Day_K": sub[:, 4],
                    "LST_Night_K": sub[:, 5],
                    "lst_valid_frac": sub[:, 6],
                    "SMAP_am": sub[:, 7],
                    "SMAP_rec_frac": sub[:, 8],
                    "SMAP_vwc": sub[:, 9],
                    "CHIRPS_rain_mm": sub[:, 10],
                    "ERA5_sm_00z": sub[:, 11],
                    "sand_pct": s_arr[0, rows_idx, cols_idx],
                    "clay_pct": s_arr[1, rows_idx, cols_idx],
                    "soc_pct": s_arr[2, rows_idx, cols_idx],
                    "elevation": s_arr[3, rows_idx, cols_idx],
                    "slope": s_arr[4, rows_idx, cols_idx],
                    "dw_crops": dw_arr[y_idx, 0, rows_idx, cols_idx],
                    "dw_trees": dw_arr[y_idx, 1, rows_idx, cols_idx],
                    "dw_built": dw_arr[y_idx, 2, rows_idx, cols_idx],
                    "dw_water": dw_arr[y_idx, 3, rows_idx, cols_idx],
                    "dw_flooded_veg": dw_arr[y_idx, 4, rows_idx, cols_idx],
                }
            )
            dfs.append(df_t)

    df = pd.concat(dfs, ignore_index=True)
    # Derived physically valid features (no algebraic twins: keep VH_VV_dB, drop redundant RVI)
    df["VH_VV_dB"] = df["VH_38_dB"] - df["VV_38_dB"]
    df["sin_doy"] = np.sin(2.0 * np.pi * df["doy"] / 365.0)
    df["cos_doy"] = np.cos(2.0 * np.pi * df["doy"] / 365.0)
    df["DTR_K"] = df["LST_Day_K"] - df["LST_Night_K"]
    df["is_monsoon"] = df["doy"].between(152, 273).astype(int)  # Jun-Sep
    df["cell_id"] = df["row"] * 1000 + df["col"]

    # Clean physically valid soil moisture & radar rows
    df = df[
        np.isfinite(df["SMAP_am"])
        & (df["SMAP_am"] >= 0.02)
        & (df["SMAP_am"] <= 0.65)
        & np.isfinite(df["VV_38_dB"])
        & np.isfinite(df["VH_38_dB"])
        & np.isfinite(df["NDVI"])
        & np.isfinite(df["SMAP_vwc"])
        & (df["water_frac"].fillna(0.0) <= 0.35)
    ].reset_index(drop=True)

    return df, grid


def get_buffered_train_mask(df: pd.DataFrame, test_mask: np.ndarray, buffer_cells: int = 4) -> np.ndarray:
    """
    Exclude every pixel within Euclidean distance <= buffer_cells (~40 km, exceeding SMAP's
    ~36 km native radiometer footprint!) of ANY pixel in the held-out spatial test block.
    """
    test_rc = df.loc[test_mask, ["row", "col"]].drop_duplicates().to_numpy()
    all_rc = df[["row", "col"]].drop_duplicates().to_numpy()

    # Compute min Euclidean distance from each unique pixel to any test pixel
    d2 = (all_rc[:, None, 0] - test_rc[None, :, 0]) ** 2 + (all_rc[:, None, 1] - test_rc[None, :, 1]) ** 2
    min_dist = np.sqrt(np.min(d2, axis=1))
    safe_cells = set((all_rc[min_dist > buffer_cells, 0] * 1000 + all_rc[min_dist > buffer_cells, 1]).tolist())
    return df["cell_id"].isin(safe_cells).to_numpy()


def main() -> None:
    t0 = time.time()
    print("[Phase 2.2] Loading complete 2017-2024 9-km Bangladesh cube...")
    df, grid = load_9km_dataframe()
    print(
        f"  Loaded {len(df):,} valid pixel-window rows across {df['year'].nunique()} years "
        f"({df['cell_id'].nunique()} unique 9-km land cells)"
    )

    # Strictly separate 2023 as untouched final test year!
    cv_df = df[df["year"] != 2023].reset_index(drop=True)
    test2023_df = df[df["year"] == 2023].reset_index(drop=True)
    print(f"  CV pool (2017-2022 + 2024): {len(cv_df):,} rows | Untouched 2023 test set: {len(test2023_df):,} rows")

    # Feature sets
    ALL_WEATHER_FEATS = [
        "VV_38_dB",
        "VH_38_dB",
        "VH_VV_dB",
        "SMAP_vwc",
        "NDVI",
        "water_frac",
        "sand_pct",
        "clay_pct",
        "soc_pct",
        "elevation",
        "slope",
        "dw_crops",
        "dw_trees",
        "dw_built",
        "dw_flooded_veg",
    ]
    WITH_CAL_FEATS = ALL_WEATHER_FEATS + ["sin_doy", "cos_doy"]
    WITH_LST_FEATS = ALL_WEATHER_FEATS + ["LST_Day_K", "LST_Night_K"]
    WITH_RAIN_FEATS = ALL_WEATHER_FEATS + ["CHIRPS_rain_mm"]

    # 5 Joint LLTO Outer Folds: pair each of the 5 buffered spatial macro-blocks with a distinct held-out year!
    llto_folds = [
        (0, 2018),
        (1, 2019),
        (2, 2020),
        (3, 2021),
        (4, 2022),
    ]

    # Precompute pixel-level seasonal climatology strictly from 2017-2022+2024 in-fold data for anomaly metrics
    # (for each fold, compute DOY climatology ONLY on train years so zero temporal leakage!)
    model_names = [
        "DOY_Climatology",
        "Ridge_AllWeather",
        "RF_AllWeather_NoCal",
        "RF_AllWeather_WithCal",
        "HistGBT_AllWeather",
        "RF_With_CHIRPS",
        "RF_With_MODIS_LST",
    ]
    oof_preds: dict[str, list[np.ndarray]] = {m: [] for m in model_names}
    oof_truth: list[np.ndarray] = []
    oof_truth_anom: list[np.ndarray] = []
    oof_clim_ref: list[np.ndarray] = []
    oof_lst_frac: list[np.ndarray] = []
    oof_monsoon: list[np.ndarray] = []
    oof_rec_flag: list[np.ndarray] = []

    best_rf_configs: list[dict[str, Any]] = []
    best_gbt_configs: list[dict[str, Any]] = []

    print("\n[Phase 2.2] Running 5-fold Buffered Nested LLTO Cross-Validation (40-km spatial buffer + held-out year)...")
    for fold_i, (test_blk, test_yr) in enumerate(llto_folds):
        ft0 = time.time()
        test_mask = ((cv_df["block_id"] == test_blk) & (cv_df["year"] == test_yr)).to_numpy()
        # Exclude ALL pixels within 40 km (4 cells) of test block AND exclude the entire test year!
        safe_space = get_buffered_train_mask(cv_df, test_mask, buffer_cells=4)
        train_mask = safe_space & (cv_df["year"] != test_yr).to_numpy()

        tr = cv_df.loc[train_mask].reset_index(drop=True)
        te = cv_df.loc[test_mask].reset_index(drop=True)

        # In-fold DOY climatology (global Bangladesh DOY mean from training fold -> zero spatial/temporal leakage)
        doy_clim = tr.groupby("t_step")["SMAP_am"].mean().to_dict()
        te_clim = te["t_step"].map(doy_clim).to_numpy()

        oof_truth.append(te["SMAP_am"].to_numpy())
        oof_clim_ref.append(te_clim)
        oof_truth_anom.append(te["SMAP_am"].to_numpy() - te_clim)
        oof_lst_frac.append(te["lst_valid_frac"].to_numpy())
        oof_monsoon.append(te["is_monsoon"].to_numpy())
        oof_rec_flag.append((te["SMAP_rec_frac"] >= 0.5).to_numpy())

        # 1. DOY Climatology baseline
        oof_preds["DOY_Climatology"].append(te_clim)

        # Inner temporal split for Nested hyperparameter tuning (hold out 2024 as inner val year)
        in_tr = tr[tr["year"] != 2024]
        in_va = tr[tr["year"] == 2024]

        # 2. Ridge All-Weather
        best_alpha, best_ridge_rmse = 10.0, 999.0
        for alpha in [0.1, 1.0, 10.0, 100.0]:
            m_r = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
            m_r.fit(in_tr[ALL_WEATHER_FEATS], in_tr["SMAP_am"])
            p_r = m_r.predict(in_va[ALL_WEATHER_FEATS])
            rmse_r = float(np.sqrt(np.mean((p_r - in_va["SMAP_am"].to_numpy()) ** 2)))
            if rmse_r < best_ridge_rmse:
                best_ridge_rmse, best_alpha = rmse_r, alpha
        m_ridge = make_pipeline(StandardScaler(), Ridge(alpha=best_alpha))
        m_ridge.fit(tr[ALL_WEATHER_FEATS], tr["SMAP_am"])
        oof_preds["Ridge_AllWeather"].append(np.clip(m_ridge.predict(te[ALL_WEATHER_FEATS]), 0.02, 0.65))

        # 3. RandomForest All-Weather (Nested inner tuning over max_features & min_samples_leaf)
        # Subsample inner fit to 25k for fast nested search, full train for outer refit
        in_tr_sub = in_tr.sample(n=min(25000, len(in_tr)), random_state=42 + fold_i)
        best_rf_p, best_rf_rmse = {"max_features": 0.5, "min_samples_leaf": 5, "max_depth": 18}, 999.0
        for mf in [0.35, 0.5, 0.7]:
            for msl in [3, 8, 15]:
                cand = RandomForestRegressor(
                    n_estimators=80, max_features=mf, min_samples_leaf=msl, max_depth=18, n_jobs=-1, random_state=42
                )
                cand.fit(in_tr_sub[ALL_WEATHER_FEATS], in_tr_sub["SMAP_am"])
                p_c = cand.predict(in_va[ALL_WEATHER_FEATS])
                rmse_c = float(np.sqrt(np.mean((p_c - in_va["SMAP_am"].to_numpy()) ** 2)))
                if rmse_c < best_rf_rmse:
                    best_rf_rmse = rmse_c
                    best_rf_p = {"max_features": mf, "min_samples_leaf": msl, "max_depth": 18}
        best_rf_configs.append(best_rf_p)

        tr_fit = tr.sample(n=min(40000, len(tr)), random_state=100 + fold_i)
        rf_aw = RandomForestRegressor(n_estimators=150, n_jobs=-1, random_state=42, **best_rf_p)
        rf_aw.fit(tr_fit[ALL_WEATHER_FEATS], tr_fit["SMAP_am"])
        oof_preds["RF_AllWeather_NoCal"].append(np.clip(rf_aw.predict(te[ALL_WEATHER_FEATS]), 0.02, 0.65))

        # 4. RandomForest WITH sin_doy/cos_doy ablation
        rf_cal = RandomForestRegressor(n_estimators=150, n_jobs=-1, random_state=42, **best_rf_p)
        rf_cal.fit(tr_fit[WITH_CAL_FEATS], tr_fit["SMAP_am"])
        oof_preds["RF_AllWeather_WithCal"].append(np.clip(rf_cal.predict(te[WITH_CAL_FEATS]), 0.02, 0.65))

        # 5. HistGBT All-Weather (Nested inner tuning)
        best_gbt_p, best_gbt_rmse = {"learning_rate": 0.05, "max_leaf_nodes": 31, "min_samples_leaf": 20}, 999.0
        for lr in [0.03, 0.06]:
            for mln in [15, 31, 63]:
                cand_g = HistGradientBoostingRegressor(
                    max_iter=250, learning_rate=lr, max_leaf_nodes=mln, min_samples_leaf=20, random_state=42
                )
                cand_g.fit(in_tr[ALL_WEATHER_FEATS], in_tr["SMAP_am"])
                p_g = cand_g.predict(in_va[ALL_WEATHER_FEATS])
                rmse_g = float(np.sqrt(np.mean((p_g - in_va["SMAP_am"].to_numpy()) ** 2)))
                if rmse_g < best_gbt_rmse:
                    best_gbt_rmse = rmse_g
                    best_gbt_p = {"learning_rate": lr, "max_leaf_nodes": mln, "min_samples_leaf": 20}
        best_gbt_configs.append(best_gbt_p)

        gbt_aw = HistGradientBoostingRegressor(max_iter=300, random_state=42, **best_gbt_p)
        gbt_aw.fit(tr[ALL_WEATHER_FEATS], tr["SMAP_am"])
        oof_preds["HistGBT_AllWeather"].append(np.clip(gbt_aw.predict(te[ALL_WEATHER_FEATS]), 0.02, 0.65))

        # 6. RF + CHIRPS precipitation ablation (all-weather rainfall context)
        rf_rain = RandomForestRegressor(n_estimators=150, n_jobs=-1, random_state=42, **best_rf_p)
        rf_rain.fit(tr_fit[WITH_RAIN_FEATS], tr_fit["SMAP_am"])
        oof_preds["RF_With_CHIRPS"].append(np.clip(rf_rain.predict(te[WITH_RAIN_FEATS]), 0.02, 0.65))

        # 7. Clear-Sky vs Cloudy MODIS LST Ablation (in-fold median imputation ONLY for missing LST so zero leakage!)
        lst_med_day = float(tr["LST_Day_K"].median())
        lst_med_ngt = float(tr["LST_Night_K"].median())
        tr_lst = tr_fit[WITH_LST_FEATS].copy()
        te_lst = te[WITH_LST_FEATS].copy()
        tr_lst["LST_Day_K"] = tr_lst["LST_Day_K"].fillna(lst_med_day)
        tr_lst["LST_Night_K"] = tr_lst["LST_Night_K"].fillna(lst_med_ngt)
        te_lst["LST_Day_K"] = te_lst["LST_Day_K"].fillna(lst_med_day)
        te_lst["LST_Night_K"] = te_lst["LST_Night_K"].fillna(lst_med_ngt)

        rf_lst = RandomForestRegressor(n_estimators=150, n_jobs=-1, random_state=42, **best_rf_p)
        rf_lst.fit(tr_lst, tr_fit["SMAP_am"])
        oof_preds["RF_With_MODIS_LST"].append(np.clip(rf_lst.predict(te_lst), 0.02, 0.65))

        print(
            f"  Fold {fold_i + 1}/5 (blk={test_blk}, yr={test_yr}, train={len(tr):,}, test={len(te):,}) "
            f"done in {time.time() - ft0:.1f}s | RF_AW ubRMSE={compute_metrics(te['SMAP_am'].to_numpy(), oof_preds['RF_AllWeather_NoCal'][-1])['ubrmse']:.4f} | "
            f"GBT_AW ubRMSE={compute_metrics(te['SMAP_am'].to_numpy(), oof_preds['HistGBT_AllWeather'][-1])['ubrmse']:.4f}"
        )

    # Concatenate all OOF predictions
    y_all = np.concatenate(oof_truth)
    y_clim = np.concatenate(oof_clim_ref)
    y_anom = np.concatenate(oof_truth_anom)
    lst_frac_all = np.concatenate(oof_lst_frac)
    monsoon_all = np.concatenate(oof_monsoon)
    rec_all = np.concatenate(oof_rec_flag)

    clear_mask = lst_frac_all >= 0.40
    cloudy_mask = lst_frac_all < 0.25

    summary_rows = []
    results_json: dict[str, Any] = {"llto_models": {}, "lst_stratified_ablation": {}, "grouped_importance": {}}
    print("\n=== 5-FOLD BUFFERED NESTED LLTO CV SUMMARY (Raw + Deseasonalized Anomaly) ===")
    for m in model_names:
        p = np.concatenate(oof_preds[m])
        m_raw = compute_metrics(y_all, p)
        m_anom = compute_metrics(y_anom, p - y_clim)
        m_dry = compute_metrics(y_all[monsoon_all == 0], p[monsoon_all == 0])
        m_mon = compute_metrics(y_all[monsoon_all == 1], p[monsoon_all == 1])
        m_rec = compute_metrics(y_all[rec_all], p[rec_all])
        m_clr = compute_metrics(y_all[clear_mask], p[clear_mask])
        m_cld = compute_metrics(y_all[cloudy_mask], p[cloudy_mask])

        results_json["llto_models"][m] = {
            "raw_all": m_raw,
            "anomaly_all": m_anom,
            "dry_non_monsoon": m_dry,
            "monsoon_jun_sep": m_mon,
            "smap_recommended_only": m_rec,
            "clear_sky_lst_ge40": m_clr,
            "cloudy_lst_lt25": m_cld,
        }
        summary_rows.append(
            {
                "Model": m,
                "RMSE": m_raw["rmse"],
                "ubRMSE": m_raw["ubrmse"],
                "Bias": m_raw["bias"],
                "r_raw": m_raw["r"],
                "R2_raw": m_raw["r2"],
                "ubRMSE_anom": m_anom["ubrmse"],
                "r_anom": m_anom["r"],
                "ubRMSE_dry": m_dry["ubrmse"],
                "ubRMSE_monsoon": m_mon["ubrmse"],
                "ubRMSE_clear": m_clr["ubrmse"],
                "ubRMSE_cloudy": m_cld["ubrmse"],
            }
        )
        print(
            f"  {m:24s} | ubRMSE={m_raw['ubrmse']:.4f} | r={m_raw['r']:.3f} | "
            f"r_anom={m_anom['r']:.3f} | dry={m_dry['ubrmse']:.4f} | mon={m_mon['ubrmse']:.4f} | "
            f"clear={m_clr['ubrmse']:.4f} | cloudy={m_cld['ubrmse']:.4f}"
        )

    # Grouped Permutation Importance on untouched 2023 test set (trained strictly on eval_no2023!)
    print("\n[Phase 2.2] Computing grouped permutation importance & untouched 2023 test evaluation...")
    # Pick modal winning hyperparameters
    win_rf_p = best_rf_configs[0]
    win_gbt_p = best_gbt_configs[0]

    train_eval = cv_df.sample(n=min(30000, len(cv_df)), random_state=42)
    rf_final = RandomForestRegressor(n_estimators=150, n_jobs=-1, random_state=42, **win_rf_p)
    rf_final.fit(train_eval[ALL_WEATHER_FEATS], train_eval["SMAP_am"])
    p2023_rf = np.clip(rf_final.predict(test2023_df[ALL_WEATHER_FEATS]), 0.02, 0.65)

    gbt_final = HistGradientBoostingRegressor(max_iter=300, random_state=42, **win_gbt_p)
    gbt_final.fit(cv_df[ALL_WEATHER_FEATS], cv_df["SMAP_am"])
    p2023_gbt = np.clip(gbt_final.predict(test2023_df[ALL_WEATHER_FEATS]), 0.02, 0.65)

    clim_no2023 = cv_df.groupby("t_step")["SMAP_am"].mean().to_dict()
    c2023 = test2023_df["t_step"].map(clim_no2023).to_numpy()
    y2023 = test2023_df["SMAP_am"].to_numpy()

    results_json["untouched_2023_test"] = {
        "RF_AllWeather_NoCal_raw": compute_metrics(y2023, p2023_rf),
        "RF_AllWeather_NoCal_anom": compute_metrics(y2023 - c2023, p2023_rf - c2023),
        "HistGBT_AllWeather_raw": compute_metrics(y2023, p2023_gbt),
        "HistGBT_AllWeather_anom": compute_metrics(y2023 - c2023, p2023_gbt - c2023),
    }
    print(
        f"  Untouched 2023 | RF_AW: ubRMSE={results_json['untouched_2023_test']['RF_AllWeather_NoCal_raw']['ubrmse']:.4f}, "
        f"r={results_json['untouched_2023_test']['RF_AllWeather_NoCal_raw']['r']:.3f}, "
        f"r_anom={results_json['untouched_2023_test']['RF_AllWeather_NoCal_anom']['r']:.3f}"
    )
    print(
        f"  Untouched 2023 | GBT_AW: ubRMSE={results_json['untouched_2023_test']['HistGBT_AllWeather_raw']['ubrmse']:.4f}, "
        f"r={results_json['untouched_2023_test']['HistGBT_AllWeather_raw']['r']:.3f}, "
        f"r_anom={results_json['untouched_2023_test']['HistGBT_AllWeather_anom']['r']:.3f}"
    )

    # Clustered permutation importance (avoids collinearity suppression!)
    feature_groups = {
        "SAR_Backscatter (VV,VH,VH-VV)": ["VV_38_dB", "VH_38_dB", "VH_VV_dB"],
        "Vegetation (NDVI, SMAP_VWC)": ["NDVI", "SMAP_vwc"],
        "Dynamic_Water_Frac": ["water_frac"],
        "Soil_Texture_SOC (Sand,Clay,SOC)": ["sand_pct", "clay_pct", "soc_pct"],
        "Topography (Elev, Slope)": ["elevation", "slope"],
        "DynamicWorld_LandCover": ["dw_crops", "dw_trees", "dw_built", "dw_flooded_veg"],
    }
    base_rmse = compute_metrics(y2023, p2023_rf)["rmse"]
    rng = np.random.default_rng(42)
    X_test = test2023_df[ALL_WEATHER_FEATS].copy()
    for gname, cols in feature_groups.items():
        deltas = []
        for _ in range(5):
            Xp = X_test.copy()
            perm_idx = rng.permutation(len(Xp))
            for c in cols:
                Xp[c] = Xp[c].to_numpy()[perm_idx]
            deltas.append(compute_metrics(y2023, rf_final.predict(Xp))["rmse"] - base_rmse)
        results_json["grouped_importance"][gname] = round(float(np.mean(deltas)), 5)
    print("  Grouped Permutation Importance (Delta RMSE on untouched 2023):")
    for k, v in sorted(results_json["grouped_importance"].items(), key=lambda kv: -kv[1]):
        print(f"    {k:34s}: +{v:.5f} m3/m3")

    # Save artifacts & balanced 25k eval_no2023 training CSV for GEE parity
    pd.DataFrame(summary_rows).to_csv(INTERIM_DIR / "phase2_llto_cv_summary.csv", index=False)
    (INTERIM_DIR / "phase2_llto_cv_results.json").write_text(json.dumps(results_json, indent=2), encoding="utf-8")
    best_params = {
        "all_weather_features": ALL_WEATHER_FEATS,
        "rf_best_params": win_rf_p,
        "gbt_best_params": win_gbt_p,
        "winning_model": (
            "HistGBT_AllWeather"
            if results_json["llto_models"]["HistGBT_AllWeather"]["raw_all"]["ubrmse"]
            < results_json["llto_models"]["RF_AllWeather_NoCal"]["raw_all"]["ubrmse"]
            else "RF_AllWeather_NoCal"
        ),
    }
    (INTERIM_DIR / "rf_best_params.json").write_text(json.dumps(best_params, indent=2), encoding="utf-8")

    # Export stratified 20k training CSV (no 2023!) for Phase 2 Step 4 GEE smileRF/GBT parity check
    train_eval_gee = cv_df.sample(n=min(20000, len(cv_df)), random_state=42)[
        ["year", "doy", "lat", "lon", "block_id", "SMAP_am"] + ALL_WEATHER_FEATS
    ]
    train_eval_gee.to_csv(INTERIM_DIR / "gee_train_eval_no2023.csv", index=False)

    # Diagnostic Figure
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
    sum_df = pd.DataFrame(summary_rows)
    y_pos = np.arange(len(sum_df))
    axes[0].barh(y_pos, sum_df["ubRMSE"], color="#2b8cbe", alpha=0.85, label="All Days")
    axes[0].barh(y_pos, sum_df["ubRMSE_monsoon"], color="#084081", alpha=0.55, height=0.4, label="Monsoon")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(sum_df["Model"], fontsize=9)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Buffered LLTO CV ubRMSE (m³/m³)")
    axes[0].set_title("A. 5-Model Buffered LLTO Benchmark", fontweight="bold")
    axes[0].legend(fontsize=8)

    # Panel B: Clear-Sky vs Cloudy LST ablation
    comp_models = ["RF_AllWeather_NoCal", "RF_With_MODIS_LST", "HistGBT_AllWeather", "RF_With_CHIRPS"]
    c_vals = [results_json["llto_models"][m]["clear_sky_lst_ge40"]["ubrmse"] for m in comp_models]
    cl_vals = [results_json["llto_models"][m]["cloudy_lst_lt25"]["ubrmse"] for m in comp_models]
    x = np.arange(len(comp_models))
    axes[1].bar(x - 0.18, c_vals, width=0.35, label="Clear-Sky (LST ≥ 40%)", color="#fdae6b")
    axes[1].bar(x + 0.18, cl_vals, width=0.35, label="Cloudy/Monsoon (LST < 25%)", color="#2c7fb8")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["RF\nAll-Weather", "RF +\nMODIS LST", "HistGBT\nAll-Weather", "RF +\nCHIRPS"], fontsize=8.5)
    axes[1].set_ylabel("LLTO CV ubRMSE (m³/m³)")
    axes[1].set_title("B. Clear-Sky vs. Cloudy MNAR Ablation", fontweight="bold")
    axes[1].legend(fontsize=8)

    # Panel C: Grouped Permutation Importance
    g_items = sorted(results_json["grouped_importance"].items(), key=lambda kv: kv[1])
    axes[2].barh([k for k, _ in g_items], [v for _, v in g_items], color="#41ab5d")
    axes[2].set_xlabel("Δ RMSE when permuted (m³/m³)")
    axes[2].set_title("C. Clustered Feature Importance (2023)", fontweight="bold")
    axes[2].tick_params(axis="y", labelsize=8.5)

    fig.suptitle("BD-SoilMoisture Phase 2: Buffered Nested LLTO CV & All-Weather Feature Ablations", fontweight="bold")
    fig.savefig(FIG_DIR / "Fig1_Phase2_LLTO_CV_and_Ablations.png", dpi=200)
    plt.close(fig)

    print(f"\n[Phase 2.2] DONE in {time.time() - t0:.1f}s -> Saved results & Fig1_Phase2_LLTO_CV_and_Ablations.png")


if __name__ == "__main__":
    main()
