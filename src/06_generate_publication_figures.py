"""
06_generate_publication_figures.py
Complete Cohesive Publication Figure Suite (Fig02–Fig10 + FigS1–FigS4; Fig01 via Mermaid)
Portrait-Journal Optimized Layouts (Aspect Ratios 0.75–1.55 so every panel prints LARGE & crisp!)
Unified Paul Tol Bright Colorblind-Safe Theme:
    COLORS = ["#4477AA", "#66CCEE", "#228833", "#CCBB44", "#EE6677", "#AA3377", "#BBBBBB"]

Outputs 300-DPI PNG + Vector PDF to D:/Paper/BD-SoilMoisture/figures/
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import netCDF4 as nc
import numpy as np
import pandas as pd
from scipy.ndimage import zoom

# ---------------------------------------------------------------------------
# Paths & Theme Definition
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"
INTERIM_DIR = ROOT / "data" / "interim"
SERIES_1KM_DIR = INTERIM_DIR / "series_1km"
VAL_DIR = INTERIM_DIR / "validation"
RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

COLORS = [
    "#4477AA",  # 0: Blue
    "#66CCEE",  # 1: Cyan
    "#228833",  # 2: Green
    "#CCBB44",  # 3: Yellow
    "#EE6677",  # 4: Red / Coral
    "#AA3377",  # 5: Purple
    "#BBBBBB",  # 6: Grey
]
C_BLUE, C_CYAN, C_GREEN, C_YELLOW, C_RED, C_PURPLE, C_GREY = COLORS
C_DARK = "#222222"
C_LIGHTBG = "#F7F8FA"

# Harmonized continuous colormaps anchored strictly in Paul Tol Bright
CMAP_SM = LinearSegmentedColormap.from_list(
    "tol_sm", ["#F6F1DC", C_YELLOW, C_CYAN, C_BLUE, "#1B365D"], N=256
)
CMAP_DIV = LinearSegmentedColormap.from_list(
    "tol_div", ["#9E2A3B", C_RED, "#F8F8F8", C_CYAN, C_BLUE, "#1B365D"], N=256
)
CMAP_ERR = LinearSegmentedColormap.from_list(
    "tol_err", ["#F7F8FA", C_YELLOW, C_RED, C_PURPLE], N=256
)
CMAP_VEG = LinearSegmentedColormap.from_list(
    "tol_veg", ["#F5F7F0", C_YELLOW, C_GREEN, "#104A1D"], N=256
)
CMAP_WATER = LinearSegmentedColormap.from_list(
    "tol_water", ["#F4F8FB", C_CYAN, C_BLUE, "#183354"], N=256
)
CMAP_TOPO = LinearSegmentedColormap.from_list(
    "tol_topo", ["#F3F6EE", C_GREEN, C_YELLOW, C_PURPLE], N=256
)
CMAP_CLAY = LinearSegmentedColormap.from_list(
    "tol_clay", ["#F7F5E8", C_YELLOW, C_RED, "#7A2048"], N=256
)

# Larger print-ready typography sized for portrait journal widths (9-11 in canvas -> 6.5 in print)
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 10.0,
        "axes.titlesize": 10.8,
        "axes.labelsize": 10.0,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 8.8,
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    }
)


# ---------------------------------------------------------------------------
# Shared Helpers
# ---------------------------------------------------------------------------
def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"  [SAVED] {stem}.png & .pdf")


def load_bd_border_segments() -> list[np.ndarray]:
    geo = json.loads((RAW_DIR / "bd_boundary.geojson").read_text(encoding="utf-8"))
    segs: list[np.ndarray] = []
    for feat in geo.get("features", []):
        geom = feat["geometry"]
        gtype = geom["type"]
        if gtype == "Polygon":
            for ring in geom["coordinates"]:
                segs.append(np.asarray(ring, dtype=float))
        elif gtype == "MultiPolygon":
            for poly in geom["coordinates"]:
                for ring in poly:
                    segs.append(np.asarray(ring, dtype=float))
    return segs


BD_SEGS = load_bd_border_segments()


def overlay_bd_border(ax: plt.Axes, lw: float = 0.6, color: str = "#2A2A2A", zorder: int = 4) -> None:
    lc = LineCollection(BD_SEGS, colors=color, linewidths=lw, zorder=zorder)
    ax.add_collection(lc)


def panel_tag(ax: plt.Axes, letter: str, title: str = "", x: float = 0.0, y: float = 1.03) -> None:
    ax.text(
        x, y, letter, transform=ax.transAxes,
        fontsize=12.5, fontweight="bold", va="bottom", ha="left", color=C_DARK,
    )
    if title:
        ax.set_title(title, fontsize=10.4, fontweight="normal", loc="center", pad=7, color=C_DARK)


def despine(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#E2E5E9", lw=0.6, ls="--", zorder=0)
    ax.set_axisbelow(True)


def style_map_ax(
    ax: plt.Axes,
    letter: str,
    title: str,
    extent: list[float],
    show_x: bool = True,
    show_y: bool = True,
    add_border: bool = True,
) -> None:
    ax.set_aspect("equal")
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_facecolor(C_LIGHTBG)
    if add_border:
        overlay_bd_border(ax)
    ax.set_xticks([89, 90, 91, 92])
    ax.set_xticklabels(["89°E", "90°E", "91°E", "92°E"] if show_x else [])
    ax.set_yticks([21, 22, 23, 24, 25, 26])
    ax.set_yticklabels(["21°N", "22°N", "23°N", "24°N", "25°N", "26°N"] if show_y else [])
    panel_tag(ax, letter, title)


def load_grid_meta() -> tuple[np.ndarray, np.ndarray, list[float], np.ndarray]:
    with nc.Dataset(PROC_DIR / "BD_SoilMoisture_1km_static_ancillary.nc", "r") as ds:
        lats = ds.variables["lat"][:]
        lons = ds.variables["lon"][:]
        lm = ds.variables["land_mask"][:] > 0
    extent = [float(lons.min()), float(lons.max()), float(lats.min()), float(lats.max())]
    return lats, lons, extent, lm


# ---------------------------------------------------------------------------
# FIG 02: Study Area & Static Controls — 2x2 Portrait Grid (2x larger maps!)
# ---------------------------------------------------------------------------
def build_fig02_study_area(extent: list[float]) -> None:
    print("[Fig02] Building 2x2 Study Area & Physical Controls map...")
    st = np.load(SERIES_1KM_DIR / "static_1km.npz")["data"]
    dw = np.load(SERIES_1KM_DIR / "annual_dw_1km.npz")["data"]
    bd = np.isfinite(st[7]) & (st[7] > 0.5)

    elev = np.where(bd, np.clip(st[3], 0, 80), np.nan)
    clay = np.where(bd, st[1], np.nan)
    crops = np.where(bd, np.nanmean(dw[:, 0, :, :], axis=0) * 100.0, np.nan)
    poro = np.where(bd & (st[6] <= 0.5), st[5], np.nan)

    sites = pd.read_csv(RAW_DIR / "bd_field_studies_sm.csv")
    zoom_boxes = [
        ("Barind–Jamuna", 88.35, 24.15, 89.85, 25.25, C_RED),
        ("Sylhet Haor", 90.85, 24.35, 91.95, 25.25, C_BLUE),
        ("Khulna Coast", 88.95, 21.85, 90.15, 22.95, C_PURPLE),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(9.8, 10.6), constrained_layout=True)

    im0 = axes[0, 0].imshow(elev, cmap=CMAP_TOPO, vmin=0, vmax=80, extent=extent)
    style_map_ax(axes[0, 0], "a", "Elevation, zoom boxes & sites", extent, show_x=False, show_y=True)
    for lbl, x0, y0, x1, y1, col in zoom_boxes:
        rect = mpatches.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=col, lw=1.6, ls="--", zorder=5)
        axes[0, 0].add_patch(rect)
    axes[0, 0].scatter(sites["lon"], sites["lat"], c=C_DARK, edgecolor="white", s=46, lw=0.9, zorder=6)
    offsets = {
        "BRRI_Gazipur": (0.12, -0.22),
        "BAU_Mymensingh": (-0.68, 0.14),
        "Barind_Rajshahi": (-0.12, -0.34),
        "Khulna_Polder": (0.12, -0.18),
        "Sylhet_Haor_Margin": (-0.48, 0.18),
    }
    for _, r in sites.iterrows():
        sid = r["site_id"]
        dx, dy = offsets.get(sid, (0.08, 0.08))
        axes[0, 0].text(
            r["lon"] + dx, r["lat"] + dy, sid.split("_")[0], fontsize=8.4, fontweight="bold", color=C_DARK,
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#888888", lw=0.5, alpha=0.90), zorder=7
        )
    axes[0, 0].plot([88.25, 89.22], [20.95, 20.95], color=C_DARK, lw=2.4, zorder=7)
    axes[0, 0].text(88.73, 21.08, "100 km", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=C_DARK)
    axes[0, 0].annotate(
        "N", xy=(92.35, 26.42), xytext=(92.35, 25.85),
        ha="center", va="center", fontsize=9.2, fontweight="bold", color=C_DARK,
        arrowprops=dict(arrowstyle="-|>", color=C_DARK, lw=1.3), zorder=7
    )
    cb0 = fig.colorbar(im0, ax=axes[0, 0], fraction=0.044, pad=0.025)
    cb0.set_label("Elevation (m, capped 80 m)", fontsize=9.0)

    im1 = axes[0, 1].imshow(clay, cmap=CMAP_CLAY, vmin=15, vmax=50, extent=extent)
    style_map_ax(axes[0, 1], "b", "Topsoil clay (0–5 cm)", extent, show_x=False, show_y=False)
    cb1 = fig.colorbar(im1, ax=axes[0, 1], fraction=0.044, pad=0.025)
    cb1.set_label("Clay fraction (%)", fontsize=9.0)

    im2 = axes[1, 0].imshow(crops, cmap=CMAP_VEG, vmin=0, vmax=85, extent=extent)
    style_map_ax(axes[1, 0], "c", "Cropland fraction (2016–2025)", extent, show_x=True, show_y=True)
    cb2 = fig.colorbar(im2, ax=axes[1, 0], fraction=0.044, pad=0.025)
    cb2.set_label("Dynamic World crops (%)", fontsize=9.0)

    im3 = axes[1, 1].imshow(poro, cmap=CMAP_WATER, vmin=0.43, vmax=0.56, extent=extent)
    style_map_ax(axes[1, 1], "d", "Soil porosity (Saxton–Rawls)", extent, show_x=True, show_y=False)
    cb3 = fig.colorbar(im3, ax=axes[1, 1], fraction=0.044, pad=0.025)
    cb3.set_label(r"Porosity ($\mathrm{m^3\,m^{-3}}$)", fontsize=9.0)

    save_fig(fig, "Fig02_StudyArea_and_Controls")


# ---------------------------------------------------------------------------
# FIG 03: Non-Circular Benchmarks & AoA — 2x2 Portrait Grid
# ---------------------------------------------------------------------------
def build_fig03_benchmarks_and_aoa(extent: list[float]) -> None:
    print("[Fig03] Building 2x2 Non-Circular A-vs-B Benchmarks & AoA figure...")
    nc_res = json.loads((INTERIM_DIR / "phase2_noncircular_a_vs_b.json").read_text(encoding="utf-8"))
    sp_res = json.loads((INTERIM_DIR / "phase2_delta_llto_spatial_audit.json").read_text(encoding="utf-8"))
    with nc.Dataset(PROC_DIR / "BD_SoilMoisture_1km_static_ancillary.nc", "r") as ds:
        aoa_di = np.ma.filled(ds.variables["aoa_di_map"][:], np.nan).astype(np.float32)
        aoa_thr = float(getattr(ds.variables["aoa_di_map"], "aoa_threshold", 2.385))

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 8.8), constrained_layout=True)

    # Panel a: 36 -> 9 km SMAP
    ax0 = axes[0, 0]
    m_keys = ["Coarse_Bilinear", "Route_A_Das_DualPol", "Route_B_RF_Residual", "Route_B_Delta_RF", "Route_B_Delta_GBT"]
    m_lbls = ["Coarse\nBilinear", "Route A\n(Das)", "Naive\nRF+Res", "Route B-Δ\n(RF)", "Route B-Δ\n(GBT)"]
    m_cols = [C_GREY, C_YELLOW, C_RED, C_BLUE, C_PURPLE]
    smap_r = [nc_res["benchmark_36km_to_9km_smap"][k]["subgrid_anomaly"]["r"] for k in m_keys]
    smap_u = [nc_res["benchmark_36km_to_9km_smap"][k]["total_9km"]["ubrmse"] for k in m_keys]
    x = np.arange(len(m_keys))
    bars = ax0.bar(x, smap_r, color=m_cols, width=0.60, edgecolor=C_DARK, linewidth=0.6, zorder=3)
    for b, rv, uv in zip(bars, smap_r, smap_u):
        ax0.text(b.get_x() + b.get_width() / 2, rv + 0.015, f"{rv:.2f}\n({uv:.3f})",
                 ha="center", va="bottom", fontsize=8.3, color=C_DARK)
    ax0.set_xticks(x)
    ax0.set_xticklabels(m_lbls, fontsize=8.6)
    ax0.set_ylim(0, 0.68)
    ax0.set_ylabel("Sub-grid spatial anomaly $r$")
    despine(ax0)
    panel_tag(ax0, "a", "36→9 km SMAP (2023); (ubRMSE)")

    # Panel b: 27 -> 9 km ERA5-Land OSSE under 40 km Spatial-Block LLTO
    ax1 = axes[0, 1]
    sp_keys = ["Coarse_Bilinear", "Route_A_Das_DualPol", "Delta_Ridge_Full", "Delta_RF_DynOnly", "Delta_RF_Full"]
    sp_lbls = ["Coarse\nBilinear", "Route A\n(Das)", "Δ-Ridge\n(Full)", "Δ-RF\n(DynOnly)", "Δ-RF\n(Full)"]
    sp_cols = [C_GREY, C_YELLOW, C_CYAN, C_BLUE, C_RED]
    sp_r = [sp_res["era5_27_to_9_llto"][k]["subgrid"]["r"] for k in sp_keys]
    sp_u = [sp_res["era5_27_to_9_llto"][k]["total"]["ubrmse"] for k in sp_keys]
    bars1 = ax1.bar(x, sp_r, color=sp_cols, width=0.60, edgecolor=C_DARK, linewidth=0.6, zorder=3)
    for b, rv, uv in zip(bars1, sp_r, sp_u):
        ax1.text(b.get_x() + b.get_width() / 2, rv + 0.008, f"{rv:.3f}\n({uv:.4f})",
                 ha="center", va="bottom", fontsize=8.3, color=C_DARK)
    ax1.axhline(sp_r[0], color="#666666", lw=1.0, ls=":", zorder=2)
    ax1.set_xticks(x)
    ax1.set_xticklabels(sp_lbls, fontsize=8.6)
    ax1.set_ylim(0, 0.31)
    ax1.set_ylabel("Unseen-region sub-grid $r$")
    despine(ax1)
    panel_tag(ax1, "b", "27→9 km ERA5 OSSE (40 km LLTO)")

    # Panel c: Spatial AoA Dissimilarity Index map (0.01°)
    ax2 = axes[1, 0]
    im = ax2.imshow(aoa_di, cmap=CMAP_ERR, vmin=0, vmax=aoa_thr * 1.6, extent=extent)
    style_map_ax(ax2, "c", f"9→1 km AoA DI (thr = {aoa_thr:.2f})", extent, show_x=True, show_y=True)
    cb = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.025)
    cb.set_label("Dissimilarity Index (DI)", fontsize=9.0)

    # Panel d: Seasonal Inside-AoA Coverage (%)
    ax3 = axes[1, 1]
    aoa_s = nc_res["aoa_9km_to_1km_2023"]["seasons"]
    s_order = ["feb", "may", "aug", "nov"]
    s_names = ["Feb\n(Boro)", "May\n(Dry)", "Aug\n(Monsoon)", "Nov\n(Recess.)"]
    in_pct = [aoa_s[k]["inside_aoa_pct"] for k in s_order]
    med_di = [aoa_s[k]["median_di"] for k in s_order]
    s_cols = [C_CYAN, C_YELLOW, C_BLUE, C_GREEN]
    xx = np.arange(4)
    b3 = ax3.bar(xx, in_pct, color=s_cols, width=0.56, edgecolor=C_DARK, linewidth=0.6, zorder=3)
    for b, p, d in zip(b3, in_pct, med_di):
        ax3.text(b.get_x() + b.get_width() / 2, p + 1.8, f"{p:.1f}%\nDI = {d:.2f}",
                 ha="center", va="bottom", fontsize=8.5, color=C_DARK)
    ax3.set_xticks(xx)
    ax3.set_xticklabels(s_names, fontsize=8.8)
    ax3.set_ylim(0, 104)
    ax3.set_ylabel("Pixels inside AoA (%)")
    despine(ax3)
    panel_tag(ax3, "d", "Seasonal AoA coverage (2023)")

    save_fig(fig, "Fig03_NonCircular_Benchmarks_and_AoA")


# ---------------------------------------------------------------------------
# FIG 04: Visual Zoom Comparison — Tighter 3x4 canvas for crisp readability
# ---------------------------------------------------------------------------
def build_fig04_zoom_comparison(lats: np.ndarray, lons: np.ndarray) -> None:
    print("[Fig04] Building High-Res Zoom Comparison (SMAP 9 km vs Route A vs Route B)...")
    smap23 = np.load(INTERIM_DIR / "daily_9km" / "daily_smap_chirps_2023.npz")["smap_am"]
    st = np.load(SERIES_1KM_DIR / "static_1km.npz")["data"]
    bd = np.isfinite(st[7]) & (st[7] > 0.5)
    H1, W1 = len(lats), len(lons)

    cases = [
        ("Barind–Jamuna\n(May 2023, dry)", (88.35, 24.15, 89.85, 25.25), 120, 151, 0.14, 0.42),
        ("Sylhet Haor Basin\n(Aug 2023, monsoon)", (90.85, 24.35, 91.95, 25.25), 212, 243, 0.30, 0.60),
        ("Khulna–Barishal Coast\n(Nov 2023, recession)", (88.95, 21.85, 90.15, 22.95), 304, 334, 0.20, 0.50),
    ]
    col_titles = [
        "SMAP /006 (9 km)",
        "Route A: Das (0.01°)",
        "Route B-Δ: RF (0.01°)",
        "Diff. (B − A)",
    ]
    letters = "abcdefghijkl"

    with nc.Dataset(PROC_DIR / "BD_SoilMoisture_1km_2023.nc", "r") as ds:
        fig, axes = plt.subplots(3, 4, figsize=(12.2, 9.2), constrained_layout=True)

        for r_i, (row_lbl, (x0, y0, x1, y1), d0, d1, vmin, vmax) in enumerate(cases):
            with np.errstate(all="ignore"):
                rf_m = np.nanmean(np.ma.filled(ds.variables["sm_rf"][d0:d1], np.nan).astype(np.float32), axis=0)
                ph_m = np.nanmean(np.ma.filled(ds.variables["sm_phys"][d0:d1], np.nan).astype(np.float32), axis=0)
                sm9_m = np.nanmean(smap23[d0:d1], axis=0)

            sm9_blocky = zoom(np.nan_to_num(sm9_m, nan=-1.0), zoom=(H1 / sm9_m.shape[0], W1 / sm9_m.shape[1]), order=0)
            sm9_blocky = np.where(bd & (sm9_blocky > 0), sm9_blocky, np.nan)

            c_idx = np.where((lons >= x0) & (lons <= x1))[0]
            r_idx = np.where((lats >= y0) & (lats <= y1))[0]
            r_sl = slice(int(r_idx.min()), int(r_idx.max()) + 1)
            c_sl = slice(int(c_idx.min()), int(c_idx.max()) + 1)
            z_ext = [float(lons[c_idx.min()]), float(lons[c_idx.max()]), float(lats[r_idx.max()]), float(lats[r_idx.min()])]

            arrs = [sm9_blocky[r_sl, c_sl], ph_m[r_sl, c_sl], rf_m[r_sl, c_sl], (rf_m - ph_m)[r_sl, c_sl]]
            for c_i in range(4):
                ax = axes[r_i, c_i]
                if c_i < 3:
                    im = ax.imshow(arrs[c_i], cmap=CMAP_SM, vmin=vmin, vmax=vmax, extent=z_ext)
                    if c_i == 2:
                        im_sm = im
                else:
                    im_df = ax.imshow(arrs[c_i], cmap=CMAP_DIV, vmin=-0.035, vmax=0.035, extent=z_ext)
                overlay_bd_border(ax, lw=0.7)
                ax.set_aspect("equal")
                ax.set_xlim(z_ext[0], z_ext[1])
                ax.set_ylim(z_ext[2], z_ext[3])
                ax.set_facecolor(C_LIGHTBG)
                panel_tag(ax, letters[r_i * 4 + c_i], col_titles[c_i] if r_i == 0 else "")
                if c_i == 0:
                    ax.set_ylabel(row_lbl, fontweight="bold", fontsize=9.2)
                else:
                    ax.set_yticklabels([])
                ax.tick_params(labelsize=8.0)

            cb_sm = fig.colorbar(im_sm, ax=axes[r_i, :3], fraction=0.017, pad=0.015)
            cb_sm.set_label(r"SM ($\mathrm{m^3\,m^{-3}}$)", fontsize=8.8)
            cb_df = fig.colorbar(im_df, ax=axes[r_i, 3], fraction=0.048, pad=0.025)
            cb_df.set_label(r"$\Delta$SM", fontsize=8.8)

    save_fig(fig, "Fig04_Zoom_SMAP9km_vs_RouteA_vs_RouteB")


# ---------------------------------------------------------------------------
# FIG 05: Daily Gap-Filling & UQ — 2-Row Portrait Layout (large & clear!)
# ---------------------------------------------------------------------------
def build_fig05_gapfill_and_uq() -> None:
    print("[Fig05] Building 2-row Daily Gap-Filling & Uncertainty Calibration figure...")
    diag = json.loads((INTERIM_DIR / "phase3_gapfill_and_uq_diagnostics.json").read_text(encoding="utf-8"))
    gf = diag["gapfill_diagnostics"]
    uq = diag["uq_calibration"]

    fig = plt.figure(figsize=(10.2, 7.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0])

    # Panel a: Wide top panel across both columns
    ax0 = fig.add_subplot(gs[0, :])
    sc_keys = ["gap_6d_stride", "gap_12d_stride", "outage_35d_monsoon"]
    sc_lbls = ["6-day gap", "12-day gap", "35-day monsoon SMAP outage"]
    x = np.arange(3)
    w = 0.24
    v_pure = [gf["scenarios_2023"][k]["pure_drydown_ubrmse"] for k in sc_keys]
    v_caus = [gf["scenarios_2023"][k]["causal_wb_ubrmse"] for k in sc_keys]
    v_bidi = [gf["scenarios_2023"][k]["bidir_wb_ubrmse"] for k in sc_keys]

    ax0.bar(x - w, v_pure, width=w, color=C_GREY, edgecolor=C_DARK, lw=0.6, label=r"Pure drydown ($\alpha=0$)", zorder=3)
    ax0.bar(x, v_caus, width=w, color=C_CYAN, edgecolor=C_DARK, lw=0.6, label="Causal CHIRPS water balance", zorder=3)
    ax0.bar(x + w, v_bidi, width=w, color=C_BLUE, edgecolor=C_DARK, lw=0.6, label="Bidirectional CHIRPS water balance (ours)", zorder=3)
    for i, (vp, vc, vb) in enumerate(zip(v_pure, v_caus, v_bidi)):
        pct = 100.0 * (vb - vp) / vp
        ax0.text(x[i] - w, vp + 0.002, f"{vp:.4f}", ha="center", va="bottom", fontsize=8.4, color="#555555")
        ax0.text(x[i], vc + 0.002, f"{vc:.4f}", ha="center", va="bottom", fontsize=8.4, color=C_DARK)
        ax0.text(x[i] + w, vb + 0.002, f"{vb:.4f} ({pct:.0f}%)", ha="center", va="bottom",
                 fontsize=8.6, fontweight="bold", color=C_BLUE)
    ax0.set_xticks(x)
    ax0.set_xticklabels(sc_lbls, fontsize=9.6)
    ax0.set_ylim(0, 0.104)
    ax0.set_ylabel(r"Drop-out ubRMSE ($\mathrm{m^3\,m^{-3}}$)")
    ax0.legend(frameon=False, loc="upper left", ncol=3, fontsize=8.8)
    despine(ax0)
    panel_tag(ax0, "a", "2023 synthetic drop-out gap-fill validation")

    # Panel b: Bottom-left — Seasonal gap uncertainty curve
    ax1 = fig.add_subplot(gs[1, 0])
    curve = gf["seasonal_sigma_gap_curve"]
    dts = sorted(int(k) for k in curve.keys())
    dry_v = [curve[str(d)]["dry"] for d in dts]
    mon_v = [curve[str(d)]["monsoon"] for d in dts]
    ax1.plot(dts, dry_v, "o-", color=C_RED, lw=2.2, ms=6.2, label="Dry / non-monsoon", zorder=3)
    ax1.plot(dts, mon_v, "s-", color=C_BLUE, lw=2.2, ms=6.2, label="Monsoon (Jun–Sep)", zorder=3)
    ax1.set_xticks(dts)
    ax1.set_ylim(0.044, 0.068)
    ax1.set_xlabel(r"Days to nearest observation ($\Delta t$)")
    ax1.set_ylabel(r"Empirical gap error $\sigma_{\mathrm{gap}}$ ($\mathrm{m^3\,m^{-3}}$)")
    ax1.legend(frameon=False, loc="lower right")
    despine(ax1)
    panel_tag(ax1, "b", "Seasonal gap-fill uncertainty")

    # Panel c: Bottom-right — Reliability diagram
    ax2 = fig.add_subplot(gs[1, 1])
    rp = np.array(uq["reliability_pred_sigma"])
    re = np.array(uq["reliability_emp_rmse"])
    lim = max(rp.max(), re.max()) * 1.12
    ax2.plot([0, lim], [0, lim], "--", color="#666666", lw=1.3, label="Ideal 1:1 calibration", zorder=2)
    ax2.plot(rp, re, "o-", color=C_GREEN, lw=2.2, ms=6.2, label="Conformalized UQ RF", zorder=3)
    ax2.text(
        0.05, 0.68,
        f"68% PICP = {uq['picp_68_all_pct']:.1f}%\n"
        f"  Dry: {uq['picp_68_dry_pct']:.1f}% | Mon: {uq['picp_68_monsoon_pct']:.1f}%\n"
        f"95% PICP = {uq['picp_95_all_pct']:.1f}%",
        transform=ax2.transAxes, fontsize=8.6, color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.32", fc="#F7F8FA", ec=C_GREEN, lw=0.9),
    )
    ax2.set_xlim(0.01, lim)
    ax2.set_ylim(0.01, lim)
    ax2.set_xlabel(r"Predicted uncertainty $\sigma_{\mathrm{model}}$ ($\mathrm{m^3\,m^{-3}}$)")
    ax2.set_ylabel(r"Empirical held-out RMSE ($\mathrm{m^3\,m^{-3}}$)")
    ax2.legend(frameon=False, loc="lower right")
    despine(ax2)
    panel_tag(ax2, "c", "Uncertainty reliability (2023)")

    save_fig(fig, "Fig05_GapFill_and_UQ_Calibration")


# ---------------------------------------------------------------------------
# FIG 06: 4-Season Climatology + Boro Dome — 3x2 Portrait Grid (2x larger maps!)
# ---------------------------------------------------------------------------
def build_fig06_climatology_and_boro_dome(lats: np.ndarray, lons: np.ndarray, extent: list[float]) -> None:
    print("[Fig06] Building 3x2 4-Season Climatology & Boro Irrigation Dome figure...")
    with nc.Dataset(PROC_DIR / "BD_SoilMoisture_1km_static_ancillary.nc", "r") as ds:
        clim = np.ma.filled(ds.variables["climatology_2016_2025"][:], np.nan).astype(np.float32)

    with np.errstate(all="ignore"):
        s_boro = np.nanmean(clim[0:59], axis=0)
        s_dry = np.nanmean(clim[90:151], axis=0)
        s_mon = np.nanmean(clim[181:273], axis=0)
        s_rec = np.nanmean(clim[273:334], axis=0)
        amp = s_mon - s_dry

    era5_jf = []
    for yr in range(2016, 2026):
        z = np.load(VAL_DIR / f"collocation_refs_{yr}.npz")["data"]
        era5_jf.append(np.nanmean(z[0:4, 0, :, :], axis=0))
    era5_jf_9k = np.nanmean(np.stack(era5_jf, axis=0), axis=0)
    era5_jf_1k = zoom(np.nan_to_num(era5_jf_9k, nan=0.20), zoom=(len(lats) / 69.0, len(lons) / 53.0), order=1)
    boro_dome = np.where(np.isfinite(s_boro), s_boro - era5_jf_1k, np.nan)

    fig, axes = plt.subplots(3, 2, figsize=(9.6, 13.0), constrained_layout=True)

    seasons = [
        ((0, 0), "a", s_boro, "Winter / Boro (Jan–Feb)"),
        ((0, 1), "b", s_dry, "Pre-monsoon dry (Apr–May)"),
        ((1, 0), "c", s_mon, "Peak monsoon (Jul–Sep)"),
        ((1, 1), "d", s_rec, "Post-monsoon (Oct–Nov)"),
    ]
    top_axes = []
    for (r_i, c_i), tag, arr, ttl in seasons:
        ax = axes[r_i, c_i]
        im = ax.imshow(arr, cmap=CMAP_SM, vmin=0.14, vmax=0.58, extent=extent)
        style_map_ax(ax, tag, ttl, extent, show_x=False, show_y=(c_i == 0))
        ax.text(
            0.04, 0.04, f"Mean: {float(np.nanmean(arr)):.3f}", transform=ax.transAxes,
            fontsize=8.6, fontweight="bold", color=C_DARK,
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#888888", lw=0.5, alpha=0.90), zorder=6
        )
        top_axes.append(ax)
    cb_top = fig.colorbar(im, ax=top_axes, fraction=0.025, pad=0.015)
    cb_top.set_label(r"Climatological soil moisture ($\mathrm{m^3\,m^{-3}}$)", fontsize=9.4)

    ax_e = axes[2, 0]
    norm_e = TwoSlopeNorm(vmin=-0.12, vcenter=0.0, vmax=0.34)
    im_e = ax_e.imshow(boro_dome, cmap=CMAP_DIV, norm=norm_e, extent=extent)
    style_map_ax(ax_e, "e", "Boro dome: BD-SM − ERA5 (Jan–Feb)", extent, show_x=True, show_y=True)
    ax_e.text(
        0.03, 0.04,
        f"Mean: {float(np.nanmean(boro_dome)):+.3f} | P90: {float(np.nanpercentile(boro_dome[~np.isnan(boro_dome)], 90)):+.3f}",
        transform=ax_e.transAxes, fontsize=8.4, fontweight="bold", color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_BLUE, lw=0.75, alpha=0.92), zorder=6
    )
    cb_e = fig.colorbar(im_e, ax=ax_e, fraction=0.044, pad=0.02)
    cb_e.set_label(r"BD-SM − ERA5 ($\mathrm{m^3\,m^{-3}}$)", fontsize=8.8)

    ax_f = axes[2, 1]
    im_f = ax_f.imshow(amp, cmap=CMAP_WATER, vmin=0.05, vmax=0.35, extent=extent)
    style_map_ax(ax_f, "f", "Seasonal range (Jul–Sep − Apr–May)", extent, show_x=True, show_y=False)
    ax_f.text(
        0.03, 0.04,
        f"Mean range: {float(np.nanmean(amp)):.3f}",
        transform=ax_f.transAxes, fontsize=8.6, fontweight="bold", color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#888888", lw=0.5, alpha=0.92), zorder=6
    )
    cb_f = fig.colorbar(im_f, ax=ax_f, fraction=0.044, pad=0.02)
    cb_f.set_label(r"Amplitude $\Delta$SM ($\mathrm{m^3\,m^{-3}}$)", fontsize=8.8)

    save_fig(fig, "Fig06_Four_Season_Climatology_and_Boro_Dome")


# ---------------------------------------------------------------------------
# FIG 07: Multi-Product Comparison — 4x2 Portrait Grid (Feb vs Aug side-by-side!)
# ---------------------------------------------------------------------------
def build_fig07_multiproduct_comparison(lats: np.ndarray, lons: np.ndarray, extent: list[float]) -> None:
    print("[Fig07] Building 4x2 Portrait Multi-Product Spatial Comparison...")
    with nc.Dataset(PROC_DIR / "BD_SoilMoisture_1km_static_ancillary.nc", "r") as ds:
        clim = np.ma.filled(ds.variables["climatology_2016_2025"][:], np.nan).astype(np.float32)
    st = np.load(SERIES_1KM_DIR / "static_1km.npz")["data"]
    bd_1k = np.isfinite(st[7]) & (st[7] > 0.5)
    H1, W1 = len(lats), len(lons)

    with np.errstate(all="ignore"):
        bd_feb = np.nanmean(clim[31:59], axis=0)
        bd_aug = np.nanmean(clim[212:243], axis=0)

    refs_feb = {k: [] for k in ["era5", "gldas", "smap_l4"]}
    refs_aug = {k: [] for k in ["era5", "gldas", "smap_l4"]}
    for yr in range(2016, 2026):
        ra = np.load(VAL_DIR / f"collocation_refs_{yr}.npz")["data"]
        refs_feb["era5"].append(np.nanmean(ra[2:4, 0], axis=0))
        refs_feb["gldas"].append(np.nanmean(ra[2:4, 1], axis=0))
        refs_feb["smap_l4"].append(np.nanmean(ra[2:4, 3], axis=0))
        refs_aug["era5"].append(np.nanmean(ra[13:16, 0], axis=0))
        refs_aug["gldas"].append(np.nanmean(ra[13:16, 1], axis=0))
        refs_aug["smap_l4"].append(np.nanmean(ra[13:16, 3], axis=0))

    def to_native(arr9: np.ndarray) -> np.ndarray:
        up = zoom(np.nan_to_num(arr9, nan=-1.0), zoom=(H1 / 69.0, W1 / 53.0), order=0)
        return np.where(bd_1k & (up > 0), up, np.nan)

    prod_rows = [
        ("This study\n(0.01° / ~1 km)", bd_feb, bd_aug),
        ("SMAP Level-4\n(9 km)", to_native(np.nanmean(refs_feb["smap_l4"], axis=0)), to_native(np.nanmean(refs_aug["smap_l4"], axis=0))),
        ("ERA5-Land\n(9 km, unirrig.)", to_native(np.nanmean(refs_feb["era5"], axis=0)), to_native(np.nanmean(refs_aug["era5"], axis=0))),
        ("GLDAS-Noah\n(25 km, unirrig.)", to_native(np.nanmean(refs_feb["gldas"], axis=0)), to_native(np.nanmean(refs_aug["gldas"], axis=0))),
    ]
    col_headers = ["February (Boro irrigation)", "August (Peak monsoon)"]
    letters = "abcdefgh"

    fig, axes = plt.subplots(4, 2, figsize=(8.2, 13.4), constrained_layout=True)
    for r_i, (r_lbl, arr_f, arr_a) in enumerate(prod_rows):
        for c_i, arr in enumerate([arr_f, arr_a]):
            ax = axes[r_i, c_i]
            im = ax.imshow(arr, cmap=CMAP_SM, vmin=0.14, vmax=0.58, extent=extent)
            style_map_ax(ax, letters[r_i * 2 + c_i], col_headers[c_i] if r_i == 0 else "", extent, show_x=(r_i == 3), show_y=(c_i == 0))
            if c_i == 0:
                ax.set_ylabel(r_lbl, fontweight="bold", fontsize=9.6)
            ax.text(
                0.04, 0.04, f"Mean: {float(np.nanmean(arr)):.3f}", transform=ax.transAxes,
                fontsize=8.6, fontweight="bold", color=C_DARK,
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#888888", lw=0.5, alpha=0.90), zorder=6
            )

    cb = fig.colorbar(im, ax=axes.ravel().tolist(), orientation="horizontal", fraction=0.022, pad=0.018, aspect=36)
    cb.set_label(r"Volumetric surface soil moisture ($\mathrm{m^3\,m^{-3}}$)", fontsize=9.6)
    save_fig(fig, "Fig07_MultiProduct_Comparison_Feb_Aug")


# ---------------------------------------------------------------------------
# FIG 08: Six Iconic Extremes — Compact 3x2 Portrait Grid (bigger maps!)
# ---------------------------------------------------------------------------
def build_fig08_hydrological_extremes(extent: list[float]) -> None:
    print("[Fig08] Building 3x2 Portrait Iconic Flood & Drought Anomaly Maps...")
    events = [
        ("a", 2017, "2017-08-10", "2017-08-25", "Aug 2017 mega-flood\n(Jamuna–Teesta–Sylhet)"),
        ("b", 2019, "2019-04-15", "2019-05-10", "Apr–May 2019 drought\n(Pre-monsoon western deficit)"),
        ("c", 2020, "2020-07-10", "2020-07-31", "Jul 2020 prolonged flood\n(Brahmaputra–Jamuna basin)"),
        ("d", 2022, "2022-06-15", "2022-06-30", "Jun 2022 Sylhet flood\n(Record Haor & NE saturation)"),
        ("e", 2023, "2023-04-10", "2023-04-30", "Apr 2023 heatwave drought\n(Barind & western dry core)"),
        ("f", 2024, "2024-08-18", "2024-08-31", "Aug 2024 eastern flood\n(Feni–Cumilla–Noakhali)"),
    ]
    epoch = dt.date(2015, 1, 1)
    fig, axes = plt.subplots(3, 2, figsize=(9.4, 13.0), constrained_layout=True)

    for idx_e, (ax, (tag, yr, d0_s, d1_s, title)) in enumerate(zip(axes.ravel(), events)):
        d0, d1 = dt.date.fromisoformat(d0_s), dt.date.fromisoformat(d1_s)
        with nc.Dataset(PROC_DIR / f"BD_SoilMoisture_1km_{yr}.nc", "r") as ds:
            tv = ds.variables["time"][:]
            dates = [epoch + dt.timedelta(days=int(v)) for v in tv]
            ii = [i for i, d in enumerate(dates) if d0 <= d <= d1]
            anom = np.ma.filled(ds.variables["sm_anom"][ii, :, :], np.nan).astype(np.float32)
            with np.errstate(all="ignore"):
                anom_m = np.nanmean(anom, axis=0)
        im = ax.imshow(anom_m, cmap=CMAP_DIV, vmin=-0.12, vmax=0.12, extent=extent)
        style_map_ax(ax, tag, title, extent, show_x=(idx_e >= 4), show_y=(idx_e % 2 == 0))
        nat_mean = float(np.nanmean(anom_m))
        ax.text(
            0.04, 0.04, f"Nat. $\\Delta$: {nat_mean:+.3f}", transform=ax.transAxes,
            fontsize=8.6, fontweight="bold", color=C_DARK,
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#888888", lw=0.5, alpha=0.90), zorder=6
        )

    cb = fig.colorbar(im, ax=axes.ravel().tolist(), orientation="horizontal", fraction=0.022, pad=0.018, aspect=36)
    cb.set_label(r"Soil moisture anomaly vs. 2016–2025 climatology ($\mathrm{m^3\,m^{-3}}$)", fontsize=9.6)
    save_fig(fig, "Fig08_Hydrological_Extremes_2017_2024")


# ---------------------------------------------------------------------------
# FIG 09: Quadruple Collocation & 1 km Skill — 2x2 Portrait Grid
# ---------------------------------------------------------------------------
def build_fig09_quadruple_collocation_and_1km(extent: list[float]) -> None:
    print("[Fig09] Building 2x2 Quadruple Collocation Spatial Error, SNR & 1-km Skill figure...")
    val = json.loads((INTERIM_DIR / "phase4_validation_summary.json").read_text(encoding="utf-8"))
    with nc.Dataset(PROC_DIR / "BD_SoilMoisture_1km_static_ancillary.nc", "r") as ds:
        map_sig = np.ma.filled(ds.variables["tc_error_map"][:], np.nan).astype(np.float32)
        map_r2 = np.ma.filled(ds.variables["tc_r2_anom_map"][:], np.nan).astype(np.float32)

    qc = val["collocation_2016_2025"]["route_b_delta_rf"]
    s9 = val["sub9km_independent_skill_2023"]

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 9.6), constrained_layout=True)

    ax0 = axes[0, 0]
    im0 = ax0.imshow(map_sig, cmap=CMAP_ERR, vmin=0.02, vmax=0.09, extent=extent)
    style_map_ax(ax0, "a", f"QC error $\\sigma_\\varepsilon$ (Apr–Nov; med = {qc['QC_Raw_AprNov_sigma_eps']['median']:.4f})", extent, show_x=True, show_y=True)
    cb0 = fig.colorbar(im0, ax=ax0, fraction=0.044, pad=0.025)
    cb0.set_label(r"$\sigma_\varepsilon$ ($\mathrm{m^3\,m^{-3}}$)", fontsize=9.0)

    ax1 = axes[0, 1]
    im1 = ax1.imshow(map_r2, cmap=CMAP_WATER, vmin=0.0, vmax=0.85, extent=extent)
    style_map_ax(ax1, "b", f"QC SNR $R^2_{{\\mathrm{{TC}}}}$ (Apr–Nov; med = {qc['QC_Raw_AprNov_R2_TC']['median']:.3f})", extent, show_x=True, show_y=False)
    cb1 = fig.colorbar(im1, ax=ax1, fraction=0.044, pad=0.025)
    cb1.set_label(r"$R^2_{\mathrm{TC}}$", fontsize=9.0)

    # Panel c: Collocation by regime
    ax2 = axes[1, 0]
    regimes = ["Full year\n(incl. Boro)", "Apr–Nov\n(rainfall)", "31-day\nanomaly"]
    sig_m = [qc["QC_Raw_FullYr_sigma_eps"]["median"], qc["QC_Raw_AprNov_sigma_eps"]["median"], qc["QC_Anom_sigma_eps"]["median"]]
    sig_lo = [sig_m[0] - qc["QC_Raw_FullYr_sigma_eps"]["ci95_lo"], sig_m[1] - qc["QC_Raw_AprNov_sigma_eps"]["ci95_lo"], sig_m[2] - qc["QC_Anom_sigma_eps"]["ci95_lo"]]
    sig_hi = [qc["QC_Raw_FullYr_sigma_eps"]["ci95_hi"] - sig_m[0], qc["QC_Raw_AprNov_sigma_eps"]["ci95_hi"] - sig_m[1], qc["QC_Anom_sigma_eps"]["ci95_hi"] - sig_m[2]]
    r2_m = [qc["QC_Raw_FullYr_R2_TC"]["median"], qc["QC_Raw_AprNov_R2_TC"]["median"], qc["QC_Anom_R2_TC"]["median"]]

    x = np.arange(3)
    w = 0.34
    ax2_r = ax2.twinx()
    b_sig = ax2.bar(x - w / 2, sig_m, width=w, yerr=[sig_lo, sig_hi], capsize=3.5, color=C_RED, edgecolor=C_DARK, lw=0.6, zorder=3)
    b_r2 = ax2_r.bar(x + w / 2, r2_m, width=w, color=C_BLUE, edgecolor=C_DARK, lw=0.6, zorder=3)
    for b, v in zip(b_sig, sig_m):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.003, f"{v:.3f}", ha="center", va="bottom", fontsize=8.4, color=C_DARK)
    for b, v in zip(b_r2, r2_m):
        ax2_r.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=8.4, color=C_BLUE, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(regimes, fontsize=9.0)
    ax2.set_ylim(0, 0.105)
    ax2_r.set_ylim(0, 0.72)
    ax2.set_ylabel(r"QC error $\sigma_\varepsilon$ ($\mathrm{m^3\,m^{-3}}$)", color=C_RED)
    ax2_r.set_ylabel(r"Signal-to-noise $R^2_{\mathrm{TC}}$", color=C_BLUE)
    ax2.spines["top"].set_visible(False)
    ax2_r.spines["top"].set_visible(False)
    ax2.grid(axis="y", color="#E2E5E9", lw=0.6, ls="--", zorder=0)
    ax2.legend([b_sig, b_r2], [r"Error $\sigma_\varepsilon$", r"SNR $R^2_{\mathrm{TC}}$"], frameon=False, loc="upper right", fontsize=8.6)
    panel_tag(ax2, "c", "Collocation by regime (2016–2025)")

    # Panel d: Independent 0.01° skill
    ax3 = axes[1, 1]
    s_lbls = ["Feb\n(Boro)", "May\n(Dry)", "Nov\n(Recess.)"]
    rf_ndmi = [s9["seasons"][k]["rf_vs_s2_ndmi"]["pearson_r"] for k in ["feb", "may", "nov"]]
    ph_ndmi = [s9["seasons"][k]["phys_vs_s2_ndmi"]["pearson_r"] for k in ["feb", "may", "nov"]]
    x3 = np.arange(3)
    ax3.axhline(0, color=C_DARK, lw=0.9, zorder=2)
    ax3.bar(x3 - 0.18, ph_ndmi, width=0.34, color=C_YELLOW, edgecolor=C_DARK, lw=0.6, label="Route A (Das)", zorder=3)
    ax3.bar(x3 + 0.18, rf_ndmi, width=0.34, color=C_BLUE, edgecolor=C_DARK, lw=0.6, label="Route B-Δ (RF)", zorder=3)
    for i, (vp, vr) in enumerate(zip(ph_ndmi, rf_ndmi)):
        ax3.text(x3[i] - 0.18, vp + (0.008 if vp >= 0 else -0.016), f"{vp:+.2f}", ha="center", fontsize=8.4, color=C_DARK)
        ax3.text(x3[i] + 0.18, vr + (0.008 if vr >= 0 else -0.016), f"{vr:+.2f}", ha="center", fontsize=8.4, color=C_DARK)
    vd_rf = s9["variance_decomposition"]["route_b_delta_rf"]["dynamic_variance_pct"]
    vd_ph = s9["variance_decomposition"]["route_a_das"]["dynamic_variance_pct"]
    ax3.text(
        0.44, 0.05,
        f"Sub-9-km dynamic var:\nRF = {vd_rf:.1f}% | Das = {vd_ph:.1f}%",
        transform=ax3.transAxes, fontsize=8.4, color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.28", fc="#F7F8FA", ec="#AAAAAA", lw=0.7),
    )
    ax3.set_xticks(x3)
    ax3.set_xticklabels(s_lbls, fontsize=9.0)
    ax3.set_ylim(-0.17, 0.17)
    ax3.set_ylabel("Sub-9-km $r$ vs. Sentinel-2 NDMI")
    ax3.legend(frameon=False, loc="upper left", fontsize=8.6)
    despine(ax3)
    panel_tag(ax3, "d", "Independent 0.01° skill (2023)")

    save_fig(fig, "Fig09_Quadruple_Collocation_and_1km_Skill")


# ---------------------------------------------------------------------------
# FIG 10: 5-Station Agronomic Consistency — 2x3 Grid (2.5x larger panels!)
# ---------------------------------------------------------------------------
def build_fig10_agronomic_validation() -> None:
    print("[Fig10] Building 2x3 Agronomic Seasonal Consistency figure...")
    val = json.loads((INTERIM_DIR / "phase4_validation_summary.json").read_text(encoding="utf-8"))
    agro = val["agronomic_consistency_2016_2025"]
    sites = pd.read_csv(RAW_DIR / "bd_field_studies_sm.csv")

    fig, axes = plt.subplots(2, 3, figsize=(10.6, 6.8), constrained_layout=True)
    flat_axes = axes.ravel()
    m_x = np.arange(1, 13)
    letters = "abcde"
    pretty_names = {
        "BRRI_Gazipur": "BRRI Gazipur (Madhupur)",
        "BAU_Mymensingh": "BAU Mymensingh (Brahmaputra)",
        "Barind_Rajshahi": "Barind Rajshahi (High Barind)",
        "Khulna_Polder": "Khulna Polder (Tidal Plain)",
        "Sylhet_Haor_Margin": "Sylhet Haor Margin (Wetland)",
    }

    for i, (_, s) in enumerate(sites.iterrows()):
        ax = flat_axes[i]
        sid = s["site_id"]
        d = agro[sid]
        ax.axhspan(s["lit_dry_min"], s["lit_dry_max"], xmin=0.0, xmax=0.44, color=C_YELLOW, alpha=0.28, label="Published dry field range")
        ax.axhspan(s["lit_monsoon_min"], s["lit_monsoon_max"], xmin=0.50, xmax=0.84, color=C_GREEN, alpha=0.24, label="Published monsoon range")
        ax.fill_between(m_x, d["monthly_p10"], d["monthly_p90"], color=C_CYAN, alpha=0.35, label="BD-SM 10th–90th percentile")
        ax.plot(m_x, d["monthly_median"], "o-", color=C_BLUE, lw=2.0, ms=4.8, label="BD-SM monthly median", zorder=4)

        status_col = C_GREEN if (d["dry_consistent"] and d["monsoon_consistent"]) else C_RED
        status_txt = "Dry: OK | Mon: OK" if (d["dry_consistent"] and d["monsoon_consistent"]) else "Dry: Low | Mon: OK"
        ax.text(
            0.50, 0.05, status_txt, transform=ax.transAxes, ha="center", va="bottom",
            fontsize=8.2, fontweight="bold", color=status_col,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=status_col, lw=0.7, alpha=0.92),
        )
        ax.set_xticks([1, 4, 7, 10])
        ax.set_xticklabels(["Jan", "Apr", "Jul", "Oct"])
        ax.set_xlim(0.7, 12.3)
        ax.set_ylim(0.08, 0.65)
        if i in (0, 3):
            ax.set_ylabel(r"Surface SM ($\mathrm{m^3\,m^{-3}}$)")
        else:
            ax.set_yticklabels([])
        despine(ax)
        panel_tag(ax, letters[i], pretty_names[sid])

    # 6th slot: crisp legend + consistency summary box!
    ax_leg = flat_axes[5]
    ax_leg.axis("off")
    handles, labels = flat_axes[0].get_legend_handles_labels()
    ax_leg.legend(handles, labels, loc="upper center", frameon=True, facecolor="#F7F8FA",
                  edgecolor="#CCCCCC", fontsize=9.2, bbox_to_anchor=(0.5, 0.92))
    ax_leg.text(
        0.5, 0.24,
        "2016–2025 Agronomic Summary\n"
        "• 3×3 km median around 5 stations\n"
        "• Monsoon peaks: 5 / 5 consistent\n"
        "• Dry troughs: 4 / 5 consistent\n"
        "• Bimodal Boro + Aman cycle resolved",
        transform=ax_leg.transAxes, ha="center", va="center", fontsize=8.8, color=C_DARK,
        linespacing=1.45,
        bbox=dict(boxstyle="round,pad=0.45", fc="white", ec=C_BLUE, lw=1.0),
    )

    save_fig(fig, "Fig10_Agronomic_Station_Validation")


# ---------------------------------------------------------------------------
# FIG S1: Satellite Audit & SAR Physics — 2x2 Portrait Grid
# ---------------------------------------------------------------------------
def build_figs1_satellite_audit_and_sar() -> None:
    print("[FigS1] Building 2x2 Satellite Audit & SAR Physics Supplementary figure...")
    p0 = json.loads((INTERIM_DIR / "phase0_audit_summary.json").read_text(encoding="utf-8"))
    p1 = json.loads((INTERIM_DIR / "phase1_2023_diagnostics.json").read_text(encoding="utf-8"))
    s1_df = pd.read_csv(INTERIM_DIR / "phase0_s1_revisit_counts.csv")

    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.8), constrained_layout=True)

    # Panel a: MODIS cloud blackout vs SMAP
    ax0 = axes[0, 0]
    cats = ["MODIS LST\nvalid", "SMAP\nrecommended", "SMAP any\nvalid"]
    feb_v = [p0["seasonal_qc_2023"]["dry_feb_2023"]["mod11a1_mean_daily_valid_pct"],
             p0["seasonal_qc_2023"]["dry_feb_2023"]["smap_recommended_area_pct"],
             p0["seasonal_qc_2023"]["dry_feb_2023"]["smap_any_valid_area_pct"]]
    aug_v = [p0["seasonal_qc_2023"]["monsoon_aug_2023"]["mod11a1_mean_daily_valid_pct"],
             p0["seasonal_qc_2023"]["monsoon_aug_2023"]["smap_recommended_area_pct"],
             p0["seasonal_qc_2023"]["monsoon_aug_2023"]["smap_any_valid_area_pct"]]
    x = np.arange(3)
    b_f = ax0.bar(x - 0.18, feb_v, width=0.34, color=C_YELLOW, edgecolor=C_DARK, lw=0.6, label="Feb 2023 (dry)", zorder=3)
    b_a = ax0.bar(x + 0.18, aug_v, width=0.34, color=C_BLUE, edgecolor=C_DARK, lw=0.6, label="Aug 2023 (monsoon)", zorder=3)
    for b, v in zip(b_f, feb_v):
        ax0.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", fontsize=8.3, color=C_DARK)
    for b, v in zip(b_a, aug_v):
        ax0.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", fontsize=8.3, color=C_DARK)
    ax0.set_xticks(x)
    ax0.set_xticklabels(cats)
    ax0.set_ylim(0, 114)
    ax0.set_ylabel("Valid Bangladesh area (%)")
    ax0.legend(frameon=False, loc="upper left")
    despine(ax0)
    panel_tag(ax0, "a", "Optical cloud blackout vs. SMAP")

    # Panel b: Empirical S1 archive
    ax1 = axes[0, 1]
    s1_sub = s1_df[s1_df["year"] <= 2025]
    yrs = s1_sub["year"].to_numpy()
    ax1.bar(yrs, s1_sub["desc"], color=C_BLUE, edgecolor=C_DARK, lw=0.45, label="Descending (~06:00 LT)", zorder=3)
    ax1.bar(yrs, s1_sub["asc"], bottom=s1_sub["desc"], color=C_CYAN, edgecolor=C_DARK, lw=0.45, label="Ascending (~18:00 LT)", zorder=3)
    ax1.plot(yrs, s1_sub["s1b"], "o-", color=C_RED, lw=1.9, ms=5.0, label="Sentinel-1B (sparse)", zorder=4)
    ax1.set_xticks(yrs[::2])
    ax1.set_xlabel("Year")
    ax1.set_ylabel("Sentinel-1 IW scenes")
    ax1.legend(frameon=False, loc="upper left")
    despine(ax1)
    panel_tag(ax1, "b", "Sentinel-1 archive (2015–2025)")

    # Panel c: Single-pol backscatter inversion
    ax2 = axes[1, 0]
    cal = p1["calibration_2018_2022"]
    pols = ["VH only", "VV only", "Dual-pol\n(VV − 0.45·VH)"]
    rvals = [cal["temporal_r_vh_vs_smap_all"], cal["temporal_r_vv_vs_smap_all"], cal["temporal_r_dualpol_x_vs_smap_all"]]
    pcols = [C_RED, C_PURPLE, C_GREEN]
    ax2.axhline(0, color=C_DARK, lw=0.9, zorder=2)
    b_p = ax2.bar(np.arange(3), rvals, color=pcols, width=0.52, edgecolor=C_DARK, lw=0.6, zorder=3)
    for b, v in zip(b_p, rvals):
        ax2.text(b.get_x() + b.get_width() / 2, v + (0.016 if v >= 0 else -0.042), f"{v:+.3f}",
                 ha="center", fontsize=8.8, fontweight="bold", color=C_DARK)
    ax2.set_xticks(np.arange(3))
    ax2.set_xticklabels(pols)
    ax2.set_ylim(-0.45, 0.18)
    ax2.set_ylabel("Temporal $r$ with SMAP (2018–22)")
    despine(ax2)
    panel_tag(ax2, "c", "Rice-delta backscatter inversion")

    # Panel d: Regional Open-Water & Double-Bounce Masking
    ax3 = axes[1, 1]
    regs = ["Bangladesh_All", "Sylhet_Haor", "Jamuna_Floodplain", "Khulna_Coast"]
    rlbls = ["National", "Sylhet\nHaor", "Jamuna\nPlain", "Khulna\nCoast"]
    d_feb = p1["seasonal_2023_diagnostics"]["feb"]
    d_aug = p1["seasonal_2023_diagnostics"]["aug"]
    x4 = np.arange(4)
    ax3.bar(x4 - 0.18, [d_feb[r]["open_water_pct"] for r in regs], width=0.34, color=C_CYAN, edgecolor=C_DARK, lw=0.5, label="Feb open water", zorder=3)
    ax3.bar(x4 - 0.18, [d_feb[r]["paddy_double_bounce_pct"] for r in regs],
            bottom=[d_feb[r]["open_water_pct"] for r in regs], width=0.34, color=C_YELLOW, edgecolor=C_DARK, lw=0.5, label="Feb paddy DB", zorder=3)
    ax3.bar(x4 + 0.18, [d_aug[r]["open_water_pct"] for r in regs], width=0.34, color=C_BLUE, edgecolor=C_DARK, lw=0.5, label="Aug open water", zorder=3)
    ax3.bar(x4 + 0.18, [d_aug[r]["paddy_double_bounce_pct"] for r in regs],
            bottom=[d_aug[r]["open_water_pct"] for r in regs], width=0.34, color=C_RED, edgecolor=C_DARK, lw=0.5, label="Aug paddy DB", zorder=3)
    ax3.set_xticks(x4)
    ax3.set_xticklabels(rlbls)
    ax3.set_ylabel("Masked land area (%)")
    ax3.legend(frameon=False, loc="upper right", fontsize=8.2)
    despine(ax3)
    panel_tag(ax3, "d", "Open-water & paddy masking")

    save_fig(fig, "FigS1_Satellite_Audit_and_SAR_Physics")


# ---------------------------------------------------------------------------
# FIG S2: Buffered LLTO CV & Feature Importance — 2-Row Portrait Layout
# ---------------------------------------------------------------------------
def build_figs2_llto_cv_and_importance() -> None:
    print("[FigS2] Building 2-row 40-km Buffered LLTO CV & Feature Importance figure...")
    cv = json.loads((INTERIM_DIR / "phase2_llto_cv_results.json").read_text(encoding="utf-8"))
    lm = cv["llto_models"]

    fig = plt.figure(figsize=(10.4, 7.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0])

    # Panel a: Top-left — 40 km Buffered LLTO CV
    ax0 = fig.add_subplot(gs[0, 0])
    m_keys = ["DOY_Climatology", "RF_AllWeather_WithCal", "RF_With_MODIS_LST", "Ridge_AllWeather", "RF_With_CHIRPS", "RF_AllWeather_NoCal", "HistGBT_AllWeather"]
    m_lbls = ["DOY Clim.", "RF + Cal.", "RF + LST", "Ridge", "RF + CHIRPS", "Naive RF", "HistGBT"]
    m_cols = [C_GREY, C_GREEN, C_PURPLE, C_CYAN, C_BLUE, C_YELLOW, C_RED]
    ub_v = [lm[k]["raw_all"]["ubrmse"] for k in m_keys]
    r_v = [lm[k]["raw_all"]["r"] for k in m_keys]
    y = np.arange(len(m_keys))
    bars = ax0.barh(y, ub_v, color=m_cols, height=0.62, edgecolor=C_DARK, lw=0.55, zorder=3)
    for b, u, r in zip(bars, ub_v, r_v):
        ax0.text(u + 0.0018, b.get_y() + b.get_height() / 2, f"{u:.4f} (r={r:.2f})",
                 va="center", ha="left", fontsize=8.2, color=C_DARK)
    ax0.set_yticks(y)
    ax0.set_yticklabels(m_lbls)
    ax0.invert_yaxis()
    ax0.set_xlim(0, 0.155)
    ax0.set_xlabel(r"40 km buffered LLTO ubRMSE ($\mathrm{m^3\,m^{-3}}$)")
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)
    ax0.grid(axis="x", color="#E2E5E9", lw=0.6, ls="--", zorder=0)
    panel_tag(ax0, "a", "Buffered LLTO CV (absolute SM)")

    # Panel b: Top-right — Clear vs Cloudy LST ablation
    ax1 = fig.add_subplot(gs[0, 1])
    ab_keys = ["DOY_Climatology", "RF_AllWeather_WithCal", "RF_With_MODIS_LST", "RF_AllWeather_NoCal"]
    ab_lbls = ["DOY\nClim.", "RF +\nCal.", "RF +\nMODIS LST", "Naive\nRF"]
    clr_u = [lm[k]["clear_sky_lst_ge40"]["ubrmse"] for k in ab_keys]
    cld_u = [lm[k]["cloudy_lst_lt25"]["ubrmse"] for k in ab_keys]
    x = np.arange(4)
    ax1.bar(x - 0.18, clr_u, width=0.34, color=C_YELLOW, edgecolor=C_DARK, lw=0.6, label="Clear sky (LST ≥ 40%)", zorder=3)
    ax1.bar(x + 0.18, cld_u, width=0.34, color=C_BLUE, edgecolor=C_DARK, lw=0.6, label="Cloudy (LST < 25%)", zorder=3)
    ax1.set_xticks(x)
    ax1.set_xticklabels(ab_lbls)
    ax1.set_ylim(0.06, 0.118)
    ax1.set_ylabel(r"ubRMSE ($\mathrm{m^3\,m^{-3}}$)")
    ax1.legend(frameon=False, loc="upper left")
    despine(ax1)
    panel_tag(ax1, "b", "Clear- vs. cloudy-sky LST ablation")

    # Panel c: Full-width bottom — Clustered permutation importance
    ax2 = fig.add_subplot(gs[1, :])
    gi = cv["grouped_importance"]
    items = sorted(gi.items(), key=lambda kv: kv[1], reverse=True)
    clean_names = {
        "Topography (Elev, Slope)": "Topography (Elevation, Slope)",
        "Soil_Texture_SOC (Sand,Clay,SOC)": "Soil texture & SOC (Sand, Clay, SOC)",
        "SAR_Backscatter (VV,VH,VH-VV)": "SAR backscatter (VV, VH, VH−VV)",
        "Vegetation (NDVI, SMAP_VWC)": "Vegetation (MODIS NDVI, SMAP VWC)",
        "Dynamic_Water_Frac": "Dynamic surface water fraction",
        "DynamicWorld_LandCover": "Dynamic World annual land cover",
    }
    g_lbls = [clean_names.get(k, k) for k, _ in items]
    g_vals = [v for _, v in items]
    g_cols = [C_RED if ("Topo" in k or "Soil" in k) else C_BLUE for k, _ in items]
    y3 = np.arange(len(items))
    b3 = ax2.barh(y3, g_vals, color=g_cols, height=0.58, edgecolor=C_DARK, lw=0.55, zorder=3)
    for b, v in zip(b3, g_vals):
        ax2.text(v + 0.0004, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", fontsize=8.6, color=C_DARK)
    ax2.set_yticks(y3)
    ax2.set_yticklabels(g_lbls)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 0.023)
    ax2.set_xlabel(r"Clustered permutation $\Delta$RMSE ($\mathrm{m^3\,m^{-3}}$)")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="x", color="#E2E5E9", lw=0.6, ls="--", zorder=0)
    h_stat = mpatches.Patch(facecolor=C_RED, edgecolor=C_DARK, lw=0.55, label="Static terrain/soil (drives spatial memorization)")
    h_dyn = mpatches.Patch(facecolor=C_BLUE, edgecolor=C_DARK, lw=0.55, label="Dynamic Earth observations")
    ax2.legend(handles=[h_stat, h_dyn], frameon=False, loc="lower right")
    panel_tag(ax2, "c", "Clustered permutation feature importance in naive absolute-moisture RF")

    save_fig(fig, "FigS2_Buffered_LLTO_CV_and_Feature_Importance")


# ---------------------------------------------------------------------------
# FIG S3: 11-Year National Daily & Anomaly Timeline — Tighter high-legibility canvas
# ---------------------------------------------------------------------------
def build_figs3_national_timeline() -> None:
    print("[FigS3] Building 11-Year National Daily & Anomaly Timeline figure...")
    epoch = dt.date(2015, 1, 1)
    dates_all, sm_all, unc_all, anom_all = [], [], [], []
    for yr in range(2015, 2026):
        with nc.Dataset(PROC_DIR / f"BD_SoilMoisture_1km_{yr}.nc", "r") as ds:
            tv = ds.variables["time"][:]
            sm = np.ma.filled(ds.variables["sm_rf"][:], np.nan).astype(np.float32)
            un = np.ma.filled(ds.variables["sm_unc"][:], np.nan).astype(np.float32)
            an = np.ma.filled(ds.variables["sm_anom"][:], np.nan).astype(np.float32)
            with np.errstate(all="ignore"):
                sm_m = np.nanmean(sm, axis=(1, 2))
                un_m = np.nanmean(un, axis=(1, 2))
                an_m = np.nanmean(an, axis=(1, 2))
            for k, t_v in enumerate(tv):
                dates_all.append(epoch + dt.timedelta(days=int(t_v)))
                sm_all.append(float(sm_m[k]))
                unc_all.append(float(un_m[k]))
                anom_all.append(float(an_m[k]))

    d_idx = pd.to_datetime(dates_all)
    sm_s = np.asarray(sm_all)
    un_s = np.asarray(unc_all)
    an_s = pd.Series(anom_all, index=d_idx).rolling("30D", center=True).mean()

    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(11.0, 6.2), sharex=True, constrained_layout=True)

    for yr in range(2015, 2026):
        ax0.axvspan(pd.Timestamp(f"{yr}-06-01"), pd.Timestamp(f"{yr}-09-30"), color=C_CYAN, alpha=0.10, zorder=0)
        ax1.axvspan(pd.Timestamp(f"{yr}-06-01"), pd.Timestamp(f"{yr}-09-30"), color=C_CYAN, alpha=0.10, zorder=0)

    ax0.fill_between(d_idx, sm_s - un_s, sm_s + un_s, color=C_CYAN, alpha=0.32, label=r"$\pm 1\sigma$ calibrated uncertainty", zorder=2)
    ax0.plot(d_idx, sm_s, color=C_BLUE, lw=1.2, label="National daily mean (Route B-Δ RF)", zorder=3)
    ax0.set_ylim(0.20, 0.62)
    ax0.set_ylabel(r"Surface SM ($\mathrm{m^3\,m^{-3}}$)")
    ax0.legend(frameon=False, loc="upper right", ncol=2)
    despine(ax0)
    panel_tag(ax0, "a", "National daily surface soil moisture (2015–2025; shaded = Jun–Sep monsoon)")

    ax1.fill_between(an_s.index, 0, an_s.values, where=(an_s.values >= 0), color=C_BLUE, alpha=0.72, label="Wet anomaly", zorder=3)
    ax1.fill_between(an_s.index, 0, an_s.values, where=(an_s.values < 0), color=C_RED, alpha=0.75, label="Dry anomaly", zorder=3)
    ax1.axhline(0, color=C_DARK, lw=0.85, zorder=4)
    annots = [
        ("2017-08-18", 0.043, "2017\nflood", C_BLUE, 0.028),
        ("2020-07-20", 0.043, "2020\nflood", C_BLUE, 0.025),
        ("2022-06-22", 0.045, "2022\nSylhet", C_BLUE, 0.028),
        ("2023-04-20", -0.044, "2023\ndrought", C_RED, -0.026),
    ]
    for dt_s, yv, txt, col, ytip in annots:
        ax1.annotate(
            txt, xy=(pd.Timestamp(dt_s), ytip), xytext=(pd.Timestamp(dt_s), yv),
            ha="center", va="center", fontsize=8.0, fontweight="bold", color=col,
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=col, lw=0.55, alpha=0.90),
            arrowprops=dict(arrowstyle="-", color=col, lw=0.85), zorder=6
        )
    ax1.set_ylim(-0.056, 0.056)
    ax1.set_ylabel(r"30-day anomaly ($\mathrm{m^3\,m^{-3}}$)")
    ax1.set_xlabel("Year")
    ax1.legend(frameon=False, loc="lower left", ncol=2)
    despine(ax1)
    panel_tag(ax1, "b", "National 30-day smoothed anomalies relative to 2016–2025 climatology")

    save_fig(fig, "FigS3_National_11Yr_Daily_and_Anomaly_Timeline")


# ---------------------------------------------------------------------------
# FIG S4: Spatial Uncertainty & Mask Frequency — Compact 1x3 Portrait Width
# ---------------------------------------------------------------------------
def build_figs4_uncertainty_and_mask_maps(extent: list[float]) -> None:
    print("[FigS4] Building Spatial Uncertainty & Monsoon Mask Frequency figure...")
    unc_dry_l, unc_mon_l, wf_mon_l = [], [], []
    for yr in [2018, 2020, 2022, 2023, 2024]:
        with nc.Dataset(PROC_DIR / f"BD_SoilMoisture_1km_{yr}.nc", "r") as ds:
            ud = np.ma.filled(ds.variables["sm_unc"][90:151:3, :, :], np.nan).astype(np.float32)
            um = np.ma.filled(ds.variables["sm_unc"][181:273:3, :, :], np.nan).astype(np.float32)
            qm = ds.variables["qc_flag"][181:273:3, :, :]
            with np.errstate(all="ignore"):
                unc_dry_l.append(np.nanmean(ud, axis=0))
                unc_mon_l.append(np.nanmean(um, axis=0))
                in_bd = qm != 255
                dyn_m = ((qm & 4) > 0).astype(np.float32)
                wf_mon_l.append(np.where(np.any(in_bd, axis=0), 100.0 * np.mean(dyn_m, axis=0), np.nan))

    with np.errstate(all="ignore"):
        unc_dry = np.nanmean(np.stack(unc_dry_l, axis=0), axis=0)
        unc_mon = np.nanmean(np.stack(unc_mon_l, axis=0), axis=0)
        mask_freq = np.nanmean(np.stack(wf_mon_l, axis=0), axis=0)

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 4.9), constrained_layout=True)

    im0 = axes[0].imshow(unc_dry, cmap=CMAP_ERR, vmin=0.045, vmax=0.075, extent=extent)
    style_map_ax(axes[0], "a", "Dry uncertainty (Apr–May)", extent, show_y=True)
    im1 = axes[1].imshow(unc_mon, cmap=CMAP_ERR, vmin=0.045, vmax=0.075, extent=extent)
    style_map_ax(axes[1], "b", "Monsoon uncert. (Jul–Sep)", extent, show_y=False)
    cb_u = fig.colorbar(im1, ax=axes[:2], orientation="horizontal", fraction=0.055, pad=0.08, aspect=30)
    cb_u.set_label(r"Calibrated uncertainty $\sigma$ ($\mathrm{m^3\,m^{-3}}$)", fontsize=9.0)

    im2 = axes[2].imshow(mask_freq, cmap=CMAP_WATER, vmin=0, vmax=80, extent=extent)
    style_map_ax(axes[2], "c", "Monsoon mask freq.", extent, show_y=False)
    cb_m = fig.colorbar(im2, ax=axes[2], orientation="horizontal", fraction=0.055, pad=0.08, aspect=16)
    cb_m.set_label("Days masked (%)", fontsize=9.0)

    save_fig(fig, "FigS4_Spatial_Uncertainty_and_WaterMask_Maps")


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------
def main() -> None:
    lats, lons, extent, _ = load_grid_meta()
    build_fig02_study_area(extent)
    build_fig03_benchmarks_and_aoa(extent)
    build_fig04_zoom_comparison(lats, lons)
    build_fig05_gapfill_and_uq()
    build_fig06_climatology_and_boro_dome(lats, lons, extent)
    build_fig07_multiproduct_comparison(lats, lons, extent)
    build_fig08_hydrological_extremes(extent)
    build_fig09_quadruple_collocation_and_1km(extent)
    build_fig10_agronomic_validation()
    build_figs1_satellite_audit_and_sar()
    build_figs2_llto_cv_and_importance()
    build_figs3_national_timeline()
    build_figs4_uncertainty_and_mask_maps(extent)
    print(f"\n[ALL DONE] Re-rendered 13 portrait-optimized figures (PNG 300 DPI + PDF) in {OUT_DIR}")


if __name__ == "__main__":
    main()
