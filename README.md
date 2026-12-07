# BD-SoilMoisture

**Daily 1-km volumetric surface soil moisture (0–5 cm, m³/m³) for Bangladesh (2015–present)**

- **Author:** Md. Minaruzzaman Shovon, Department of Water Resources Engineering, Chittagong University of Engineering and Technology (CUET)
- **Processing:** Google Earth Engine (zero raw satellite downloads) + PC (`scikit-learn` Random Forest evaluation & CF-1.8 NetCDF packaging)
- **Methods:** Head-to-head comparison of **Route A (Physics: Das et al. 2019 active–passive)** and **Route B (Machine Learning: Random Forest)** on an identical 1-km national grid.
- **Full Step-by-Step Plan:** See [`PLAN.md`](PLAN.md).

## Folder Structure

```text
BD-SoilMoisture/
├── PLAN.md                 # Full step-by-step GEE & PC execution plan (Phases 0–5)
├── README.md               # Project overview
├── requirements.txt        # Python dependencies
├── config/
│   └── config.yaml         # Master 1-km grid, GEE collection IDs, thresholds & paths
├── gee/                    # Google Earth Engine Python scripts (00–11)
│   └── js_viewer/          # GEE Code Editor JS scripts for visual QC (2023 prototype)
├── src/                    # PC scripts (RF training, spatial CV, TC validation, NetCDF)
├── data/
│   ├── raw/                # Boundaries & published Bangladeshi field-study benchmark CSV
│   ├── interim/            # Exported GEE training CSVs & yearly GeoTIFFs
│   └── processed/          # Final CF-1.8 NetCDF-4 archive (BD_SoilMoisture_1km_YYYY.nc)
├── figures/                # QA & manuscript figures
└── manuscript/             # Data descriptor manuscript
```

## Quick Start (Phase 0)

```powershell
cd D:\Paper\BD-SoilMoisture
pip install -r requirements.txt
python -c "import ee; ee.Initialize(project='gen-lang-client-0155629973'); print('GEE Ready!')"
```
