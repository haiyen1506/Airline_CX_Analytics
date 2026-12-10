# Airline CX Analytics - Run Report

## Project

- Project root: `Airline_CX_Analytics`
- Interpreter: `.venv/Scripts/python.exe`
- Python: 3.11.9
- Dependency source: `requirements.txt`
- Environment: local project virtual environment `.venv`
- Backup created before rerun: `outputs/backup_before_rerun/`

## Execution results

| Component | Result |
|---|---|
| `01_Data_Quality.ipynb` | PASS |
| `02_Descriptive_Analytics.ipynb` | PASS |
| `03_Diagnostic_Analytics.ipynb` | PASS |
| `04_Statistical_Analysis.ipynb` | PASS |
| `05_Machine_Learning.ipynb` | PASS |
| `06_SHAP_Explainability.ipynb` | PASS |
| `07_Decision_Support.ipynb` | PASS |
| `run_pipeline.py` | PASS |
| `build_deliverables.py` | PASS |
| `python -m pytest -q` | PASS: 1 test passed |
| Python compile/import checks | PASS |
| Streamlit health check | PASS: HTTP 200 |

## Notebook chart cells

Each analysis notebook now contains executable plotting code and writes its own result to `outputs/figures/`:

- `01_Data_Quality.ipynb`: missing-rate chart.
- `02_Descriptive_Analytics.ipynb`: satisfaction overview and service ranking.
- `03_Diagnostic_Analytics.ipynb`: travel type, delay group and service-gap charts.
- `04_Statistical_Analysis.ipynb`: Cramer's V chart.
- `05_Machine_Learning.ipynb`: cross-validation model comparison.
- `06_SHAP_Explainability.ipynb`: global SHAP importance and beeswarm display.
- `07_Decision_Support.ipynb`: Pareto contribution and service-priority matrix.

The final execution found no notebook cell errors, rendered image outputs instead of text-only `<Figure ...>` representations, and generated nine `notebook_*.png` files.

## Pipeline result

- Dataset used: `test.csv`, 25,976 passengers.
- Satisfaction rate: 43.8982%.
- Arrival delay over 15 minutes: 22.8749%.
- Best model: LightGBM.
- SHAP global importance and beeswarm outputs were generated.
- No infinite numeric values were found in generated CSV outputs.
- The only expected missing numeric values are `chi2` and `p_value` for service-level rows in `outputs/statistics/statistical_summary.csv`; those rows use the available Cramer's V calculation.

## Outputs checked

- Cleaned data in `data/processed/`.
- 13 figures in `outputs/figures/`.
- Official metrics in `outputs/metrics/official/`.
- SHAP outputs in `outputs/shap/`.
- Tables and statistical summaries in `outputs/tables/` and `outputs/statistics/`.
- Three official model files in `models/official/`.
- Four documentation files in `docs/`.
- Five deliverables in `deliverables/`.

## Fixes applied

1. Updated all seven notebooks to locate the project root from `config.py` and `src/`, so they work even when launched with `notebooks` as the working directory.
2. Added creation of the `docs/` directory before pipeline documentation is written.
3. Forced Matplotlib to use the non-GUI `Agg` backend for Windows/headless execution.
4. Replaced the Linux-only ReportLab font path with a cross-platform DejaVu Sans lookup.
5. Added `.jupyter_runtime/` and backup-output exclusions to `.gitignore`.

## Non-fatal warnings

- Jupyter may show Windows ZeroMQ event-loop warnings; notebook execution still completed successfully.
- SHAP may show a LightGBM output-format warning; SHAP files were generated successfully.
