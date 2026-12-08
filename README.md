# Pakistan Air Quality Monitoring and Prediction

Starter structure for analyzing air-quality measurements across cities in
Pakistan. The processed CSV currently contains only its column headers; replace
it with the project dataset before running the analysis.

## Setup

```bash
python -m pip install -r requirements.txt
streamlit run dashboard/app.py
```

To download a CSV from a data endpoint:

```bash
python scripts/dataset_api.py "https://example.com/air-quality.csv"
```

The downloaded file defaults to
`data/processed/pakistan_10cities_engineered.csv`. The API script does not
transform or engineer downloaded data.

## Project layout

- `data/processed/`: processed dataset (CSV columns: `date`, `city`, and
  pollutant measurements)
- `scripts/dataset_api.py`: CSV download utility
- `notebooks/`: analysis notebook
- `src/aq_core.py`: shared dataset loading and validation
- `dashboard/`: Streamlit dashboard and Windows launcher
- `reports/`: project documentation template

The report file is a template because no project-specific report content or
dataset was included in the repository.