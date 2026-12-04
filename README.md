# Mortgage Default Analytics

The project runs a mortgage-default analytics pipeline and displays its results in a Streamlit dashboard. Random Forest is the final model; Logistic Regression and Decision Tree are retained for comparison.

## Run locally

```powershell
python -m pip install -r requirements.txt
python .\start.py
python -m streamlit run .\dashboard.py
```

The pipeline writes dashboard CSV and Parquet outputs to `~/VA_Dashboard`. If the dashboard starts without those outputs, it runs `start.py` and shows its progress and recent log lines.

The three final model-comparison estimators are saved as pickle bundles in `~/VA_Dashboard/classifier_models`: Logistic Regression, Decision Tree, and Random Forest. Earlier preprocessing and class-balancing candidate fits are not saved. Each bundle contains the fitted estimator, pipeline stage and variant, and feature-column metadata. The estimator expects the corresponding transformed feature columns, so the pickle alone is not a raw-data scoring pipeline. Only load pickle files created by a trusted run of this project.

## CI/CD demonstration

### Continuous integration

The GitHub Actions workflow at `.github/workflows/ci.yml` runs for pushes, pull requests, or manually from the Actions tab. It:

1. Installs the dependencies and checks Python syntax/imports.
2. Tests the dashboard's missing-output behavior.
3. Runs the full analytics pipeline using `md_prepared_full.csv`.
4. Verifies that Random Forest is the final model, checks the three final-model pickle artifacts, and saves generated reports and models as a seven-day Actions artifact.

Open the repository's **Actions** tab to show the run, its step-by-step logs, and the downloadable report artifact.

### Continuous deployment

Streamlit Community Cloud deploys the app from the connected GitHub branch:

1. Sign in to Streamlit Community Cloud with GitHub and create an app.
2. Select this repository, the `main` branch, and `dashboard.py`.
3. After the first deployment, each pushed commit triggers a Streamlit Cloud update. The app generates its reports from the repository dataset when needed.

The first hosted launch can take longer because it runs the full model pipeline. The dashboard displays progress while it runs. GitHub Actions CI and Streamlit Cloud deployment are separate: Actions validates each commit, while Streamlit Cloud builds and hosts the app.

## Data note

The CI job and hosted dashboard use `md_prepared_full.csv`. Keep only approved synthetic or public, de-identified sample data in the repository. Never commit login credentials, tokens, or private borrower data.
