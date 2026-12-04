import os
import pickle
import unittest
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest


class PipelineOutputTests(unittest.TestCase):
    def test_dashboard_outputs_include_random_forest_as_final_model(self):
        output_dir = Path(
            os.environ.get("MORTGAGE_DASHBOARD_DIR", str(Path.home() / "VA_Dashboard"))
        )
        winners = pd.read_csv(output_dir / "va_winners.csv")
        final_model = winners.loc[winners["Step"] == "Final model (A)", "Winner"]

        self.assertEqual(final_model.tolist(), ["Random Forest"])
        self.assertTrue((output_dir / "va_test_final.csv").is_file())
        self.assertTrue((output_dir / "va_loans.csv").is_file())

    def test_final_model_comparisons_are_saved_as_pickles(self):
        output_dir = Path(
            os.environ.get("MORTGAGE_DASHBOARD_DIR", str(Path.home() / "VA_Dashboard"))
        )
        model_dir = output_dir / "classifier_models"
        model_files = sorted(model_dir.glob("pipeline_*.pkl"))
        expected_final_models = {
            "pipeline_m2_model__logistic.pkl",
            "pipeline_m2_model__tree.pkl",
            "pipeline_m2_model__forest.pkl",
        }
        self.assertEqual({path.name for path in model_files}, expected_final_models)

        for model_path in model_files:
            with model_path.open("rb") as model_file:
                artifact = pickle.load(model_file)
            self.assertIn("feature_columns", artifact)
            self.assertTrue(callable(artifact["model"].predict_proba))

    def test_dashboard_loads_generated_pipeline_outputs(self):
        dashboard = Path(__file__).resolve().parents[1] / "dashboard.py"
        app = AppTest.from_file(str(dashboard)).run(timeout=60)

        self.assertEqual(len(app.exception), 0)
        self.assertIn("Mortgage Default Analytics Dashboard", [item.value for item in app.title])


if __name__ == "__main__":
    unittest.main()
