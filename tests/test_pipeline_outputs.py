import os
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

    def test_dashboard_loads_generated_pipeline_outputs(self):
        dashboard = Path(__file__).resolve().parents[1] / "dashboard.py"
        app = AppTest.from_file(str(dashboard)).run(timeout=60)

        self.assertEqual(len(app.exception), 0)
        self.assertIn("Mortgage Default Analytics Dashboard", [item.value for item in app.title])


if __name__ == "__main__":
    unittest.main()
