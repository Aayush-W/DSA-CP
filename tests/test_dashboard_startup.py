import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


class DashboardStartupTests(unittest.TestCase):
    def test_missing_pipeline_outputs_show_an_actionable_message(self):
        dashboard = Path(__file__).resolve().parents[1] / "dashboard.py"
        with TemporaryDirectory() as output_dir:
            with patch.dict(
                os.environ,
                {
                    "MORTGAGE_DASHBOARD_DIR": output_dir,
                    "MORTGAGE_AUTO_RUN_PIPELINE": "0",
                },
            ):
                app = AppTest.from_file(str(dashboard)).run(timeout=60)

        self.assertEqual(len(app.exception), 0)
        self.assertTrue(
            any("Dashboard data is missing" in message.value for message in app.error)
        )


if __name__ == "__main__":
    unittest.main()
