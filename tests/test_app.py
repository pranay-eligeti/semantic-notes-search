from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

try:
    from streamlit.testing.v1 import AppTest
except ImportError:  # pragma: no cover
    AppTest = None

APP = str(Path(__file__).resolve().parents[1] / "app.py")


@unittest.skipIf(AppTest is None, "streamlit is not installed")
class AppSmokeTests(unittest.TestCase):
    def test_hash_backend_indexes_samples_and_shows_results(self):
        with tempfile.TemporaryDirectory() as directory:
            env = {"NOTES_APP_BACKEND": "hash", "NOTES_APP_DB": str(Path(directory) / "app.db")}
            with patch.dict("os.environ", env):
                app = AppTest.from_file(APP, default_timeout=60).run()
                search_box = next(t for t in app.text_input if t.label == "Search")
                search_box.set_value("idempotency key repeated submission").run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertTrue(any("N03" in m.value for m in app.markdown))


if __name__ == "__main__":
    unittest.main()
