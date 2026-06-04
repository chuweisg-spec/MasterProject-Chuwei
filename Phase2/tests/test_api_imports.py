import unittest
from pathlib import Path

from vsm_sim.api import CANONICAL_SIGNAL_KEYS, SimulinkAPI


class APIImportTests(unittest.TestCase):
    def test_api_import_does_not_start_matlab(self) -> None:
        project_dir = Path(__file__).resolve().parents[1]
        api = SimulinkAPI(
            project_dir=str(project_dir),
            model="phase2_min_vsm",
            start_matlab=False,
        )

        self.assertIsNone(api.eng)
        self.assertEqual(CANONICAL_SIGNAL_KEYS, ("freq", "voltage", "P", "Q"))


if __name__ == "__main__":
    unittest.main()
