import os
import tempfile
import unittest
from pathlib import Path

from vsm_sim.api import SimulinkAPI, make_case_filename, save_result_json


@unittest.skipUnless(
    os.environ.get("RUN_MATLAB_TESTS") == "1",
    "Set RUN_MATLAB_TESTS=1 to run MATLAB/Simulink integration tests.",
)
class RealAPITests(unittest.TestCase):
    def test_real_api_baseline_run(self) -> None:
        project_dir = Path(__file__).resolve().parents[1]

        api = SimulinkAPI(
            project_dir=str(project_dir),
            model="phase2_min_vsm",
            start_matlab=True,
        )

        try:
            result = api.run(
                J=0.10,
                D=2.0,
                Xg=0.15,
                disturbance_mag=0.05,
                disturbance_time=1.0,
                sim_time=5.0,
                keys=["freq", "voltage", "P", "Q"],
            )

            self.assertEqual(list(result["signals"].keys()), ["freq", "voltage", "P", "Q"])
            self.assertGreater(len(result["t"]), 0)

            with tempfile.TemporaryDirectory() as tmpdir:
                out_file = Path(tmpdir) / make_case_filename(result)
                save_result_json(result, str(out_file))

        finally:
            api.close()


if __name__ == "__main__":
    unittest.main()
