import unittest
from pathlib import Path

from vsm_sim.api import (
    ParameterError,
    SCR_MAPPING_ASSUMPTION,
    SimulinkAPI,
    compute_xg_from_scr,
    validate_grid_strength_params,
)
from vsm_sim.schema import (
    CANONICAL_SIGNAL_KEYS,
    OutputValidationError,
    load_result_json,
    make_case_filename,
    save_result_json,
    validate_result_schema,
)


def make_valid_result():
    return {
        "meta": {
            "J": 0.1,
            "D": 2.0,
            "SCR": None,
            "Xg": 0.15,
            "grid_strength_source": "Xg",
            "scr_mapping_assumption": None,
            "Xf": 0.15,
            "P_ref": 0.2,
            "E0": 1.0,
            "Vg": 1.0,
            "disturbance_mag": 0.05,
            "disturbance_time": 1.0,
            "sim_time": 5.0,
            "delta0": 0.06003605844527842,
            "model": "phase2_min_vsm",
        },
        "t": [0.0, 1.0, 2.0],
        "signals": {
            "freq": [50.0, 49.98, 50.0],
            "voltage": [1.0, 0.99, 1.0],
            "P": [0.2, 0.25, 0.2],
            "Q": [0.0, 0.0, 0.0],
        },
    }


class SchemaTests(unittest.TestCase):
    def test_canonical_signal_keys_are_fixed(self) -> None:
        self.assertEqual(CANONICAL_SIGNAL_KEYS, ("freq", "voltage", "P", "Q"))

    def test_valid_result_schema_passes(self) -> None:
        validate_result_schema(make_valid_result())

    def test_valid_result_schema_accepts_scr_metadata(self) -> None:
        result = make_valid_result()
        result["meta"]["SCR"] = 5.0
        result["meta"]["Xg"] = 0.2
        result["meta"]["grid_strength_source"] = "SCR"
        result["meta"]["scr_mapping_assumption"] = SCR_MAPPING_ASSUMPTION

        validate_result_schema(result)

    def test_make_case_filename_includes_scr_when_present(self) -> None:
        result = make_valid_result()
        result["meta"]["SCR"] = 5.0
        result["meta"]["Xg"] = 0.2

        self.assertEqual(
            make_case_filename(result),
            "J_0p1000__D_2p0000__SCR_5p0000__Xg_0p2000__dmag_0p0500__dt_1p0000.json",
        )

    def test_make_case_filename_xg_only_is_unchanged(self) -> None:
        self.assertEqual(
            make_case_filename(make_valid_result()),
            "J_0p1000__D_2p0000__Xg_0p1500__dmag_0p0500__dt_1p0000.json",
        )

    def test_grid_strength_validation_rejects_nonpositive_scr(self) -> None:
        with self.assertRaisesRegex(ParameterError, "SCR must be > 0"):
            validate_grid_strength_params(SCR=0.0)

        project_dir = Path(__file__).resolve().parents[1]
        api = SimulinkAPI(
            project_dir=str(project_dir),
            model="phase2_min_vsm",
            start_matlab=False,
        )
        with self.assertRaisesRegex(ParameterError, "SCR must be > 0"):
            api.run(J=0.1, D=2.0, SCR=-1.0)
        self.assertIsNone(api.eng)

    def test_grid_strength_validation_rejects_explicit_scr_and_xg(self) -> None:
        with self.assertRaisesRegex(ParameterError, "SCR and Xg"):
            validate_grid_strength_params(SCR=5.0, Xg=0.2)

        project_dir = Path(__file__).resolve().parents[1]
        api = SimulinkAPI(
            project_dir=str(project_dir),
            model="phase2_min_vsm",
            start_matlab=False,
        )
        with self.assertRaisesRegex(ParameterError, "SCR and Xg"):
            api.run(J=0.1, D=2.0, SCR=5.0, Xg=0.2)
        self.assertIsNone(api.eng)

    def test_scr_to_xg_mapping_default_vg(self) -> None:
        self.assertAlmostEqual(compute_xg_from_scr(SCR=5.0, Vg=1.0), 0.2)

    def test_scr_to_xg_mapping_uses_vg(self) -> None:
        self.assertAlmostEqual(compute_xg_from_scr(SCR=5.0, Vg=0.95), 0.95**2 / 5.0)

    def test_missing_canonical_signal_fails(self) -> None:
        result = make_valid_result()
        del result["signals"]["Q"]

        with self.assertRaisesRegex(OutputValidationError, "Q"):
            validate_result_schema(result)

    def test_signal_length_mismatch_fails(self) -> None:
        result = make_valid_result()
        result["signals"]["freq"] = [50.0, 49.98]

        with self.assertRaisesRegex(OutputValidationError, "length"):
            validate_result_schema(result)

    def test_result_json_round_trip(self) -> None:
        import tempfile
        from pathlib import Path

        result = make_valid_result()
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / make_case_filename(result)
            save_result_json(result, str(output_path))
            loaded = load_result_json(str(output_path))

        self.assertEqual(loaded, result)


if __name__ == "__main__":
    unittest.main()
