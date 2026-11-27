import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from features.rsa_features import acc_to_rsa, convert_frame, read_dssp_rsa, require_rsa


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class RSATests(unittest.TestCase):
    def test_residue_specific_denominator(self):
        self.assertEqual(acc_to_rsa(83.5, "CYS"), 0.5)
        self.assertEqual(acc_to_rsa(64.5, "A"), 0.5)
        self.assertEqual(acc_to_rsa(83.5, "b", dssp=True), 0.5)
        self.assertEqual(acc_to_rsa(999, "C"), 1.0)
        for value, residue in [(-1, "C"), (float("nan"), "C"), (1, "X")]:
            with self.assertRaises(ValueError):
                acc_to_rsa(value, residue)

    def test_conversion_is_not_renaming_or_double_normalization(self):
        frame = pd.DataFrame({"resname": ["ALA", "CYS"], "ACC": [64.5, 83.5]})
        result = convert_frame(frame)
        self.assertEqual(result.rsa.tolist(), [0.5, 0.5])
        self.assertNotIn("acc", result)
        pd.testing.assert_frame_equal(result, convert_frame(result))
        with self.assertRaises(ValueError):
            convert_frame(pd.DataFrame({"acc": [1]}))
        for frame in [pd.DataFrame({"acc": [1]}), pd.DataFrame({"rsa": [50]}), pd.DataFrame({"rsa": [float("nan")]})]:
            with self.assertRaises(ValueError):
                require_rsa(frame)

    def test_dssp_and_pu_use_same_rsa(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "p.dssp"
            raw = list(" " * 80)
            raw[5:10] = "    3"
            raw[11] = "A"
            raw[13] = "b"
            raw[34:38] = "  83"
            path.write_text("#  RESIDUE AA STRUCTURE\n" + "".join(raw) + "\n")
            frame = read_dssp_rsa(path)
            self.assertAlmostEqual(frame.rsa.iloc[0], 83 / 167)
            sys.path.insert(0, str(ROOT / "pu_bagging/conservative_selector"))
            prepare = load_file("rsa_pu_prepare", ROOT / "pu_bagging/conservative_selector/prepare.py")
            self.assertAlmostEqual(prepare._read_dssp(path)[("A", 3)][1], 83 / 167)
            self.assertIn("target_dssp_rsa", prepare.STRUCTURE_FEATURE_NAMES)
            features = Path(tmp) / "hbond_sidechain_P1_A_3.csv"
            pd.DataFrame({"resnum": [3], "density": [2], "acc": [83], "hbond_type": [0]}).to_csv(features,index=False)
            with self.assertRaisesRegex(ValueError, "Legacy ACC"):
                prepare._one_structure_feature(("P1", "A", 3), Path(tmp), {"P1": {("A", 3): ("-", 83 / 167)}})
            pd.DataFrame({"resnum": [3], "density": [2], "rsa": [0.5], "hbond_type": [0]}).to_csv(features,index=False)
            values, valid, _ = prepare._one_structure_feature(("P1", "A", 3), Path(tmp), {"P1": {("A", 3): ("-", 0.5)}})
            self.assertTrue(valid)
            self.assertEqual(values[prepare.STRUCTURE_FEATURE_NAMES.index("rsa_mean")], 0.5)
            self.assertEqual(values[prepare.STRUCTURE_FEATURE_NAMES.index("target_dssp_rsa")], 0.5)
            table = Path(tmp) / "table.csv"
            pd.DataFrame({"chain": ["A"], "resnum": [3], "aa": ["C"], "acc": [83]}).to_csv(table,index=False)
            self.assertAlmostEqual(read_dssp_rsa(table).rsa.iloc[0], 83 / 167)

    def test_generated_rsa_csv(self):
        features = load_file("rsa_feature_steps", ROOT / "pu_bagging/_vendor/positive_only_pipeline/feature_steps.py")
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "density").mkdir()
            (base / "dssp").mkdir()
            pd.DataFrame({"ID": ["P1"], "Chain": ["A"], "Site": [3]}).to_csv(base / "sites.csv",index=False)
            pd.DataFrame({"chain": ["A"], "resnum": [3], "resname": ["CYS"], "density": [2]}).to_csv(base / "density/P1_A_3.csv",index=False)
            pd.DataFrame({"chain": ["A"], "resnum": [3], "aa": ["C"], "acc": [83.5]}).to_csv(base / "dssp/P1.dssp",index=False)
            features.merge_rsa(base / "sites.csv", base / "density", base / "dssp", base / "rsa")
            result = pd.read_csv(base / "rsa/rsa_P1_A_3.csv")
            self.assertEqual(result.rsa.iloc[0], 0.5)
            self.assertNotIn("acc", result)


if __name__ == "__main__":
    unittest.main()
