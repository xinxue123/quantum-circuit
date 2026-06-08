import sys
import tempfile
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from benchmark.dataset_splits import (
    canonicalize_molecule_name,
    dedupe_molecules,
    get_protocol,
    validate_protocol,
)


class DatasetSplitsTest(unittest.TestCase):
    def test_canonical_aliases(self):
        self.assertEqual(canonicalize_molecule_name("H3N"), "NH3")
        self.assertEqual(canonicalize_molecule_name("CH3OH"), "CH4O")
        self.assertEqual(canonicalize_molecule_name("HCN"), "CHN")
        self.assertEqual(canonicalize_molecule_name("C2H2"), "C2H2")

    def test_dedupe_canonical_names(self):
        self.assertEqual(
            dedupe_molecules(["H3N", "NH3", "CH3OH", "CH4O", "C2H2"]),
            ["NH3", "CH4O", "C2H2"],
        )

    def test_validate_protocol_with_expected_files(self):
        protocol = get_protocol("paper_small")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            for mol in protocol.train:
                (tmp_path / f"{mol}_adapt.json").write_text("[]", encoding="utf-8")
            report = validate_protocol(protocol, tmp_path)
            self.assertEqual(report["missing_train_trajectories"], [])
            self.assertEqual(report["train"], ["H2O", "CH4", "NH3", "LiH", "HF", "C2H2"])

    def test_new_qc26_protocols_are_resolvable(self):
        for name in ["qc26_main", "qc26_split_b", "qc26_split_c"]:
            protocol = get_protocol(name)
            self.assertEqual(protocol.name, name)
            self.assertGreater(len(protocol.train), 0)
            self.assertGreater(len(protocol.ood_eval), 0)

    def test_qc26_main_counts_and_disjoint_sets(self):
        protocol = get_protocol("qc26_main")
        self.assertEqual(len(protocol.train), 12)
        self.assertEqual(len(protocol.id_eval), 12)
        self.assertEqual(len(protocol.ood_eval), 8)
        self.assertEqual(protocol.train, protocol.id_eval)
        self.assertTrue(set(protocol.train).isdisjoint(set(protocol.ood_eval)))

    def test_qc26_protocols_do_not_invent_missing_26th_molecule(self):
        protocol = get_protocol("qc26_main")
        all_mols = set(protocol.train) | set(protocol.id_eval) | set(protocol.ood_eval)
        self.assertNotIn("C2H6", all_mols)
        self.assertNotIn("UNKNOWN_26TH", all_mols)


if __name__ == "__main__":
    unittest.main()
