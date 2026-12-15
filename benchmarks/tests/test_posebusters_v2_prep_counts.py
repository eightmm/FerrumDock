"""native_structure_counts forwarding from the bound native preparation report."""
import json
import unittest

import test_posebusters_v2_native_policy as NP

PREP = NP.PREP
RECEPTOR = {"atom_count": 40, "bond_count": 39, "formal_charge_sum": -2}
LIGAND = {"atom_count": 7, "formal_charge_sum": 0, "retained_hydrogen_count": 0}
SHA = {(block, field): value for block, field, value in NP.NativeReportBindingTests.DIGESTS}


def role_digests(role):
    return {field: value for (block, field), value in SHA.items() if block == role}


class NativeStructureCountTests(unittest.TestCase):
    setUp = NP.TestNativePolicy.setUp
    _report_run = NP.TestNativePolicy._report_run
    _reporting = NP.NativeReportBindingTests._reporting
    _prepare = NP.NativeReportBindingTests._prepare
    _assert_rejected = NP.NativeReportBindingTests._assert_rejected
    _v1 = NP.NativeReportBindingTests._v1
    SCHEMA = NP.NativeReportBindingTests.SCHEMA
    DIGESTS = NP.NativeReportBindingTests.DIGESTS
    ROW = NP.NativeReportBindingTests.ROW

    def _report(self, receptor=RECEPTOR, ligand=LIGAND):
        return self._v1({"receptor": {"options": "pdb x", **receptor},
                         "ligand": {"options": "y", **ligand}})

    def test_bound_counts_are_published_per_role_without_a_receipt(self):
        meta = self._prepare(self._report(), {})
        self.assertEqual(meta["native_structure_counts"], {
            "receptor": {**RECEPTOR, "dropped_hetero_count": 0, **role_digests("receptor")},
            "ligand": {**LIGAND, **role_digests("ligand")},
        })
        self.assertNotIn("native_preparation_receipt", meta)
        self.assertNotIn(str(self.root), json.dumps(meta["native_structure_counts"]))

    def test_strict_and_omission_arms_keep_their_receipt(self):
        sulfate = NP.TestNativePolicy()._sulfate_report()
        for label, report, flags in (
            ("strict", sulfate, {"retain_sulfate": True}),
            ("omission", NP.FixedIonReceiptForwardingTests._plain(),
             {"omit_incomplete_outside_box": True}),
        ):
            with self.subTest(label=label):
                legacy = self._prepare(report, flags)
                self.assertNotIn("native_structure_counts", legacy)
                bound = self._v1(report)
                bound["receptor"].update(RECEPTOR)
                bound["ligand"].update(LIGAND)
                meta = self._prepare(bound, flags)
                counts = meta.pop("native_structure_counts")
                self.assertEqual(meta, legacy)
                self.assertEqual(counts["receptor"]["formal_charge_sum"], -2)
                self.assertEqual(counts["ligand"]["atom_count"], 7)

    def test_absent_fields_stay_absent(self):
        charge_only = self._prepare(self._report({"formal_charge_sum": 3}, {}), {})
        self.assertEqual(charge_only["native_structure_counts"], {
            "receptor": {"formal_charge_sum": 3, "dropped_hetero_count": 0,
                         **role_digests("receptor")},
        })
        # Counts without a charge do not publish a role.
        no_charge = self._report({"atom_count": 40, "bond_count": 39}, {"atom_count": 7})
        self.assertNotIn("native_structure_counts", self._prepare(no_charge, {}))
        # The ligand report records no bonds, so none is forwarded for it.
        extra = self._prepare(self._report(ligand={**LIGAND, "bond_count": 6}), {})
        self.assertNotIn("bond_count", extra["native_structure_counts"]["ligand"])

    def test_unbound_or_missing_report_publishes_nothing(self):
        legacy = {"receptor": dict(RECEPTOR), "ligand": dict(LIGAND)}
        malformed = {"receptor": {"atom_count": True}, "ligand": {"formal_charge_sum": "0"}}
        for report in (None, legacy, malformed):
            with self.subTest(report=report):
                self.assertNotIn("native_structure_counts", self._prepare(report, {}))

    def test_nothing_is_published_without_verified_digests(self):
        (self.root / "complex-preparation.json").write_text(json.dumps(self._report()))
        counts: dict = {}
        PREP._native_receipt(self.root, PREP.resolve_native_policy(True), None, counts)
        self.assertEqual(counts, {})

    def test_malformed_bound_values_fail_the_row(self):
        for role, fields in PREP.NATIVE_STRUCTURE_FIELDS.items():
            for field in fields:
                if field == "dropped_hetero_count":
                    continue  # covered by the strict hetero policy tests
                bad_values = [True, 1.0, "1", None]
                if field != "formal_charge_sum":
                    bad_values.append(-1)
                for bad in bad_values:
                    with self.subTest(role=role, field=field, bad=bad):
                        report = self._report()
                        report[role][field] = bad
                        self._assert_rejected(report, {}, f"{role}.{field}")

    def test_swapped_digests_fail_the_row(self):
        for first, second in (
            (("receptor", "source_sha256"), ("ligand", "source_sha256")),
            (("receptor", "receptor_pdbqt_sha256"), ("receptor", "receptor_fdmol_sha256")),
            (("ligand", "ligand_pdbqt_sha256"), ("ligand", "ligand_fdmol_sha256")),
        ):
            with self.subTest(first=first, second=second):
                report = self._report()
                report[first[0]][first[1]] = SHA[second]
                report[second[0]][second[1]] = SHA[first]
                self._assert_rejected(report, {}, "does not match")


if __name__ == "__main__":
    unittest.main()
