"""Regression tests for the standard-library results verifier."""

import unittest

from scripts.verify_results import replay, verify_policy


def case(name, grade, prediction):
    return {
        "id": name,
        "grade": str(grade),
        **{f"logit_{i}": "2" if i == prediction else "0" for i in range(5)},
    }


class VerificationTests(unittest.TestCase):
    def test_referring_uncertain_positives_changes_the_denominator(self):
        negative = case("miss", 4, 0)
        negative["logit_0"] = "10"
        data = [negative, case("refer", 3, 2)]
        policy = dict(T=1.0, cutoff=0.9, negative_only=False)
        symmetric, first = replay(data, policy)
        asymmetric, second = replay(data, dict(policy, negative_only=True))
        self.assertEqual(first, {"miss"})
        self.assertEqual(first, second)
        self.assertEqual((symmetric["retained_ref"], asymmetric["retained_ref"]), (1, 2))
        self.assertEqual(symmetric["all_ref"], asymmetric["all_ref"])

    def test_tie_is_reviewed(self):
        data = [case("tie", 2, -1)]  # All five logits equal zero.
        counts, missed = replay(data, dict(T=1.0, cutoff=0.2, negative_only=True))
        self.assertEqual(counts["review"], 1)
        self.assertFalse(missed)

    def test_infeasible_policy_cannot_report_zero_misses(self):
        policy = dict(T=1.0, cutoff=None, negative_only=False)
        row = dict(run="test", cohort="test", policy="R2", T="1.0", cutoff="",
                   negative_only="False", n="1", status="no_feasible_cutoff", missed="")
        data = [case("one", 2, 0)]
        self.assertIsNone(verify_policy(data, policy, row))
        with self.assertRaises(ValueError):
            verify_policy(data, policy, dict(row, missed="0"))
