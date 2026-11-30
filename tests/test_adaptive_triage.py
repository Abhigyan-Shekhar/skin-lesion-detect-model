import math
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from coarse_fusion import predict_coarse_label
from history_simulator import aligned_fusion_histories
from question_engine import run_engine
from triage_state import build_belief_state


def payload(probs):
    return {"top_predictions": [{"label": k, "probability": v} for k, v in probs.items()]}


class AdaptiveTriageTests(unittest.TestCase):
    def setUp(self):
        self.probs = {"infectious": 0.05, "non_urgent_dermatologic": 0.05, "referral_urgent": 0.9}

    def test_v3_does_not_turn_categories_into_diseases(self):
        branch = payload(self.probs)
        for model in (branch, {"branches": {"opd": branch}}):
            state = build_belief_state(model)
            self.assertEqual(state["engine_output"]["profile"], "coarse_3way")
            rows = state["current_differential"]
            self.assertEqual({r["category"]: r["score"] for r in rows}, self.probs)
            self.assertEqual(rows[0]["category"], "referral_urgent")
            self.assertIn("urgent_review", state["stop_reasons"])
            self.assertIsNone(state["next_question"])

    def test_history_without_usable_evidence_is_identity(self):
        for answers in ({}, {"fever": "Not sure"}, {"fever": ""}, {"fever": None}, {"other": True}):
            with self.subTest(answers=answers):
                self.assertEqual(predict_coarse_label(self.probs, answers), ("referral_urgent", self.probs))

    def test_single_finding_moves_its_own_score_in_the_right_direction(self):
        for p in (0.01, 0.5, 0.98):
            image = {"infectious": p, "non_urgent_dermatologic": (1-p)/2, "referral_urgent": (1-p)/2}
            _, positive = predict_coarse_label(image, {"fever": "yes"})
            _, negative = predict_coarse_label(image, {"fever": False})
            self.assertGreater(positive["infectious"], p)
            self.assertLess(negative["infectious"], p)
            self.assertAlmostEqual(sum(positive.values()), 1)
            self.assertAlmostEqual(sum(negative.values()), 1)
            self.assertAlmostEqual(predict_coarse_label(image, {"fever": True}, alpha=1)[1]["infectious"], p)

    def test_no_fabricated_scores_for_invalid_image_vectors(self):
        for invalid in ({"mel": 1}, {"referral_urgent": 0.9}, dict(self.probs, infectious=math.nan),
                        dict(self.probs, infectious=-0.1), dict(self.probs, infectious=0.6)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                predict_coarse_label(invalid, {"fever": True})

    def test_top_k_is_only_for_display(self):
        partial = payload({"referral_urgent": 0.9})
        with self.assertRaises(ValueError):
            run_engine(partial)
        state = run_engine(dict(partial, coarse_probabilities=self.probs))
        self.assertEqual(state["scoring"]["updated_differential"][0]["score"], 0.9)

    def test_different_modalities_keep_separate_scores(self):
        result = run_engine({"branches": {"opd": payload(self.probs), "ham10000": payload({"mel": .6, "nv": .4})}})
        branches = result["scoring"]["branch_outputs"]
        self.assertEqual(branches["opd"]["profile"], "coarse_3way")
        self.assertEqual(branches["opd"]["updated_differential"][0]["score"], 0.9)
        self.assertEqual(branches["ham10000"]["updated_differential"][0]["display_name"], "Melanoma")
        self.assertEqual(result["scoring"]["urgency_level"], "urgent dermatologist review")

    def test_observed_history_is_keyed_by_image_and_never_inferred_from_diagnosis(self):
        frame = pd.DataFrame({"image": ["a", "b"], "Diagnosis": ["melanoma", "tinea"],
                              "observed_fever": [None, 0.0]})
        oracle, observed = aligned_fusion_histories(frame, "image", ["b", "a"])
        self.assertEqual(observed, [{"fever": False}, {}])
        self.assertIn("ring_shaped", oracle[0])
        self.assertIn("asymmetry", oracle[1])
        _, absent = aligned_fusion_histories(frame.drop(columns="observed_fever"), "image", ["a", "b"])
        self.assertFalse(any(absent))
        for ids in (["a", "a"], ["a"]):
            with self.assertRaises(ValueError):
                aligned_fusion_histories(frame, "image", ids)

    def test_follow_up_priority_uses_the_updated_differential(self):
        image = payload({"Eczema": .52, "Tinea corporis": .48})
        before = run_engine(image, max_category_questions=20)
        after = run_engine(image, {"ring_shaped": True}, max_category_questions=20)
        priorities = lambda r: {q["id"]: q["priority_score"] for q in r["questions"]}
        self.assertEqual(after["scoring"]["updated_differential"][0]["display_name"], "Tinea corporis")
        self.assertGreater(priorities(after)["central_clearing"], priorities(before)["central_clearing"])
        self.assertNotIn("ring_shaped", priorities(after))

    def test_unknown_uses_budget_but_is_not_a_negative_finding(self):
        image = payload({"infectious": 0.97, "referral_urgent": 0.01, "non_urgent_dermatologic": 0.02})
        state = build_belief_state(image, {"fever": "unknown"})
        self.assertEqual(state["questions_already_asked"], ["fever"])
        self.assertEqual(state["negative_findings"], [])
        self.assertTrue(state["should_continue"])
        self.assertNotEqual(state["next_question"]["id"], "fever")
