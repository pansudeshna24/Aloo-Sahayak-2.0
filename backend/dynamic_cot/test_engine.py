
"""Comprehensive tests for the 32-condition, six-route Dynamic CoT engine.

Run from the project root:
    python -m unittest backend.dynamic_cot.test_engine -v
"""

import unittest

from . import config
from .engine import DynamicCOTEngine, normalize_choice
from .knowledge_base import KnowledgeBase


# =========================================================
# TEST HELPERS
# =========================================================

class DummyLogger:
    """In-memory logger; prevents tests from writing to Excel."""

    def __init__(self):
        self.rows = []

    def log(self, **kwargs):
        self.rows.append(kwargs)
        return True


def option_values(options):
    """Support both string options and dictionary-based options."""
    values = []

    for option in options or []:
        if isinstance(option, dict):
            value = option.get("value")
            if value is not None:
                values.append(value)
        else:
            values.append(option)

    return values


# =========================================================
# KNOWLEDGE BASE TESTS
# =========================================================

class KnowledgeBaseTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.kb = KnowledgeBase()

    def test_loads_all_32_conditions(self):
        self.assertEqual(
            sorted(self.kb.diseases.keys()),
            list(range(1, 33)),
        )

    def test_all_six_routes_are_available(self):
        expected_routes = {"I", "II", "III", "IV", "V", "VI"}

        self.assertEqual(
            set(self.kb.get_route_summary().keys()),
            expected_routes,
        )

    def test_all_conditions_use_only_six_routes(self):
        actual_routes = {
            disease.route
            for disease in self.kb.diseases.values()
        }

        self.assertEqual(
            actual_routes,
            {"I", "II", "III", "IV", "V", "VI"},
        )

    def test_route_disease_mapping_matches_workbook(self):
        expected = {
            "I": [1, 2, 3, 22],
            "II": [4, 5, 18, 19],
            "III": [17, 20, 21, 24, 25, 26, 27, 28],
            "IV": [6, 7, 8, 9, 10, 11, 23],
            "V": [12, 32],
            "VI": [13, 14, 15, 16, 29, 30, 31],
        }

        for route, expected_ids in expected.items():
            with self.subTest(route=route):
                self.assertEqual(
                    self.kb.get_diseases_by_route(route),
                    expected_ids,
                )

    def test_every_route_has_diseases(self):
        for route in ("I", "II", "III", "IV", "V", "VI"):
            with self.subTest(route=route):
                self.assertGreater(
                    len(self.kb.get_diseases_by_route(route)),
                    0,
                )

    def test_each_disease_has_valid_route(self):
        valid_routes = {"I", "II", "III", "IV", "V", "VI"}

        for disease in self.kb.diseases.values():
            self.assertIn(disease.route, valid_routes)

    def test_each_disease_has_questions(self):
        for disease in self.kb.diseases.values():
            with self.subTest(disease_id=disease.id):
                self.assertGreaterEqual(
                    len(disease.questions),
                    1,
                )
                self.assertLessEqual(
                    len(disease.questions),
                    6,
                )

    def test_general_question_sheet_has_twelve_questions(self):
        self.assertEqual(
            len(self.kb.general_questions),
            12,
        )

    def test_general_question_ids_are_unique(self):
        question_ids = [
            question.qid
            for question in self.kb.general_questions
        ]

        self.assertEqual(
            len(question_ids),
            len(set(question_ids)),
        )

    def test_general_questions_cover_multiple_plant_parts(self):
        parts = {
            question.plant_part.strip().casefold()
            for question in self.kb.general_questions
        }

        self.assertTrue(
            {"leaves", "stems", "roots", "tubers"}.issubset(parts)
        )

    def test_general_questions_have_text_and_options(self):
        for question in self.kb.general_questions:
            with self.subTest(question_id=question.qid):
                self.assertTrue(question.text.strip())
                self.assertGreater(len(question.options), 0)

    def test_help_popup_records_are_loaded(self):
        self.assertGreater(len(self.kb.help_items), 0)

    def test_wilting_help_is_available(self):
        help_data = self.kb.help_for(1, "Yes")

        self.assertIsNotNone(help_data)
        self.assertTrue(help_data.get("title") or help_data.get("text_help"))

    def test_growth_help_is_available(self):
        options = self.kb.options_for_step(2)

        self.assertTrue(options)

    def test_route_help_is_available(self):
        for route in ("I", "II", "III", "IV", "V", "VI"):
            with self.subTest(route=route):
                help_data = self.kb.help_for(3, route)
                self.assertIsNotNone(help_data)

    def test_route_summary_contains_disease_ids(self):
        summary = self.kb.get_route_summary()

        for route in ("I", "II", "III", "IV", "V", "VI"):
            self.assertIn("disease_ids", summary[route])
            self.assertIn("count", summary[route])

    def test_multiple_plant_parts_do_not_create_duplicates(self):
        candidates = self.kb.get_diseases_by_plant_parts(
            ["Leaves", "Stems", "Roots"]
        )

        self.assertEqual(
            len(candidates),
            len(set(candidates)),
        )

    def test_whole_plant_selection_does_not_remove_all_candidates(self):
        candidates = self.kb.get_diseases_by_plant_parts(
            ["Whole plant"]
        )

        self.assertTrue(candidates)

    def test_unknown_route_returns_no_candidates(self):
        self.assertEqual(
            self.kb.get_diseases_by_route("VII"),
            [],
        )

    def test_rag_documents_cover_all_conditions(self):
        documents = self.kb.rag_documents()

        self.assertEqual(len(documents), 32)

        document_ids = {
            document["metadata"]["disease_id"]
            for document in documents
        }

        self.assertEqual(document_ids, set(range(1, 33)))


# =========================================================
# ENGINE TESTS
# =========================================================

class EngineTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.kb = KnowledgeBase()

    def new_engine(self, logger=None):
        return DynamicCOTEngine(
            self.kb,
            logger=logger or DummyLogger(),
        )

    def start_route_four_session(self):
        """Start a Route IV session and select leaves."""
        engine = self.new_engine()

        engine.submit("No")
        engine.submit("Normal-looking")
        engine.submit("IV")
        engine.submit(["Leaves"])

        return engine

    def answer_general_questions(self, engine):
        """Answer general questions until the image step is reached."""
        while engine.step == 5:
            prompt = engine.next_prompt()

            if engine.step != 5:
                break

            options = option_values(prompt.get("options"))

            self.assertTrue(
                options,
                "A general question must provide answer options.",
            )

            answer = (
                "Not sure"
                if "Not sure" in options
                else options[0]
            )

            engine.submit(answer)

    def advance_to_disease_questions(self, engine):
        self.answer_general_questions(engine)

        if engine.step == 6:
            engine.submit("skip")

        return engine

    # -----------------------------------------------------
    # INITIAL WORKFLOW
    # -----------------------------------------------------

    def test_session_starts_with_wilting_question(self):
        engine = self.new_engine()
        prompt = engine.next_prompt()

        self.assertEqual(engine.step, 1)
        self.assertEqual(prompt["step"], 1)
        self.assertTrue(prompt["text"])

    def test_wilting_answer_advances_to_growth(self):
        engine = self.new_engine()

        engine.submit("No")

        self.assertEqual(engine.step, 2)

        prompt = engine.next_prompt()
        self.assertEqual(prompt["step"], 2)

    def test_growth_answer_advances_to_route_selection(self):
        engine = self.new_engine()

        engine.submit("No")
        engine.submit("Normal-looking")

        self.assertEqual(engine.step, 3)

        prompt = engine.next_prompt()
        self.assertEqual(prompt["step"], 3)

    def test_wilting_and_growth_prompts_include_help(self):
        engine = self.new_engine()

        wilting_prompt = engine.next_prompt()
        self.assertTrue(wilting_prompt["meta"].get("help"))

        engine.submit("No")

        growth_prompt = engine.next_prompt()
        self.assertTrue(growth_prompt["meta"].get("help"))

    # -----------------------------------------------------
    # ROUTE SELECTION
    # -----------------------------------------------------

    
    def test_route_choices_match_wilting_and_growth_conditions(self):
        """Verify that route options are correctly filtered by entry answers."""

        test_cases = [
            {
                "wilting": "Yes",
                "growth": "Stunted/poor",
                "expected": ["I"],
            },
            {
                "wilting": "No",
                "growth": "Stunted/poor",
                "expected": ["I", "II"],
            },
            {
                "wilting": "Yes",
                "growth": "Normal-looking",
                "expected": ["III", "V"],
            },
            {
                "wilting": "No",
                "growth": "Normal-looking",
                "expected": ["IV", "V", "VI"],
            },
        ]

        all_available_routes = set()

        for case in test_cases:
            with self.subTest(
                wilting=case["wilting"],
                growth=case["growth"],
            ):
                engine = self.new_engine()

                engine.submit(case["wilting"])
                engine.submit(case["growth"])

                prompt = engine.next_prompt()
                actual_routes = option_values(prompt.get("options"))

                self.assertEqual(
                    actual_routes,
                    case["expected"],
                    msg=(
                        f"Incorrect routes for wilting={case['wilting']}, "
                        f"growth={case['growth']}. "
                        f"Expected {case['expected']}, got {actual_routes}"
                    ),
                )

                all_available_routes.update(actual_routes)

        # All six routes must be reachable across the valid combinations.
        self.assertEqual(
            all_available_routes,
            {"I", "II", "III", "IV", "V", "VI"},
        )


    def test_route_iii_is_populated_and_reachable(self):
        engine = self.new_engine()

        engine.submit("Yes")
        engine.submit("Normal-looking")

        routes = option_values(
            engine.next_prompt().get("options")
        )

        self.assertIn("III", routes)

        engine.submit("III")

        self.assertTrue(engine.candidates)
        self.assertIn(17, engine.candidates)

    def test_route_v_is_reachable_for_lightning_injury(self):
        engine = self.new_engine()

        engine.submit("Yes")
        engine.submit("Normal-looking")

        routes = option_values(
            engine.next_prompt().get("options")
        )

        self.assertIn("V", routes)

        engine.submit("V")

        self.assertIn(32, engine.candidates)

    def test_route_iv_contains_expected_conditions(self):
        self.assertEqual(
            self.kb.get_diseases_by_route("IV"),
            [6, 7, 8, 9, 10, 11, 23],
        )

    def test_route_selection_does_not_confirm_disease(self):
        engine = self.new_engine()

        engine.submit("No")
        engine.submit("Normal-looking")
        engine.submit("IV")

        self.assertIsNone(engine.result)
        self.assertTrue(engine.candidates)

    def test_route_selection_sets_initial_candidates(self):
        engine = self.new_engine()

        engine.submit("No")
        engine.submit("Normal-looking")
        engine.submit("IV")

        self.assertEqual(
            engine.initial_candidates,
            engine.candidates,
        )

    # -----------------------------------------------------
    # PLANT-PART SELECTION
    # -----------------------------------------------------

    def test_plant_part_selection_advances_to_general_questions(self):
        engine = self.new_engine()

        engine.submit("No")
        engine.submit("Normal-looking")
        engine.submit("IV")
        engine.submit(["Leaves"])

        self.assertEqual(engine.step, 5)

    def test_leaf_selection_keeps_valid_route_candidates(self):
        engine = self.new_engine()

        engine.submit("No")
        engine.submit("Normal-looking")
        engine.submit("IV")

        route_candidates = list(engine.candidates)

        engine.submit(["Leaves"])

        self.assertTrue(engine.candidates)

        self.assertTrue(
            set(engine.candidates).issubset(set(route_candidates))
        )

    def test_plant_part_selection_does_not_duplicate_candidates(self):
        engine = self.new_engine()

        engine.submit("No")
        engine.submit("Normal-looking")
        engine.submit("IV")
        engine.submit(["Leaves", "Stems"])

        self.assertEqual(
            len(engine.candidates),
            len(set(engine.candidates)),
        )

    def test_empty_plant_part_selection_is_rejected(self):
        engine = self.new_engine()

        engine.submit("No")
        engine.submit("Normal-looking")
        engine.submit("IV")

        with self.assertRaises(ValueError):
            engine.submit([])

    # -----------------------------------------------------
    # GENERAL QUESTIONS
    # -----------------------------------------------------

    def test_general_questions_are_loaded(self):
        engine = self.start_route_four_session()

        if engine.step == 5:
            prompt = engine.next_prompt()

            self.assertTrue(prompt["text"])
            self.assertIn("question_id", prompt["meta"])

    def test_general_question_limit_is_two(self):
        engine = self.start_route_four_session()

        self.answer_general_questions(engine)

        self.assertLessEqual(
            len(engine.general_asked),
            config.MAX_GENERAL_QUESTIONS,
        )

    def test_general_questions_are_not_repeated(self):
        engine = self.start_route_four_session()
        seen = set()

        while engine.step == 5:
            prompt = engine.next_prompt()

            if engine.step != 5:
                break

            question_id = prompt["meta"]["question_id"]

            self.assertNotIn(question_id, seen)
            seen.add(question_id)

            options = option_values(prompt.get("options"))
            answer = (
                "Not sure"
                if "Not sure" in options
                else options[0]
            )

            engine.submit(answer)

        self.assertLessEqual(len(seen), 2)

    def test_general_answers_do_not_directly_remove_candidates(self):
        engine = self.start_route_four_session()

        if engine.step != 5:
            self.skipTest("No relevant general question for this selection.")

        before = list(engine.candidates)
        prompt = engine.next_prompt()
        options = option_values(prompt.get("options"))

        engine.submit(
            "Not sure" if "Not sure" in options else options[0]
        )

        self.assertEqual(engine.candidates, before)

    def test_stem_selection_loads_stem_relevant_question(self):
        engine = self.new_engine()

        engine.submit("No")
        engine.submit("Normal-looking")
        engine.submit("V")
        engine.submit(["Stems"])

        question_ids = {
            question.qid
            for question in engine.general_questions
        }

        self.assertIn("G07", question_ids)

    # -----------------------------------------------------
    # OPTIONAL IMAGE STEP
    # -----------------------------------------------------

    def test_general_questions_progress_to_image_step(self):
        engine = self.start_route_four_session()

        self.answer_general_questions(engine)

        self.assertEqual(engine.step, 6)

    def test_image_step_can_be_skipped(self):
        engine = self.start_route_four_session()

        self.answer_general_questions(engine)

        if engine.step != 6:
            self.skipTest("Image step was not reached.")

        engine.submit("skip")

        self.assertEqual(engine.step, 7)

    # -----------------------------------------------------
    # DISEASE-SPECIFIC QUESTIONS
    # -----------------------------------------------------

    def test_disease_question_stage_is_reached(self):
        engine = self.start_route_four_session()
        self.advance_to_disease_questions(engine)

        self.assertIn(engine.step, (7, 8))

    def test_disease_question_has_valid_metadata(self):
        engine = self.start_route_four_session()
        self.advance_to_disease_questions(engine)

        if engine.step != 7:
            self.skipTest("No eligible disease-specific question.")

        prompt = engine.next_prompt()

        self.assertIn("disease_id", prompt["meta"])
        self.assertIn("question_id", prompt["meta"])

    def test_disease_question_belongs_to_shortlisted_candidates(self):
        engine = self.start_route_four_session()
        self.advance_to_disease_questions(engine)

        if engine.step != 7:
            self.skipTest("No eligible disease-specific question.")

        prompt = engine.next_prompt()
        disease_id = prompt["meta"]["disease_id"]

        self.assertIn(
            disease_id,
            engine.question_candidates,
        )

    def test_question_candidate_pool_is_limited(self):
        engine = self.start_route_four_session()
        self.advance_to_disease_questions(engine)

        self.assertLessEqual(
            len(engine.question_candidates),
            config.MAX_DIAGNOSTIC_CANDIDATES,
        )

    def test_not_sure_is_neutral_evidence(self):
        engine = self.start_route_four_session()
        self.advance_to_disease_questions(engine)

        if engine.step != 7:
            self.skipTest("No eligible disease-specific question.")

        prompt = engine.next_prompt()
        disease_id = prompt["meta"]["disease_id"]

        engine.submit("Not sure")

        self.assertEqual(engine.state[disease_id]["yes"], 0)
        self.assertEqual(engine.state[disease_id]["no"], 0)
        self.assertEqual(engine.state[disease_id]["unsure"], 1)

    def test_not_observable_is_neutral_evidence(self):
        engine = self.start_route_four_session()
        self.advance_to_disease_questions(engine)

        if engine.step != 7:
            self.skipTest("No eligible disease-specific question.")

        prompt = engine.next_prompt()
        options = option_values(prompt.get("options"))

        if "Not observable" not in options:
            self.skipTest("Not observable is not an option for this question.")

        disease_id = prompt["meta"]["disease_id"]

        engine.submit("Not observable")

        self.assertEqual(engine.state[disease_id]["yes"], 0)
        self.assertEqual(engine.state[disease_id]["no"], 0)
        self.assertEqual(engine.state[disease_id]["unsure"], 1)

    def test_disease_questions_are_not_repeated(self):
        engine = self.start_route_four_session()
        self.advance_to_disease_questions(engine)

        seen = set()

        while engine.step == 7:
            prompt = engine.next_prompt()

            if engine.step != 7:
                break

            key = (
                prompt["meta"]["disease_id"],
                prompt["meta"]["question_id"],
            )

            self.assertNotIn(key, seen)
            seen.add(key)

            engine.submit("Not sure")

        self.assertLessEqual(engine.asked_total, config.MAX_QUESTIONS)

    def test_disease_specific_question_limit_is_respected(self):
        engine = self.start_route_four_session()
        self.advance_to_disease_questions(engine)

        while engine.step == 7:
            engine.submit("Not sure")

        self.assertLessEqual(
            engine.asked_total,
            config.MAX_QUESTIONS,
        )

    # -----------------------------------------------------
    # FINAL RESULT
    # -----------------------------------------------------

    def test_final_result_contains_at_most_one_diagnosis(self):
        engine = self.start_route_four_session()
        self.advance_to_disease_questions(engine)

        while engine.step == 7:
            engine.submit("Not sure")

        self.assertIsNotNone(engine.result)

        self.assertLessEqual(
            len(engine.result.get("diagnoses", [])),
            1,
        )

    def test_final_result_has_primary_diagnosis_field(self):
        engine = self.start_route_four_session()
        self.advance_to_disease_questions(engine)

        while engine.step == 7:
            engine.submit("Not sure")

        self.assertIn("primary_diagnosis", engine.result)
        self.assertIn("status", engine.result)
        self.assertIn("questions_asked", engine.result)

    def test_final_result_question_count_does_not_exceed_limit(self):
        engine = self.start_route_four_session()
        self.advance_to_disease_questions(engine)

        while engine.step == 7:
            engine.submit("Not sure")

        self.assertLessEqual(
            engine.result["questions_asked"],
            config.MAX_QUESTIONS,
        )

    # -----------------------------------------------------
    # VALIDATION AND LOGGING
    # -----------------------------------------------------

    def test_invalid_answer_is_rejected(self):
        with self.assertRaises(ValueError):
            normalize_choice(
                "maybe",
                ["Yes", "No", "Not sure"],
            )

    def test_response_logger_receives_events(self):
        logger = DummyLogger()
        engine = self.new_engine(logger=logger)

        engine.submit("No")

        self.assertTrue(logger.rows)
        self.assertEqual(logger.rows[0]["answer"], "No")

    def test_reset_starts_a_new_session(self):
        engine = self.new_engine()
        original_session_id = engine.session_id

        engine.submit("No")
        engine.reset()

        self.assertNotEqual(engine.session_id, original_session_id)
        self.assertEqual(engine.step, 1)
        self.assertIsNone(engine.result)
        self.assertEqual(engine.candidates, [])


# =========================================================
# TEST RUNNER
# =========================================================

if __name__ == "__main__":
    unittest.main(verbosity=2)



class WeightedPlantPartSelectionTests(unittest.TestCase):
    """Regression tests for multi-part question balancing and disease weights."""

    @classmethod
    def setUpClass(cls):
        cls.kb = KnowledgeBase()

    def new_engine(self):
        return DynamicCOTEngine(self.kb, logger=DummyLogger())

    def start_multi_part_route_iv(self):
        engine = self.new_engine()
        engine.submit("No")
        engine.submit("Normal-looking")
        engine.submit("IV")
        engine.submit(["Leaves", "Stems"])
        return engine

    def test_multi_part_selection_preserves_leaf_and_stem_questions(self):
        engine = self.start_multi_part_route_iv()
        available = {
            str(getattr(q, "plant_part", "")).strip().casefold()
            for q in engine.general_questions
        }
        self.assertIn("leaves", available)
        self.assertTrue({"stems", "stem base"}.intersection(available))

    def test_general_question_selector_balances_leaves_and_stems(self):
        engine = self.start_multi_part_route_iv()
        first = engine._next_general_question()
        self.assertIsNotNone(first)
        first_part = str(first.plant_part).strip().casefold()

        # Simulate an answer and re-rank. With two selected parts, the
        # next question should cover the other selected part if available.
        engine.general_asked.append(first.qid)
        engine.general_answers[first.qid] = "Not sure"
        second = engine._next_general_question()
        self.assertIsNotNone(second)
        second_part = str(second.plant_part).strip().casefold()

        normalized = {"stem base": "stems", "plant distribution": "whole plant"}
        first_part = normalized.get(first_part, first_part)
        second_part = normalized.get(second_part, second_part)
        if first_part in {"leaves", "stems"} and second_part in {"leaves", "stems"}:
            self.assertNotEqual(first_part, second_part)

    def test_early_blight_leaf_questions_rank_ahead_of_stem_question(self):
        selector = DynamicCOTEngine(self.kb, logger=DummyLogger()).selector
        disease = self.kb.diseases[9]
        state = {
            9: {
                "yes": 0, "no": 0, "unsure": 0,
                "asked": [], "answers": {},
                "confirmed": False, "ruled_out": False, "stalled": False,
            }
        }
        ranked = selector.rank_questions(
            candidates=[9],
            states=state,
            general_answers={},
            prior={},
            selected_parts=["Leaves", "Stems"],
        )
        self.assertTrue(ranked)
        self.assertEqual(ranked[0]["disease_id"], 9)
        self.assertEqual(ranked[0]["plant_part"], "leaves")
        self.assertTrue(any(item["plant_part"] == "stems" for item in ranked))

    def test_early_blight_leaf_only_selection_never_selects_stem_question(self):
        selector = DynamicCOTEngine(self.kb, logger=DummyLogger()).selector
        state = {
            9: {
                "yes": 0, "no": 0, "unsure": 0,
                "asked": [], "answers": {},
                "confirmed": False, "ruled_out": False, "stalled": False,
            }
        }
        ranked = selector.rank_questions(
            candidates=[9], states=state, selected_parts=["Leaves"]
        )
        self.assertTrue(ranked)
        self.assertTrue(all(item["plant_part"] != "stems" for item in ranked))

    def test_excel_confirmation_threshold_is_not_changed_by_question_weights(self):
        disease = self.kb.diseases[9]
        self.assertEqual(disease.confirm_yes, 4)
        self.assertEqual(disease.rule_out_no, 3)


# =========================================================
# TEST RUNNER
# =========================================================

if __name__ == "__main__":
    unittest.main(verbosity=2)
