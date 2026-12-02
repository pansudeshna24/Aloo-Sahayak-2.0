"""Adaptive selector for candidate-aware Dynamic CoT diagnostic questions.

Responsibilities:
    1. Rank general symptom questions.
    2. Rank disease-specific Q1-Q6 questions.
    3. Use the current candidate disease pool.
    4. Re-rank questions after each submitted answer.
    5. Avoid repeated or semantically duplicate questions.
    6. Prefer questions that distinguish between candidates.
    7. Treat unsure/not-observable answers as neutral.
    8. Keep image predictions as supporting evidence only.

The selector ranks questions. It does not independently confirm
or rule out a disease. Diagnostic decisions remain the responsibility
of the Dynamic COT engine.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List, Optional, Sequence, Set, Tuple

from . import config


# ---------------------------------------------------------------------
# TEXT NORMALIZATION
# ---------------------------------------------------------------------

STOP_WORDS = {
    "the", "a", "an", "is", "are", "was", "were",
    "do", "does", "did", "has", "have", "had",
    "to", "of", "in", "on", "at", "and", "or",
    "with", "your", "you", "it", "this", "that",
    "there", "any", "appear", "appears", "plant",
    "plants", "leaves", "leaf", "symptom", "symptoms",
    "potato", "potatoes", "show", "shows", "visible",
    "seen", "look", "looks", "present", "observed",
    "whether", "which", "what", "when", "where",
    "can", "could", "would", "should", "from",
    "into", "around", "across", "during", "after",
    "before", "more", "less", "one", "some",
}


NEUTRAL_ANSWERS = {
    "",
    "not sure",
    "unsure",
    "not observable",
    "unknown",
    "cannot tell",
    "unable to observe",
    "not visible",
}


YES_ANSWERS = {
    "yes",
    "y",
    "true",
    "present",
    "visible",
    "observed",
}


NO_ANSWERS = {
    "no",
    "n",
    "false",
    "absent",
    "not present",
    "not visible",
}


FEATURE_GROUPS = {
    "leaf_spots": {
        "spot", "spots", "lesion", "lesions",
        "patch", "patches", "ring", "rings",
        "target", "halo", "necrotic",
        "necrosis", "brown", "black",
    },

    "yellowing": {
        "yellow", "yellowing", "pale",
        "chlorosis", "interveinal",
        "yellowish", "paling",
    },

    "wilting": {
        "wilt", "wilting", "droop",
        "drooping", "collapse", "collapsed",
        "flaccid",
    },

    "rotting": {
        "rot", "rotting", "soft",
        "soften", "decay", "decayed",
        "rotted", "waterlogged",
    },

    "deformation": {
        "curl", "curled", "rolling",
        "rolled", "crinkle", "crinkled",
        "twisted", "distorted", "deformed",
        "mosaic", "wrinkled",
    },

    "fungal_growth": {
        "white", "grey", "gray", "fuzzy",
        "growth", "mould", "mold",
        "powdery", "mycelium", "fungal",
        "spores",
    },

    "stem_symptoms": {
        "stem", "stems", "stalk",
        "stalks", "collar", "shoot",
        "shoots",
    },

    "tuber_symptoms": {
        "tuber", "tubers", "potato",
        "potatoes", "skin", "flesh",
        "eyes",
    },

    "root_symptoms": {
        "root", "roots", "rooting",
        "rootlets",
    },

    "growth_condition": {
        "stunted", "stunting", "growth",
        "height", "short", "small",
        "poor", "reduced", "dwarf",
    },

    "leaf_age": {
        "young", "younger", "older",
        "old", "upper", "lower",
        "top", "bottom",
    },

    "discoloration": {
        "colour", "color", "discoloration",
        "discolored", "discoloured",
        "bronze", "bronzing", "reddish",
        "purple", "pale",
    },

    "field_distribution": {
        "scattered", "patches", "field",
        "uniform", "random", "spread",
        "distribution", "plant",
    },
}


# ---------------------------------------------------------------------
# TEXT UTILITIES
# ---------------------------------------------------------------------

def _normalize_answer(value) -> str:
    """Normalize an answer for consistent comparison."""
    text = str(value or "").strip().casefold()
    text = re.sub(r"\s+", " ", text)
    return text


def _tokens(value) -> Set[str]:
    """Extract meaningful tokens from text."""
    words = re.findall(
        r"[a-z0-9]+",
        str(value or "").casefold(),
    )

    return {
        word
        for word in words
        if word not in STOP_WORDS and len(word) > 2
    }


def _normalized_text(value) -> str:
    """Normalize text for duplicate-question detection."""
    return " ".join(sorted(_tokens(value)))


def _feature_tag(question) -> str:
    """
    Identify a question's symptom feature.

    Uses an existing feature_tag when available.
    Otherwise, infers one from the question text.
    """
    existing = getattr(question, "feature_tag", None)

    if existing:
        return str(existing).strip().casefold()

    text = getattr(question, "text", "")
    words = _tokens(text)

    for tag, terms in FEATURE_GROUPS.items():
        if words.intersection(terms):
            return tag

    return "general_symptom"



def _question_part(question) -> str:
    """Infer the plant part a question investigates.

    Workbook plant-part mapping remains authoritative for diseases. This
    helper is used only to prioritize a question within the farmer-selected
    parts; it never removes a selected plant part from consideration.
    """
    text = _get_question_text(question).casefold()
    tokens = set(re.findall(r"[a-z0-9]+", text))

    if tokens.intersection({"tuber", "tubers", "potato", "skin", "flesh", "eyes"}):
        return "tubers"
    if tokens.intersection({"root", "roots", "rootlets", "rooting"}):
        return "roots"
    if tokens.intersection({"stem", "stems", "stalk", "stalks", "collar", "stem-base"}):
        return "stems"
    if tokens.intersection({"leaf", "leaves", "foliage", "lesion", "lesions", "spots", "spot"}):
        return "leaves"
    # Unqualified spots/lesions in potato disease question banks usually
    # refer to foliage unless a stem, root or tuber was named above.
    if tokens.intersection({"lesion", "lesions", "spots", "spot", "rings", "ring", "halo"}):
        return "leaves"
    return "whole plant"


def _normalize_part(value) -> str:
    text = str(value or "").strip().casefold()
    aliases = {
        "leaf": "leaves", "leaves": "leaves",
        "stem": "stems", "stems": "stems", "stem base": "stems",
        "root": "roots", "roots": "roots",
        "tuber": "tubers", "tubers": "tubers",
        "whole plant": "whole plant", "plant distribution": "whole plant",
        "not sure": "whole plant",
    }
    return aliases.get(text, text)


def _safe_int(value, default=0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return default


def _safe_float(value, default=0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return default


def _get_question_text(question) -> str:
    """Support both Question objects and dictionary questions."""
    if isinstance(question, dict):
        return str(
            question.get("text")
            or question.get("question")
            or ""
        ).strip()

    return str(
        getattr(question, "text", "")
    ).strip()


def _get_question_id(question) -> str:
    """Support both Question objects and dictionary questions."""
    if isinstance(question, dict):
        return str(
            question.get("qid")
            or question.get("question_id")
            or question.get("id")
            or ""
        ).strip()

    return str(
        getattr(question, "qid", "")
    ).strip()


# ---------------------------------------------------------------------
# ADAPTIVE QUESTION SELECTOR
# ---------------------------------------------------------------------

class AdaptiveQuestionSelector:
    """
    Candidate-aware adaptive question selector.

    Existing interface retained:

        selector = AdaptiveQuestionSelector(kb)

        ranked = selector.rank_questions(
            candidates,
            states,
            general_answers,
            prior,
        )

        selected = selector.select_next_question(
            candidates,
            states,
            general_answers,
            prior,
        )

    Additional general-question interface:

        ranked_general = selector.rank_general_questions(
            selected_parts,
            candidates,
            general_answers,
        )
    """

    def __init__(self, kb):
        self.kb = kb

    # -----------------------------------------------------------------
    # GENERAL ANSWER PROFILE
    # -----------------------------------------------------------------

    def _general_answer_values(self, general_answers=None):
        """Return normalized general answers indexed by question ID."""
        result = {}

        for qid, answer in (general_answers or {}).items():
            value = _normalize_answer(answer)

            if value in NEUTRAL_ANSWERS:
                continue

            result[str(qid).strip().upper()] = value

        return result

    def _general_symptom_profile(self, general_answers=None):
        """Infer observed symptoms from answer text, not brittle G01/G02 IDs.

        Workbook question IDs can change when the spreadsheet is edited.
        The question text and selected answer are therefore the source of
        symptom meaning. Negative and neutral answers never create positive
        symptom features.
        """
        answers = general_answers or {}
        lookup = {
            str(getattr(q, "qid", "")).strip().upper(): str(getattr(q, "text", "") or "")
            for q in getattr(self.kb, "general_questions", []) or []
        }
        profile = set()

        for qid, raw_answer in answers.items():
            answer = _normalize_answer(raw_answer)
            question = lookup.get(str(qid).strip().upper(), "")
            combined = f"{question} {raw_answer}".casefold()

            if answer in NEUTRAL_ANSWERS:
                continue
            if answer in NO_ANSWERS or re.match(
                r"^(no|none|not present|no visible|no clear|without|absent)\b",
                answer,
            ):
                continue

            # Main leaf symptom. "Patches" in a field-distribution answer
            # describes where plants occur, not lesions on the leaf.
            is_distribution_question = any(
                term in question.casefold()
                for term in ("spread across", "distribution", "across the field", "spread in the field")
            )
            if (
                "spot" in answer
                or "lesion" in answer
                or ("patch" in answer and not is_distribution_question)
            ):
                profile.add("spots")
            if any(term in answer for term in ("yellow", "pale", "paling", "chlorosis")):
                profile.add("yellowing")
            if any(term in answer for term in ("between the veins", "veins stay green", "interveinal")):
                profile.add("interveinal_chlorosis")
            if any(term in answer for term in ("along the leaf edges", "leaf edges", "edges or tips", "margins", "leaf margins")):
                profile.add("marginal_yellowing")
            if any(term in answer for term in ("whole leaf fairly evenly", "uniformly", "uniform yellowing", "across the whole leaf")):
                profile.add("uniform_yellowing")
            if any(term in answer for term in ("dull", "lustreless", "lusterless", "no shine")):
                profile.add("dull_leaves")
            if any(term in answer for term in ("stunted", "spindly", "thin and weak", "poor growth")):
                profile.add("stunted_growth")
            if any(term in answer for term in ("curl", "rolling", "rolled", "cupped", "crinkled")):
                profile.add("curling")
            if any(term in answer for term in ("bronze", "brown edge", "dry-brown", "scorch", "scorched")):
                profile.update({"bronzing", "marginal_scorch"})
            if "mosaic" in answer:
                profile.add("mosaic")

            # Field distribution must be inferred from the answer, not its
            # question ID (the workbook may insert/reorder general questions).
            if any(term in answer for term in (
                "separate patches", "patches in different", "groups of nearby",
                "scattered", "along a row", "field edge",
            )):
                profile.add("patchy_field_distribution")
            if any(term in answer for term in (
                "most of the field", "throughout the field", "uniformly",
            )):
                profile.add("uniform_field_distribution")

            if any(term in answer for term in ("older leaves", "old leaves", "lower leaves", "older leaves at the bottom")):
                profile.add("older_leaves")
            if any(term in answer for term in ("young leaves", "new leaves", "upper leaves", "young leaves at the top")):
                profile.add("young_leaves")
            qtext_lower = question.casefold()
            if "which leaves show the symptoms first" in qtext_lower:
                if "older leaves" in answer or "bottom" in answer:
                    profile.add("older_leaves")
                if "young leaves" in answer or "top" in answer:
                    profile.add("young_leaves")
            if "where is the colour change strongest" in qtext_lower or "where is the color change strongest" in qtext_lower:
                if "between the veins" in answer:
                    profile.add("interveinal_chlorosis")
                elif "edges" in answer or "tips" in answer:
                    profile.add("marginal_yellowing")
                elif "whole leaf" in answer or "evenly" in answer:
                    profile.add("uniform_yellowing")
                elif "around separate spots" in answer:
                    profile.add("spot_associated_yellowing")
            if any(term in answer for term in ("around the spots", "yellow zone", "yellow halo")):
                profile.add("spot_associated_yellowing")
            if any(term in answer for term in ("dark streak", "black streak", "stem patch", "stem lesion")):
                profile.add("stem_symptoms")
            if any(term in answer for term in ("soft or watery", "soft area", "watery")):
                profile.add("soft_rot_symptoms")
            if any(term in answer for term in ("white growth", "grey growth", "gray growth", "fungal growth")):
                profile.add("fungal_growth")

            # Question context can clarify ambiguous answer labels.
            if "spread" in question.casefold() or "across the field" in question.casefold():
                if "patch" in answer or "group" in answer or "row" in answer:
                    profile.add("patchy_field_distribution")

        return profile

    def _disease_name(self, disease_id) -> str:
        disease = self.kb.diseases.get(_safe_int(disease_id, -1))
        return str(getattr(disease, "name", "") or "").casefold()

    def _diagnostic_question_priority(self, disease_id, question, general_answers=None) -> float:
        """Workbook-text-aware priority for high-value differential questions.

        These are ordering hints only. The workbook's Yes/No thresholds remain
        the only source of confirmed/rule-out decisions.
        """
        name = self._disease_name(disease_id)
        text = _get_question_text(question).casefold()
        profile = self._general_symptom_profile(general_answers)
        score = 0.0

        if "magnesium" in name:
            if (
                "interveinal" in text
                or "yellowing between the veins" in text
                or "yellowing between veins" in text
                or ("veins stay green" in text and "yellow" in text)
            ):
                score = 100.0 if ("yellowing" in profile or "interveinal_chlorosis" in profile) else 85.0
            elif any(x in text for x in ("older (lower) leaves", "older leaves", "lower leaves")) and any(x in text for x in ("yellow", "pale", "green")):
                score = 95.0 if "yellowing" in profile else 75.0
            elif any(x in text for x in ("leaf tips", "leaf edges", "edges turn brown")):
                score = 55.0 if "marginal_yellowing" in profile else 35.0
            elif "stunted" in text or "growing poorly" in text:
                score = 18.0
            elif "thick and brittle" in text or "rolling upward" in text:
                score = 8.0

        elif "nitrogen" in name:
            if "uniform_yellowing" in profile and any(x in text for x in ("uniform", "whole plant", "pale green", "yellowish")):
                score = 100.0
            elif "older_leaves" in profile and any(x in text for x in ("lower", "older")):
                score = 75.0
            elif "yellowing" in profile and any(x in text for x in ("pale", "yellow")):
                score = 55.0

        elif "potassium" in name:
            if "marginal_yellowing" in profile and any(x in text for x in ("edge", "margin", "scorch", "dry-brown")):
                score = 100.0
            elif "older_leaves" in profile and any(x in text for x in ("older", "lower", "bronze")):
                score = 65.0

        elif "phosphorus" in name:
            if "dull_leaves" in profile and any(x in text for x in ("dull", "lustreless", "lusterless")):
                score = 95.0
            elif "stunted_growth" in profile and any(x in text for x in ("stunted", "spindly", "weak")):
                score = 80.0

        elif "manganese" in name and "deficiency" in name:
            if "interveinal_chlorosis" in profile and any(x in text for x in ("young", "upper", "between the veins", "interveinal")):
                score = 95.0
            elif "young_leaves" in profile and any(x in text for x in ("young", "upper", "shoot tip")):
                score = 75.0

        return score

    def _question_profile_match(
        self,
        disease_id,
        question,
        general_answers=None,
    ):
        """Return a question-selection bonus from observed general symptoms.

        This is strictly a question-ordering signal, never diagnostic proof.
        Profiles are keyed to workbook disease IDs, while symptom extraction
        is based on question/answer text so reordered G-question IDs still work.
        """
        profile = self._general_symptom_profile(general_answers)
        text = _get_question_text(question).casefold()
        score = 0.0

        disease_name = self._disease_name(disease_id)

        # Nutrient-deficiency discrimination is based on the disease name
        # and the actual workbook question wording, not assumed Q numbering.
        if "magnesium" in disease_name:
            has_interveinal_yellowing = (
                "interveinal" in text
                or "yellowing between the veins" in text
                or "yellowing between veins" in text
                or ("veins stay green" in text and "yellow" in text)
            )
            if "yellowing" in profile and not (
                "uniform_yellowing" in profile or "marginal_yellowing" in profile
            ):
                if has_interveinal_yellowing:
                    score += 100
                if any(t in text for t in ("older (lower) leaves", "older leaves", "lower leaves")) and any(t in text for t in ("yellow", "pale", "green")):
                    score += 90
            if "interveinal_chlorosis" in profile and has_interveinal_yellowing:
                score += 100
            if "older_leaves" in profile and any(t in text for t in ("older", "lower")):
                score += 45
            if "marginal_yellowing" in profile and any(t in text for t in ("leaf tips", "leaf edges", "edges")):
                score += 35

        # Early blight (ID 9): leaf spots, target rings, yellow halos and
        # older/lower-leaf progression.
        elif disease_id == 9:
            if "spots" in profile and any(t in text for t in ("spot", "lesion", "ring", "concentric", "target")):
                score += 65
            if "spot_associated_yellowing" in profile and any(t in text for t in ("yellow zone", "yellow halo", "yellow ring", "yellow margin")):
                score += 90
            elif "spots" in profile and any(t in text for t in ("yellow zone", "yellow halo", "yellow ring")):
                score += 45
            if "older_leaves" in profile and any(t in text for t in ("older", "lower", "bottom")):
                score += 35
            if any(t in text for t in ("dry up", "drying", "stay hanging", "remain attached")) and "spots" in profile:
                score += 30

        # Potassium deficiency (ID 2): marginal scorch/browning and older-leaf
        # bronzing are the most relevant follow-up questions.
        elif disease_id == 2:
            if "marginal_scorch" in profile and any(t in text for t in (
                "scorch", "scorched", "dry-brown", "leaf edge", "leaf margin", "margins",
            )):
                score += 100
            if "bronzing" in profile and any(t in text for t in (
                "bronzed", "bronzing", "brownish-copper", "older leaves",
            )):
                score += 90
            if "older_leaves" in profile and any(t in text for t in ("older", "lower")):
                score += 30
            if "curling" in profile and any(t in text for t in ("curl", "cup", "rolled")):
                score += 35

        # Nitrogen deficiency (ID 7): uniform/older-leaf yellowing.
        elif disease_id == 7:
            if "yellowing" in profile and any(t in text for t in ("yellow", "pale", "chlorosis")):
                score += 55
            if "older_leaves" in profile and "older" in text:
                score += 30

        # Photochemical oxidant injury (ID 6): bronzing of older/upper leaf
        # surfaces and marginal damage.
        elif disease_id == 6:
            if "bronzing" in profile and any(t in text for t in ("bronzed", "bronzing", "metallic", "brownish sheen")):
                score += 90
            if "marginal_scorch" in profile and any(t in text for t in ("margin", "edge", "tip")):
                score += 35

        # Boron deficiency (ID 8): stiff/papery, pale, rolled leaves and
        # growing-tip symptoms.
        elif disease_id == 8:
            if "curling" in profile and any(t in text for t in ("rolled", "rolling", "stiff", "papery", "distorted")):
                score += 75
            if "yellowing" in profile and any(t in text for t in ("pale", "yellow", "bleached")):
                score += 35

        # Calcium deficiency (ID 11): young-leaf distortion and rosette tip.
        elif disease_id == 11:
            if "curling" in profile and any(t in text for t in ("crinkled", "curled", "distorted", "rosette")):
                score += 65
            if "young_leaves" in profile and any(t in text for t in ("young", "new", "top", "tip")):
                score += 35

        # Chemical injury (ID 10): deformation + patchy field pattern makes
        # exposure-timing and spray-pattern questions high priority.
        elif disease_id == 10:
            if "curling" in profile and any(t in text for t in ("crinkled", "wrinkled", "distorted", "twisted", "rolled")):
                score += 75
            if any(t in text for t in ("within days", "after spraying", "herbicide", "chemical application", "drift")):
                if "curling" in profile or "patchy_field_distribution" in profile:
                    score += 100
            if any(t in text for t in ("spray path", "field edge", "low spots", "distribution")):
                if "patchy_field_distribution" in profile:
                    score += 80

        # Generic matching for other workbook disease IDs. It does not
        # hard-code a diagnosis; it merely prioritizes questions whose wording
        # overlaps the field observations.
        observed_terms = set()
        for feature in profile:
            observed_terms.update({
                "spots": {"spot", "spots", "patch", "lesion"},
                "yellowing": {"yellow", "pale", "chlorosis"},
                "curling": {"curl", "rolled", "rolling", "distorted"},
                "bronzing": {"bronze", "bronzed", "brown"},
                "marginal_scorch": {"edge", "margin", "scorch", "brown"},
                "mosaic": {"mosaic"},
                "stem_symptoms": {"stem", "streak", "stem lesion"},
                "fungal_growth": {"fungal", "mould", "mold", "growth"},
            }.get(feature, set()))
        question_terms = set(re.findall(r"[a-z0-9]+", text))
        if observed_terms and question_terms.intersection(observed_terms):
            score += min(25.0, 5.0 * len(question_terms.intersection(observed_terms)))

        return min(100.0, score)

    def rank_candidate_diseases(self, candidates, general_answers=None):
        """Rank diseases from general answers without treating them as proof.

        Workbook disease-specific questions are compared with the observed
        general symptom profile. Known feature profiles (IDs 6, 7 and 9) add
        a small targeted relevance bonus; the Excel confirmation thresholds
        remain exclusively in the engine.
        """
        candidate_ids = self._valid_candidates(candidates)
        answers = general_answers or {}
        context = self._general_context(answers)
        context_tokens = _tokens(context)
        ranked = []

        for disease_id in candidate_ids:
            disease = self.kb.diseases.get(disease_id)
            if disease is None:
                continue

            question_scores = []
            relevance_scores = []
            for question in getattr(disease, "questions", []) or []:
                profile_score = self._question_profile_match(
                    disease_id, question, answers
                )
                relevance = self._relevance(question, context_tokens)
                question_scores.append(float(profile_score))
                relevance_scores.append(float(relevance))

            question_scores.sort(reverse=True)
            relevance_scores.sort(reverse=True)
            best_profile = question_scores[0] if question_scores else 0.0
            second_profile = question_scores[1] if len(question_scores) > 1 else 0.0
            best_relevance = relevance_scores[0] if relevance_scores else 0.0

            # Profile features are used only to order follow-up candidates.
            score = (0.65 * best_profile) + (0.20 * second_profile) + (0.15 * best_relevance)

            # Differential adjustments for common potato nutrient patterns.
            # These affect question order only; they never confirm or exclude.
            disease_name = str(getattr(disease, "name", "") or "").casefold()
            profile = self._general_symptom_profile(answers)
            if "magnesium" in disease_name:
                if "interveinal_chlorosis" in profile:
                    score += 35.0
                elif "uniform_yellowing" in profile:
                    score -= 30.0
                elif "marginal_yellowing" in profile:
                    score -= 10.0
            elif "nitrogen" in disease_name and "uniform_yellowing" in profile:
                score += 25.0
            elif "potassium" in disease_name and "marginal_yellowing" in profile:
                score += 30.0
            elif "phosphorus" in disease_name:
                if "dull_leaves" in profile:
                    score += 30.0
                if "stunted_growth" in profile:
                    score += 15.0

            ranked.append({
                "disease_id": disease_id,
                "disease_name": getattr(disease, "name", str(disease_id)),
                "score": round(score, 3),
                "profile_score": round(best_profile, 3),
                "relevance_score": round(best_relevance, 3),
            })

        ranked.sort(key=lambda item: (-item["score"], item["disease_id"]))
        return ranked

    # -----------------------------------------------------------------
    # CANDIDATE HANDLING
    # -----------------------------------------------------------------

    def _valid_candidates(self, candidates) -> List[int]:
        """Return valid, unique candidate IDs."""
        valid = set()

        for value in candidates or []:
            disease_id = _safe_int(value, default=-1)

            if disease_id in self.kb.diseases:
                valid.add(disease_id)

        return sorted(valid)

    def _candidate_diseases(self, candidates):
        """Return disease objects for valid candidate IDs."""
        return [
            self.kb.diseases[disease_id]
            for disease_id in self._valid_candidates(candidates)
        ]

    # -----------------------------------------------------------------
    # ANSWER AND QUESTION HISTORY
    # -----------------------------------------------------------------

    def _general_context(
        self,
        general_answers: Optional[Dict],
    ) -> str:
        """Build symptom context while excluding negative/neutral answers."""
        general_answers = general_answers or {}
        question_lookup = {
            str(question.qid).strip().upper(): str(question.text or "")
            for question in getattr(self.kb, "general_questions", []) or []
        }
        context_parts = []
        for question_id, answer in general_answers.items():
            normalized_answer = _normalize_answer(answer)
            if normalized_answer in NEUTRAL_ANSWERS or normalized_answer in NO_ANSWERS:
                continue
            if re.match(
                r"^(no|none|not present|no visible|no clear|without|absent)\b",
                normalized_answer,
            ):
                continue
            question_text = question_lookup.get(str(question_id).strip().upper(), "")
            qtext = question_text.casefold()
            # Do not let "separate patches" describing FIELD DISTRIBUTION
            # masquerade as leaf lesions in the text-overlap scorer.
            if any(term in qtext for term in (
                "spread across", "distribution", "across the field", "spread in the field"
            )):
                if any(term in normalized_answer for term in ("separate patches", "groups of nearby", "scattered")):
                    context_parts.append("scattered field distribution")
                elif "along a row" in normalized_answer:
                    context_parts.append("row field distribution")
                elif any(term in normalized_answer for term in ("most of the field", "throughout the field")):
                    context_parts.append("widespread field distribution")
                else:
                    context_parts.append(f"field distribution {answer}")
            else:
                # For symptom descriptions, the answer itself is the observation.
                context_parts.append(f"{question_text} {answer}".strip())
        return " ".join(context_parts)

    def _answered_general_ids(
        self,
        general_answers: Optional[Dict],
    ) -> Set[str]:
        """Return general question IDs that have already been answered."""
        return {
            str(question_id).casefold()
            for question_id in (general_answers or {}).keys()
        }

    def _collect_asked_ids(
        self,
        states: Optional[Dict],
        answered_question_ids=None,
    ) -> Set[str]:
        """Collect previously asked disease-specific question IDs."""
        asked = {
            str(value).casefold()
            for value in (answered_question_ids or [])
        }

        for state in (states or {}).values():

            if not isinstance(state, dict):
                continue

            for question_id in state.get("asked", []) or []:
                asked.add(str(question_id).casefold())

            for question_id in state.get(
                "answered_question_ids",
                [],
            ) or []:
                asked.add(str(question_id).casefold())

        return asked

    def _collect_asked_texts(
        self,
        states: Optional[Dict],
        answered_question_texts=None,
    ) -> Set[str]:
        """Collect previously asked question texts."""
        asked_texts = {
            _normalized_text(text)
            for text in (answered_question_texts or [])
            if _normalized_text(text)
        }

        for disease_id, state in (states or {}).items():

            if not isinstance(state, dict):
                continue

            # Explicit question text history, when the engine stores it.
            for text in state.get("asked_texts", []) or []:
                normalized = _normalized_text(text)

                if normalized:
                    asked_texts.add(normalized)

            # Recover text from IDs recorded in this disease's state.
            try:
                did = int(disease_id)
            except (TypeError, ValueError):
                continue

            disease = self.kb.diseases.get(did)

            if disease is None:
                continue

            asked_ids = {
                str(qid).casefold()
                for qid in state.get("asked", []) or []
            }

            for question in disease.questions:
                if question.qid.casefold() in asked_ids:
                    normalized = _normalized_text(question.text)

                    if normalized:
                        asked_texts.add(normalized)

        return asked_texts

    # -----------------------------------------------------------------
    # QUESTION RELEVANCE
    # -----------------------------------------------------------------

    def _relevance(
        self,
        question,
        context_tokens: Set[str],
    ) -> float:
        """
        Calculate overlap between question and farmer observations.

        Returns a score between 0 and 100.
        """
        question_tokens = _tokens(
            _get_question_text(question)
        )

        if not context_tokens or not question_tokens:
            return 0.0

        overlap = question_tokens.intersection(
            context_tokens
        )

        return min(
            100.0,
            100.0 * len(overlap) / max(1, len(question_tokens)),
        )

    def _feature_coverage(
        self,
        feature: str,
        candidates: Sequence[int],
    ) -> float:
        """
        Estimate how widely a feature is represented across candidates.

        A feature appearing in some but not all candidates can be
        useful for distinguishing the remaining possibilities.
        """
        diseases = self._candidate_diseases(candidates)

        if not diseases:
            return 0.0

        matching = 0

        for disease in diseases:

            disease_features = {
                _feature_tag(question)
                for question in disease.questions
            }

            if feature in disease_features:
                matching += 1

        coverage = matching / len(diseases)

        # Highest score when the feature is neither universal
        # nor absent from the candidate group.
        return 100.0 * (1.0 - abs(coverage - 0.5) * 2.0)

    def _question_distinctiveness(
        self,
        question,
        disease_id: int,
        candidates: Sequence[int],
    ) -> float:
        """
        Estimate how much a question differs from other candidates'
        disease-specific question content.

        A question receives more credit when its symptom concepts
        are not repeated across every candidate.
        """
        question_tokens = _tokens(
            _get_question_text(question)
        )

        if not question_tokens:
            return 0.0

        other_diseases = [
            disease
            for disease in self._candidate_diseases(candidates)
            if disease.id != disease_id
        ]

        if not other_diseases:
            return 50.0

        similarities = []

        for disease in other_diseases:

            other_tokens = set()

            for other_question in disease.questions:
                other_tokens.update(
                    _tokens(other_question.text)
                )

            if not other_tokens:
                similarities.append(0.0)
                continue

            intersection = question_tokens.intersection(
                other_tokens
            )

            union = question_tokens.union(other_tokens)

            similarity = (
                len(intersection) / len(union)
                if union
                else 0.0
            )

            similarities.append(similarity)

        average_similarity = (
            sum(similarities) / len(similarities)
            if similarities
            else 0.0
        )

        return max(
            0.0,
            min(100.0, 100.0 * (1.0 - average_similarity)),
        )

    # -----------------------------------------------------------------
    # EVIDENCE SCORING
    # -----------------------------------------------------------------

    def _evidence_score(
        self,
        state: Optional[Dict],
        prior: Optional[float],
    ) -> float:
        """
        Calculate a small evidence-context score.

        Neutral answers do not add or subtract evidence.

        Image prior contributes only a small supporting amount.
        """
        state = state or {}

        yes = max(0, _safe_int(state.get("yes", 0)))
        no = max(0, _safe_int(state.get("no", 0)))

        # Neutral answers are deliberately excluded.
        image_hint = max(
            0.0,
            min(1.0, _safe_float(prior, 0.0)),
        ) * 0.5

        return yes - (0.5 * no) + image_hint

    # -----------------------------------------------------------------
    # GENERAL QUESTION RANKING
    # -----------------------------------------------------------------

    def _general_question_is_relevant(
        self,
        question,
        selected_parts: Sequence[str],
    ) -> bool:
        """Match a question to selected parts, including useful part aliases."""
        selected = {
            str(part).strip().casefold()
            for part in (selected_parts or [])
        }
        if not selected:
            return False

        if "not sure" in selected or "whole plant" in selected:
            return True

        question_part = str(
            getattr(question, "plant_part", "")
        ).strip().casefold()

        aliases = {
            "stem base": {"stems", "stem base"},
            "plant distribution": {
                "leaves", "stems", "roots", "tubers",
                "whole plant", "plant distribution",
            },
            "whole plant": {
                "leaves", "stems", "roots", "tubers", "whole plant",
            },
        }
        if question_part in aliases:
            return bool(selected.intersection(aliases[question_part]))

        return question_part in selected

    def rank_general_questions(
        self,
        selected_parts,
        candidates,
        general_answers=None,
        answered_question_ids=None,
    ) -> List[Dict]:
        """Rank workbook general questions while deliberately balancing selected parts.

        Every selected part remains eligible. When multiple parts are selected,
        the first two questions are encouraged to cover different parts where
        the workbook has relevant questions. If one part has no eligible question,
        the selector falls back to the remaining useful questions.
        """
        general_answers = general_answers or {}
        answered = self._answered_general_ids(general_answers)
        answered.update(str(q).casefold() for q in (answered_question_ids or []))
        candidate_ids = self._valid_candidates(candidates)
        if not candidate_ids:
            return []

        selected = {_normalize_part(p) for p in (selected_parts or [])}
        if not selected or "whole plant" in selected:
            selected = {"leaves", "stems", "roots", "tubers", "whole plant"}

        # Track which selected plant parts have already received a general question.
        covered = set()
        q_lookup = {str(q.qid): q for q in getattr(self.kb, "general_questions", [])}
        for qid in answered:
            q = q_lookup.get(qid.upper()) or q_lookup.get(qid)
            if q:
                qp = _normalize_part(getattr(q, "plant_part", ""))
                if qp == "stems" and "stem base" in str(getattr(q, "plant_part", "")).casefold():
                    qp = "stems"
                covered.add(qp)

        context_tokens = _tokens(self._general_context(general_answers))
        ranked = []
        for question in getattr(self.kb, "general_questions", []):
            qid = str(question.qid)
            if qid.casefold() in answered:
                continue

            # G10 asks for the overall plant condition using options that
            # repeat the entry-stage wilting and growth questions. Avoid
            # spending a farmer question on information already collected.
            if qid.strip().upper() == "G10":
                continue
            qpart_raw = str(getattr(question, "plant_part", "") or "")
            qpart = _normalize_part(qpart_raw)
            aliases = {
                "stem base": "stems",
                "plant distribution": "whole plant",
            }
            qpart = aliases.get(qpart_raw.strip().casefold(), qpart)

            # A broad whole-plant question is eligible for any selected part.
            if qpart != "whole plant" and qpart not in selected:
                continue
            if qpart == "whole plant" and not selected:
                continue

            relevance = self._relevance(question, context_tokens)
            priority = max(1, min(5, _safe_int(getattr(question, "priority", 1), 1)))
            feature = str(getattr(question, "feature_tag", "") or "general_symptom").strip().casefold()
            feature_score = self._feature_coverage(feature, candidate_ids)
            feature_weight = float(
                getattr(config, "GENERAL_QUESTION_FEATURE_WEIGHTS", {}).get(feature.upper(), 1.0)
            )

            # Strongly prefer a not-yet-covered selected part, preventing two
            # stem questions from consuming the entire general-question budget
            # when leaves and stems were both selected.
            uncovered_bonus = 0.30 if qpart in selected and qpart not in covered else 0.0
            already_covered_penalty = 0.12 if qpart in covered else 0.0
            # Workbook priority 1 is highest; larger numbers are lower priority.
            priority_component = (6.0 - priority) / 5.0
            coverage_component = feature_score / 100.0
            relevance_component = max(relevance, 20.0) / 100.0
            # Ask the most discriminating general question for the observed
            # symptom. For yellowing, G06 (vein/edge/uniform pattern) is much
            # more useful than repeating field-distribution questions.
            symptom_profile = self._general_symptom_profile(general_answers)
            qtext = _get_question_text(question).casefold()
            tag_upper = feature.upper()
            diagnostic_bonus = 0.0
            if "yellowing" in symptom_profile:
                if tag_upper == "YELLOWING_PATTERN" or "where is the colour change strongest" in qtext or "where is the color change strongest" in qtext:
                    diagnostic_bonus += 0.75
                elif tag_upper == "LEAF_AGE_DISTRIBUTION" or "which leaves show the symptoms first" in qtext:
                    diagnostic_bonus += 0.28
                elif tag_upper in {"SYMPTOM_DISTRIBUTION", "FIELD_SYMPTOM_DISTRIBUTION"}:
                    diagnostic_bonus -= 0.12
            if "spots" in symptom_profile:
                if tag_upper == "VISIBLE_LESIONS":
                    diagnostic_bonus += 0.60
                if tag_upper == "VISIBLE_FUNGAL_GROWTH":
                    diagnostic_bonus += 0.20
            if qpart == "stems" and "stems" in selected:
                diagnostic_bonus += 0.15
            if qpart == "roots" and "roots" in selected:
                diagnostic_bonus += 0.15
            if qpart == "tubers" and "tubers" in selected:
                diagnostic_bonus += 0.15

            score = (
                0.50 * priority_component
                + 0.20 * coverage_component
                + 0.15 * relevance_component
                + 0.10 * min(feature_weight, 1.5) / 1.5
                + uncovered_bonus
                - already_covered_penalty
                + diagnostic_bonus
            )
            ranked.append({
                "question_id": qid, "qid": qid,
                "question": question.text, "text": question.text,
                "plant_part": qpart_raw, "normalized_plant_part": qpart,
                "answer_options": list(question.options),
                "feature_tag": feature, "priority": priority,
                "score": round(max(0.0, score), 4),
                "relevance": round(relevance, 3),
                "part_coverage_bonus": round(uncovered_bonus, 3),
                "question_type": "general",
            })

        ranked.sort(key=lambda x: (-x["score"], -x["priority"], x["question_id"]))
        return ranked

    def select_next_general_question(
        self,
        selected_parts,
        candidates,
        general_answers=None,
        answered_question_ids=None,
    ) -> Optional[Dict]:
        """Return the highest-ranked eligible general question."""
        ranked = self.rank_general_questions(
            selected_parts=selected_parts,
            candidates=candidates,
            general_answers=general_answers,
            answered_question_ids=answered_question_ids,
        )

        return ranked[0] if ranked else None

    # -----------------------------------------------------------------
    # DISEASE-SPECIFIC QUESTION RANKING
    # -----------------------------------------------------------------

    def rank_questions(
        self,
        candidates,
        states,
        general_answers=None,
        prior=None,
        answered_question_ids=None,
        answered_question_texts=None,
        selected_parts=None,
    ) -> List[Dict]:
        """Rank disease-specific workbook questions using evidence and plant-part weights.

        Plant-part weights change ordering only. They do not remove a disease,
        ignore a selected plant part, alter workbook confirmation thresholds,
        or treat a question score as disease probability.
        """
        candidate_ids = self._valid_candidates(candidates)
        states = states or {}
        general_answers = general_answers or {}
        prior = prior or {}
        if not candidate_ids:
            return []

        selected = {_normalize_part(p) for p in (selected_parts or [])}
        if not selected or "whole plant" in selected:
            selected = {"leaves", "stems", "roots", "tubers", "whole plant"}

        context_tokens = _tokens(self._general_context(general_answers))
        asked_ids = self._collect_asked_ids(states, answered_question_ids)
        asked_texts = self._collect_asked_texts(states, answered_question_texts)
        ranked = []

        part_weights = getattr(config, "DISEASE_QUESTION_PART_WEIGHTS", {
            "leaves": 1.25, "stems": 1.0, "roots": 1.0,
            "tubers": 1.0, "whole plant": 0.9,
        })

        for disease_id in candidate_ids:
            disease = self.kb.diseases.get(disease_id)
            if disease is None:
                continue
            state = states.get(disease_id, states.get(str(disease_id), {}))
            if not isinstance(state, dict):
                state = {}
            if state.get("confirmed") or state.get("ruled_out") or state.get("stalled"):
                continue

            disease_asked = {str(q).casefold() for q in state.get("asked", []) or []}
            disease_parts = {_normalize_part(p) for p in (getattr(disease, "parts", []) or [])}
            disease_parts = {p for p in disease_parts if p != "whole plant"}

            for question in disease.questions:
                qid = str(question.qid)
                qtext = str(question.text).strip()
                norm_id = qid.casefold()
                norm_text = _normalized_text(qtext)
                if not qtext or norm_id in asked_ids or norm_id in disease_asked:
                    continue
                if norm_text and norm_text in asked_texts:
                    continue

                qpart = _question_part(question)
                # When a disease is mapped to a single dominant plant part in
                # the workbook, an unqualified disease question inherits that
                # part (e.g. "Is the yellowing between veins?" for a leaf-only
                # Magnesium record). Multi-part diseases remain unqualified.
                if qpart == "whole plant" and len(disease_parts) == 1:
                    qpart = next(iter(disease_parts))
                # Do not exclude a question merely because part inference is uncertain.
                # If the farmer selected specific parts, prefer questions matching
                # those parts and keep broad questions available as tie-breakers.
                if qpart != "whole plant" and qpart not in selected:
                    continue

                feature = _feature_tag(question)
                relevance = self._relevance(question, context_tokens)
                profile_match = self._question_profile_match(
                    disease_id=disease_id, question=question,
                    general_answers=general_answers,
                )
                diagnostic_priority = self._diagnostic_question_priority(
                    disease_id=disease_id,
                    question=question,
                    general_answers=general_answers,
                )
                distinctiveness = self._question_distinctiveness(
                    question=question, disease_id=disease_id,
                    candidates=candidate_ids,
                )
                feature_coverage = self._feature_coverage(feature, candidate_ids)
                number = max(1, _safe_int(getattr(question, "number", 1), 1))
                order_score = max(0.0, 30.0 - ((number - 1) * 3.0))

                asked_features = {
                    _feature_tag(q) for q in disease.questions
                    if str(q.qid).casefold() in disease_asked
                }
                novelty = 100.0 if feature not in asked_features else 15.0
                disease_evidence = self._evidence_score(
                    state, prior.get(disease_id, prior.get(str(disease_id), 0.0))
                )
                # Positive disease-specific evidence keeps the next question
                # focused on that candidate so its defining symptoms are
                # investigated before switching to unrelated diseases.
                evidence_adjustment = max(
                    0.0, min(100.0, 50.0 + disease_evidence * 5.0)
                )
                positive_followup_bonus = (
                    min(35.0, 20.0 + 5.0 * max(0, _safe_int(state.get("yes", 0))))
                    if _safe_int(state.get("yes", 0)) > 0 else 0.0
                )

                # Part match is a ranking weight, not a hard disease filter.
                part_weight = float(part_weights.get(qpart, 0.9))
                if disease_parts and qpart in disease_parts:
                    part_weight *= 1.10
                if qpart not in selected and qpart != "whole plant":
                    part_weight *= 0.50

                base_score = (
                    0.12 * relevance
                    + 0.13 * novelty
                    + 0.12 * distinctiveness
                    + 0.08 * feature_coverage
                    + 0.06 * order_score
                    + 0.06 * evidence_adjustment
                    + 0.28 * profile_match
                    + 0.15 * min(100.0, part_weight * 60.0)
                    + 0.40 * diagnostic_priority
                    + positive_followup_bonus
                )
                # Exposure timing (D10_Q3) is more discriminative than
                # general visual distortion or field pattern alone.
                if disease_id == 10 and number == 3:
                    base_score = min(100.0, base_score + 8.0)

                ranked.append({
                    "disease_id": disease_id,
                    "disease_name": disease.name,
                    "question_id": qid, "qid": qid,
                    "question": qtext, "text": qtext,
                    "question_number": number,
                    "feature_tag": feature,
                    "plant_part": qpart,
                    "part_weight": round(part_weight, 3),
                    "profile_match": round(profile_match, 3),
                    "diagnostic_priority": round(diagnostic_priority, 3),
                    "score": round(base_score, 3),
                    "relevance": round(relevance, 3),
                    "novelty": round(novelty, 3),
                    "distinctiveness": round(distinctiveness, 3),
                    "feature_coverage": round(feature_coverage, 3),
                    "question_type": "disease",
                })

        ranked.sort(key=lambda x: (
            -x["score"], -x["part_weight"], x["disease_id"], x["question_number"]
        ))
        return ranked

    def select_next_question(
        self,
        candidates,
        states,
        general_answers=None,
        prior=None,
        answered_question_ids=None,
        answered_question_texts=None,
        selected_parts=None,
    ):
        """Return the highest-ranked unanswered disease-specific question."""
        ranked = self.rank_questions(
            candidates=candidates,
            states=states,
            general_answers=general_answers,
            prior=prior,
            answered_question_ids=answered_question_ids,
            answered_question_texts=answered_question_texts,
            selected_parts=selected_parts,
        )
        return ranked[0] if ranked else None

    def get_question_pool_summary(
        self,
        candidates,
        states,
        general_answers=None,
        prior=None,
        selected_parts=None,
    ) -> dict:
        """
        Return a summary of eligible questions for debugging
        and engine integration.
        """
        general_answers = general_answers or {}

        disease_questions = self.rank_questions(
            candidates=candidates,
            states=states,
            general_answers=general_answers,
            prior=prior,
            selected_parts=selected_parts,
        )

        return {
            "candidate_ids": self._valid_candidates(candidates),
            "candidate_count": len(
                self._valid_candidates(candidates)
            ),
            "remaining_disease_questions": len(
                disease_questions
            ),
            "next_disease_question": (
                disease_questions[0]
                if disease_questions
                else None
            ),
        }
