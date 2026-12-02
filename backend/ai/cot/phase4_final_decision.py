"""
Phase 04 Final Decision Layer

Uses Phase 03 narrowed candidates and Phase 02 structured observations
to produce the final potato disease diagnosis output.

Behavior:
- Preferred path:
    Constrained LLM decision using the Groq model configured through
    GROQ_MODEL.

- Safe fallback:
    Deterministic top-score chooser when:
        * GROQ_API_KEY is unavailable
        * Groq request fails
        * LLM returns invalid JSON
        * LLM returns an invalid candidate
        * Any parsing or validation error occurs

Supported model configuration example:

    GROQ_MODEL=openai/gpt-oss-20b

Optional reasoning configuration:

    GPT_OSS_REASONING_EFFORT=low
"""

from __future__ import annotations

import json
import os

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv


# ============================================================
# LOAD ENVIRONMENT VARIABLES
# ============================================================

load_dotenv()


# ============================================================
# MODEL CONFIGURATION
# ============================================================

DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"

GROQ_MODEL = os.getenv(
    "GROQ_MODEL",
    DEFAULT_GROQ_MODEL,
)

GPT_OSS_REASONING_EFFORT = os.getenv(
    "GPT_OSS_REASONING_EFFORT",
    "low",
)


# ============================================================
# TIME HELPER
# ============================================================

def _now_iso() -> str:
    """
    Return the current UTC time in ISO format.
    """

    return datetime.now(timezone.utc).isoformat()


# ============================================================
# CONFIDENCE CALCULATION
# ============================================================

def _compute_confidence(
    top_score: float,
    second_score: float,
    answered_factors: int,
) -> float:
    """
    Compute deterministic confidence based on:

    1. Score separation between top candidates
    2. Number of answered diagnostic factors
    """

    spread = max(
        0.0,
        float(top_score) - float(second_score),
    )

    factor_bonus = min(
        0.2,
        0.02 * max(0, answered_factors),
    )

    # Convert candidate score separation into a confidence component.
    spread_component = min(
        0.75,
        spread * 3.0,
    )

    confidence = (
        0.2
        + spread_component
        + factor_bonus
    )

    return round(
        min(
            0.97,
            max(0.05, confidence),
        ),
        3,
    )


# ============================================================
# MISSING EVIDENCE INFERENCE
# ============================================================

def _infer_missing_evidence(
    state: Dict[str, Any],
    ranked: List[Dict[str, Any]],
) -> List[str]:
    """
    Identify missing or low-specificity evidence.

    This information is used by both:
        - deterministic fallback
        - LLM decision validation context
    """

    answers = state.get(
        "answers",
        {},
    )

    missing: List[str] = []

    diagnostic_factors = [
        "stems",
        "leaves",
        "tubers",
        "roots",
    ]

    for factor in diagnostic_factors:

        ans = answers.get(factor)

        if not ans:

            missing.append(
                f"No answer recorded for factor: {factor}"
            )

            continue

        mode = ans.get(
            "answer_mode",
        )

        tokens = ans.get(
            "normalized_tokens",
            [],
        )

        if (
            mode == "unknown"
            or (
                mode in {
                    "free_text",
                    "yes",
                    "no",
                }
                and not tokens
            )
        ):

            missing.append(
                f"Low-specificity evidence for factor: {factor}"
            )

    # Check whether top candidates are too close.

    if ranked and len(ranked) > 1:

        top_score = ranked[0].get(
            "score",
            0.0,
        )

        second_score = ranked[1].get(
            "score",
            0.0,
        )

        if (
            float(top_score)
            - float(second_score)
        ) < 0.08:

            missing.append(
                "Top candidate separation is low; "
                "more discriminative symptom detail is needed."
            )

    return missing[:5]


# ============================================================
# DETERMINISTIC FALLBACK
# ============================================================

def _deterministic_decision(
    state: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Safe deterministic fallback.

    This function ensures the diagnosis pipeline continues
    even if the Groq API or LLM fails.
    """

    phase3 = state.get(
        "phase3",
        {},
    )

    active = phase3.get(
        "active_candidates",
        [],
    )

    ranked = phase3.get(
        "ranked_candidates",
        [],
    )

    # --------------------------------------------------------
    # No candidates available
    # --------------------------------------------------------

    if not active:

        return {

            "method": "deterministic_fallback",

            "selected_disease_id": None,

            "selected_disease_name": None,

            "confidence": 0.0,

            "alternate_candidates": [],

            "rationale": (
                "No active candidates available "
                "from Phase 03."
            ),

            "missing_evidence": [

                "Insufficient normalized evidence "
                "to shortlist diseases."

            ],

            "created_at": _now_iso(),
        }

    # --------------------------------------------------------
    # Select highest scoring candidate
    # --------------------------------------------------------

    selected = active[0]

    top_score = float(
        selected.get(
            "score",
            0.0,
        )
    )

    second_score = (

        float(
            active[1].get(
                "score",
                0.0,
            )
        )

        if len(active) > 1

        else top_score

    )

    answered_factors = int(

        phase3.get(
            "answered_factors",
            0,
        )

    )

    rationale = (

        "Selected the highest-scoring candidate "

        "from the deterministic Phase 03 ranking. "

        "LLM-constrained reasoning was unavailable "

        "or did not produce a valid structured decision."

    )

    # --------------------------------------------------------
    # Alternate candidates
    # --------------------------------------------------------

    alternate_candidates = []

    for candidate in active[1:3]:

        alternate_candidates.append(

            {

                "disease_id": candidate.get(
                    "disease_id"
                ),

                "disease_name": candidate.get(
                    "disease_name"
                ),

                "score": candidate.get(
                    "score"
                ),

            }

        )

    return {

        "method": "deterministic_fallback",

        "selected_disease_id": selected.get(
            "disease_id"
        ),

        "selected_disease_name": selected.get(
            "disease_name"
        ),

        "confidence": _compute_confidence(

            top_score,

            second_score,

            answered_factors,

        ),

        "alternate_candidates": alternate_candidates,

        "rationale": rationale,

        "missing_evidence": _infer_missing_evidence(

            state,

            ranked,

        ),

        "created_at": _now_iso(),

    }


# ============================================================
# BUILD LLM PROMPT
# ============================================================

def _build_llm_prompt(
    state: Dict[str, Any],
) -> str:
    """
    Build a constrained prompt for the final diagnosis model.

    IMPORTANT:
    The model is never allowed to invent diseases.

    It can select ONLY from:

        active_candidates
    """

    phase3 = state.get(
        "phase3",
        {},
    )

    active = phase3.get(
        "active_candidates",
        [],
    )

    answers = state.get(
        "answers",
        {},
    )

    ordered_answers: List[Dict[str, Any]] = []

    factor_order = [

        "general_appearance",

        "wilting",

        "growth_habit",

        "stems",

        "leaves",

        "tubers",

        "roots",

        "period",

    ]

    # --------------------------------------------------------
    # Collect observations
    # --------------------------------------------------------

    for factor in factor_order:

        answer = answers.get(
            factor,
        )

        if not answer:

            continue

        ordered_answers.append(

            {

                "factor": factor,

                "raw_answer": answer.get(
                    "raw_answer"
                ),

                "normalized_tokens": answer.get(
                    "normalized_tokens",
                    [],
                ),

                "answer_mode": answer.get(
                    "answer_mode"
                ),

                "confidence": answer.get(
                    "confidence"
                ),

            }

        )

    # --------------------------------------------------------
    # Build structured payload
    # --------------------------------------------------------

    payload = {

        "active_candidates": active,

        "observations": ordered_answers,

        "instructions": [

            (
                "Choose exactly one disease only "
                "from active_candidates."
            ),

            (
                "The selected_disease_id MUST exactly match "
                "an ID from active_candidates."
            ),

            (
                "The selected_disease_name MUST exactly match "
                "the disease name associated with that candidate."
            ),

            (
                "Do not invent diseases, symptoms, IDs, "
                "or evidence."
            ),

            (
                "Use observations and candidate scores together."
            ),

            (
                "Confidence must be a numeric value "
                "between 0 and 1."
            ),

            (
                "If evidence is insufficient, choose the most "
                "supported active candidate but explain the "
                "uncertainty in missing_evidence."
            ),

            (
                "alternate_candidates must contain only candidates "
                "from active_candidates."
            ),

            (
                "Return valid JSON only."
            ),

            (
                "Do not include markdown."
            ),

            (
                "Do not include explanations outside JSON."
            ),

        ],

        "required_output_keys": [

            "selected_disease_id",

            "selected_disease_name",

            "confidence",

            "alternate_candidates",

            "rationale",

            "missing_evidence",

        ],

    }

    return (

        "You are an expert potato disease diagnosis "

        "reasoning system.\n\n"

        "Your task is to select the final diagnosis strictly "

        "from the provided active candidates.\n\n"

        "You MUST follow every instruction exactly.\n\n"

        "DATA:\n"

        f"{json.dumps(payload, ensure_ascii=False, indent=2)}"

        "\n\n"

        "OUTPUT FORMAT:\n"

        "{\n"

        '  "selected_disease_id": "string or null",\n'

        '  "selected_disease_name": "string or null",\n'

        '  "confidence": 0.0,\n'

        '  "alternate_candidates": [],\n'

        '  "rationale": "string",\n'

        '  "missing_evidence": []\n'

        "}\n\n"

        "Return ONLY the JSON object."

    )


# ============================================================
# EXTRACT JSON
# ============================================================

def _extract_json(
    text: str,
) -> Optional[Dict[str, Any]]:
    """
    Extract JSON safely from the LLM response.

    Handles:
        1. Pure JSON
        2. JSON wrapped in markdown
        3. Additional accidental text
    """

    if not text:

        return None

    text = text.strip()

    # --------------------------------------------------------
    # Attempt direct parsing
    # --------------------------------------------------------

    try:

        parsed = json.loads(text)

        if isinstance(parsed, dict):

            return parsed

    except Exception:

        pass

    # --------------------------------------------------------
    # Extract first JSON object
    # --------------------------------------------------------

    start = text.find("{")

    end = text.rfind("}")

    if (

        start == -1

        or end == -1

        or end <= start

    ):

        return None

    json_text = text[start : end + 1]

    try:

        parsed = json.loads(json_text)

        if isinstance(parsed, dict):

            return parsed

    except Exception:

        return None

    return None


# ============================================================
# VALIDATE LLM OUTPUT
# ============================================================

def _validate_llm_decision(
    parsed: Dict[str, Any],
    state: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """
    Validate the LLM response before allowing it into the
    diagnosis pipeline.

    This is critical because the LLM must never:
        - invent disease IDs
        - invent disease names
        - select candidates outside Phase 03
    """

    if not isinstance(

        parsed,

        dict,

    ):

        return None

    # --------------------------------------------------------
    # Required keys
    # --------------------------------------------------------

    required_keys = {

        "selected_disease_id",

        "selected_disease_name",

        "confidence",

        "alternate_candidates",

        "rationale",

        "missing_evidence",

    }

    if not required_keys.issubset(

        parsed.keys()

    ):

        return None

    # --------------------------------------------------------
    # Get valid Phase 03 candidates
    # --------------------------------------------------------

    phase3 = state.get(

        "phase3",

        {},

    )

    active_candidates = phase3.get(

        "active_candidates",

        [],

    )

    if not active_candidates:

        return None

    candidate_map = {

        candidate.get("disease_id"): candidate

        for candidate in active_candidates

        if candidate.get("disease_id")

    }

    selected_id = parsed.get(

        "selected_disease_id"

    )

    selected_name = parsed.get(

        "selected_disease_name"

    )

    # --------------------------------------------------------
    # Validate selected ID
    # --------------------------------------------------------

    if selected_id not in candidate_map:

        return None

    expected_name = candidate_map[selected_id].get(

        "disease_name"

    )

    # --------------------------------------------------------
    # Force correct disease name
    #
    # Even if the model slightly changes formatting,
    # Phase 03 remains the source of truth.
    # --------------------------------------------------------

    if expected_name:

        parsed[

            "selected_disease_name"

        ] = expected_name

    elif selected_name:

        parsed[

            "selected_disease_name"

        ] = selected_name

    # --------------------------------------------------------
    # Validate confidence
    # --------------------------------------------------------

    try:

        confidence = float(

            parsed.get(

                "confidence",

                0.0,

            )

        )

    except (

        TypeError,

        ValueError,

    ):

        confidence = 0.0

    parsed[

        "confidence"

    ] = round(

        min(

            0.99,

            max(

                0.01,

                confidence,

            ),

        ),

        3,

    )

    # --------------------------------------------------------
    # Validate alternate candidates
    # --------------------------------------------------------

    alternates = parsed.get(

        "alternate_candidates",

        [],

    )

    if not isinstance(

        alternates,

        list,

    ):

        alternates = []

    validated_alternates = []

    seen_ids = {

        selected_id,

    }

    for alternate in alternates:

        if not isinstance(

            alternate,

            dict,

        ):

            continue

        alternate_id = alternate.get(

            "disease_id"

        )

        if (

            alternate_id not in candidate_map

            or alternate_id in seen_ids

        ):

            continue

        seen_ids.add(

            alternate_id

        )

        candidate = candidate_map[

            alternate_id

        ]

        validated_alternates.append(

            {

                "disease_id": alternate_id,

                "disease_name": candidate.get(

                    "disease_name"

                ),

                "score": candidate.get(

                    "score"

                ),

            }

        )

        if len(

            validated_alternates

        ) >= 2:

            break

    # --------------------------------------------------------
    # If model gave no valid alternates,
    # use deterministic alternates.
    # --------------------------------------------------------

    if not validated_alternates:

        for candidate in active_candidates:

            candidate_id = candidate.get(

                "disease_id"

            )

            if (

                candidate_id

                and candidate_id != selected_id

            ):

                validated_alternates.append(

                    {

                        "disease_id": candidate_id,

                        "disease_name": candidate.get(

                            "disease_name"

                        ),

                        "score": candidate.get(

                            "score"

                        ),

                    }

                )

            if len(

                validated_alternates

            ) >= 2:

                break

    parsed[

        "alternate_candidates"

    ] = validated_alternates

    # --------------------------------------------------------
    # Validate rationale
    # --------------------------------------------------------

    rationale = parsed.get(

        "rationale",

        "",

    )

    if not isinstance(

        rationale,

        str,

    ):

        rationale = str(

            rationale

        )

    parsed[

        "rationale"

    ] = rationale.strip()

    # --------------------------------------------------------
    # Validate missing evidence
    # --------------------------------------------------------

    missing_evidence = parsed.get(

        "missing_evidence",

        [],

    )

    if not isinstance(

        missing_evidence,

        list,

    ):

        missing_evidence = []

    parsed[

        "missing_evidence"

    ] = [

        str(item)

        for item in missing_evidence

        if item is not None

    ][:5]

    # --------------------------------------------------------
    # Final metadata
    # --------------------------------------------------------

    parsed[

        "method"

    ] = "llm_constrained"

    parsed[

        "model"

    ] = GROQ_MODEL

    parsed[

        "created_at"

    ] = _now_iso()

    return parsed


# ============================================================
# LLM CONSTRAINED DECISION
# ============================================================

def _llm_constrained_decision(
    state: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """
    Run constrained LLM diagnosis using the configured Groq model.

    Current default:

        openai/gpt-oss-20b

    Any failure returns None so the caller can safely use
    deterministic fallback.
    """

    api_key = os.getenv(

        "GROQ_API_KEY"

    )

    model_name = os.getenv(

        "GROQ_MODEL",

        DEFAULT_GROQ_MODEL,

    )

    # --------------------------------------------------------
    # API key missing
    # --------------------------------------------------------

    if not api_key:

        print(

            "[Phase4] GROQ_API_KEY is missing. "

            "Using deterministic fallback."

        )

        return None

    # --------------------------------------------------------
    # Import Groq integration
    # --------------------------------------------------------

    try:

        from langchain_groq import ChatGroq

    except Exception as error:

        print(

            f"[Phase4] ChatGroq import failed: {error}"

        )

        return None

    try:

        # ----------------------------------------------------
        # Create LLM
        # ----------------------------------------------------

        llm_kwargs = {

            "model": model_name,

            "groq_api_key": api_key,

            "temperature": 0.0,

            "streaming": False,

            "max_tokens": 900,

            "timeout": 45.0,

            "max_retries": 2,

        }

        # ----------------------------------------------------
        # GPT-OSS model reasoning configuration
        # ----------------------------------------------------

        if model_name.startswith(

            "openai/gpt-oss"

        ):

            llm_kwargs[

                "reasoning_effort"

            ] = GPT_OSS_REASONING_EFFORT

            llm_kwargs[

                "reasoning_format"

            ] = "hidden"

        # ----------------------------------------------------
        # Initialize LLM
        # ----------------------------------------------------

        llm = ChatGroq(

            **llm_kwargs

        )

        # ----------------------------------------------------
        # Build prompt
        # ----------------------------------------------------

        prompt = _build_llm_prompt(

            state

        )

        # ----------------------------------------------------
        # Invoke LLM
        # ----------------------------------------------------

        response = llm.invoke(

            prompt

        )

        # ----------------------------------------------------
        # Extract response content
        # ----------------------------------------------------

        text = (

            response.content

            or ""

        )

        if not isinstance(

            text,

            str,

        ):

            text = str(

                text

            )

        text = text.strip()

        if not text:

            print(

                "[Phase4] Model returned empty response."

            )

            return None

        # ----------------------------------------------------
        # Extract JSON
        # ----------------------------------------------------

        parsed = _extract_json(

            text

        )

        if parsed is None:

            print(

                "[Phase4] Failed to parse JSON "

                "from LLM response."

            )

            return None

        # ----------------------------------------------------
        # Validate model decision
        # ----------------------------------------------------

        validated = _validate_llm_decision(

            parsed,

            state,

        )

        if validated is None:

            print(

                "[Phase4] LLM decision failed validation. "

                "Using deterministic fallback."

            )

            return None

        return validated

    except Exception as error:

        print()

        print(

            "=" * 70

        )

        print(

            "[Phase4 Groq Error]"

        )

        print(

            "=" * 70

        )

        print(

            f"Model: {model_name}"

        )

        print(

            f"Error Type: {type(error).__name__}"

        )

        print(

            f"Error Message: {error}"

        )

        print(

            "=" * 70

        )

        print()

        return None


# ============================================================
# COMPUTE PHASE 4 FINAL DECISION
# ============================================================

def compute_phase4_final_decision(
    state: Dict[str, Any],
    use_llm: bool = True,
) -> Dict[str, Any]:
    """
    Compute the final diagnosis decision.

    Priority:

        1. LLM constrained decision

        2. Deterministic fallback

    The pipeline will never completely fail because of
    an LLM/API problem.
    """

    phase3 = state.get(

        "phase3",

        {},

    )

    active_candidates = phase3.get(

        "active_candidates",

        [],

    )

    # --------------------------------------------------------
    # Gate
    # --------------------------------------------------------

    if not active_candidates:

        return _deterministic_decision(

            state

        )

    # --------------------------------------------------------
    # Preferred LLM path
    # --------------------------------------------------------

    if use_llm:

        llm_result = _llm_constrained_decision(

            state

        )

        if llm_result is not None:

            return llm_result

    # --------------------------------------------------------
    # Safe fallback
    # --------------------------------------------------------

    return _deterministic_decision(

        state

    )


# ============================================================
# UPDATE STATE
# ============================================================

def update_state_with_phase4(
    state: Dict[str, Any],
    use_llm: bool = True,
) -> Dict[str, Any]:
    """
    Compute Phase 04 and store the result inside the shared state.
    """

    state[

        "phase4"

    ] = compute_phase4_final_decision(

        state,

        use_llm=use_llm,

    )

    return state