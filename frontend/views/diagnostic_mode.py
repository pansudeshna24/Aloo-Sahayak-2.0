
"""
=========================================================
Aloo Sahayak 2.0
Dynamic Potato Disease & Pest Diagnosis
=========================================================

Workflow:
1. Optional independent CNN image analysis
2. Dynamic CoT session initialization
3. Wilting and growth observations
4. Workbook-driven route selection (I-VI)
5. Workbook-provided Text Help and Picture Help
6. Affected plant parts
7. General and adaptive disease-specific questions
8. Optional Dynamic CoT image upload
9. Final Dynamic CoT result
10. CNN + CoT reconciliation

IMPORTANT:
- CNN and Dynamic CoT operate independently.
- CNN output is never sent to CoT.
- CNN does not control route selection or question generation.
- Dynamic CoT questions are controlled by the backend workbook.
- No fixed question count is assumed.
- No diagnosis is automatically selected as the winner.
- CNN softmax confidence and CoT evidence support are not
  numerically comparable.

=========================================================
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import streamlit as st

from components.cot_result_card import render_cot_result_card
from components.cnn_result_card import render_cnn_result_card
from components.reconciliation_card import render_reconciliation_card
from components.image_preview import render_image_preview
from components.followup_chat import render_followup_chat

from services.api import APIError

from services.diagnosis import (
    create_diagnosis_chat,
    analyze_cnn_image,
    analyze_crop_image,
    start_dynamic_cot_session,
    get_dynamic_cot_session,
    submit_dynamic_cot_answer,
    upload_dynamic_cot_image,
    get_dynamic_cot_result,
    delete_dynamic_cot_session,
)

from services.reconciliation import reconcile_results

from utils.constants import (
    CNN_CLASS_NAMES,
    CNN_LOW_CONFIDENCE_THRESHOLD,
)

from utils.i18n import t


# =========================================================
# SESSION KEYS
# =========================================================

KEYS = {
    "session_id": "dynamic_cot_session_id",
    "chat_id": "dynamic_cot_cnn_chat_id",
    "prompt": "dynamic_cot_current_prompt",
    "result": "dynamic_cot_final_result",
    "cnn": "dynamic_cot_cnn_result",
    "rag": "dynamic_cot_rag_explanation",
    "cnn_error": "dynamic_cot_cnn_error",
    "cot_history": "dynamic_cot_answer_history",
    "field_observation": "dynamic_cot_field_observation",
    "image_name": "dynamic_cot_image_name",
    "image_done": "dynamic_cot_image_done",
    "complete": "dynamic_cot_completed",
    "error": "dynamic_cot_error",
    "reconciliation": "dynamic_cot_reconciliation_result",
}


# =========================================================
# FARMER-FACING ROUTE LABELS
# =========================================================

# Backend route IDs remain unchanged.
# These descriptions are only for frontend display.

ROUTE_DESCRIPTIONS = {
    "I": "Stunted crop — with or without wilting",
    "II": "Stunted crop — no wilting",
    "III": "Normal growth — with wilting",
    "IV": (
        "Normal growth — no wilting, "
        "with an abnormal growth habit"
    ),
    "V": "Normal growth — symptoms on stems and leaves",
    "VI": (
        "Normal growth — symptoms only on "
        "leaves and/or tubers"
    ),
}


# =========================================================
# MULTILINGUAL UI HELPERS
# =========================================================

def _ui(key: str, default: str) -> str:
    """Translate a known interface key; fall back safely to English."""
    try:
        translated = t(key, default=default)
        return str(translated) if translated not in (None, "") else default
    except Exception:
        return default


def _dynamic_display_text(
    original_text: Any,
    translation_key: Optional[str] = None,
) -> str:
    """Translate display-only backend text when a locale key exists.

    The backend's original value is never modified. If the selected locale
    has no matching key, the original workbook/backend text is displayed.
    This function must only be used for rendering, never for submissions,
    routing, comparisons, or persistence.
    """
    original = _safe_text(original_text)
    if not original or not translation_key:
        return original
    return _ui(translation_key, original)


def _prompt_translation_key(prompt: Dict[str, Any], field: str) -> Optional[str]:
    """Build a stable locale key from an explicit workbook prompt ID."""
    meta = _get_prompt_metadata(prompt)
    prompt_id = (
        prompt.get("prompt_id")
        or prompt.get("question_id")
        or prompt.get("id")
        or meta.get("prompt_id")
        or meta.get("question_id")
    )
    if prompt_id in (None, ""):
        return None
    safe_id = "".join(
        char.lower() if char.isalnum() else "_"
        for char in str(prompt_id).strip()
    ).strip("_")
    if not safe_id:
        return None
    return f"diagnostic.dynamic.prompts.{safe_id}.{field}"


def _option_translation_key(option: Any, value: str) -> str:
    """Build a stable locale key from an explicit option translation key or value."""
    if isinstance(option, dict):
        explicit = option.get("translation_key") or option.get("i18n_key")
        if explicit:
            return str(explicit)
    safe_value = "".join(
        char.lower() if char.isalnum() else "_"
        for char in str(value).strip()
    ).strip("_")
    return f"diagnostic.options.values.{safe_value}" if safe_value else ""


# =========================================================
# GENERAL SESSION HELPERS
# =========================================================

def _get(key: str, default=None):
    return st.session_state.get(
        KEYS[key],
        default,
    )


def _set(key: str, value: Any) -> None:
    st.session_state[KEYS[key]] = value


def _clear_workflow() -> None:
    """
    Clear the active diagnostic workflow.

    The active Dynamic CoT backend session is deleted when
    possible. Saved chat history is not deleted.
    """

    old_session_id = _get("session_id")

    if old_session_id:
        try:
            delete_dynamic_cot_session(old_session_id)
        except Exception:
            # Local cleanup must still proceed if the backend
            # session has already expired or is unavailable.
            pass

    for key in KEYS.values():
        st.session_state.pop(key, None)

    # Clear only this workflow's widget state.
    widget_keys = [
        "dynamic_cot_cnn_image",
        "dynamic_cot_evidence_image",
        "dynamic_cot_route_choice",
        "dynamic_cot_multi_answer",
        "dynamic_cot_single_answer",
        "dynamic_cot_observation_input",
        "dynamic_cot_run_cnn",
    ]

    for key in widget_keys:
        st.session_state.pop(key, None)

    st.rerun()


# =========================================================
# GENERAL VALUE HELPERS
# =========================================================

def _safe_text(
    value: Any,
    fallback: str = "",
) -> str:
    if value is None:
        return fallback

    if isinstance(value, (dict, list)):
        return str(value)

    return str(value).strip()


def _format_label(value: str) -> str:
    return (
        str(value)
        .replace("_", " ")
        .replace("-", " ")
        .strip()
        .title()
    )


def _normalise_options(
    options: Any,
) -> List[Tuple[str, str]]:
    """
    Convert backend options into:

        [
            (display_label, submitted_value),
            ...
        ]

    The submitted value is preserved separately from
    its farmer-facing display label.
    """

    output = []

    if not isinstance(options, list):
        return output

    for option in options:

        if isinstance(option, dict):
            value = option.get("value") or option.get("label") or ""
            label = option.get("label") or option.get("value") or ""
            explicit_key = option.get("translation_key") or option.get("i18n_key")
        else:
            value = option
            label = option
            explicit_key = None

        value = _safe_text(value)
        label = _safe_text(label)

        if value:
            # Store only display label and original submitted value.
            # Translation lookup is performed at render time, not here.
            output.append((label or value, value))

    return output


def _get_first(
    data: Any,
    keys: Tuple[str, ...],
    default=None,
):
    if not isinstance(data, dict):
        return default

    for key in keys:
        value = data.get(key)

        if value is not None and value != "":
            return value

    return default


# =========================================================
# WORKBOOK IMAGE RESOLUTION
# =========================================================

def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _resolve_help_image(image_file: Optional[str]) -> Optional[Path]:
    """Resolve workbook image references against known project asset folders."""
    if image_file is None:
        return None

    raw_text = str(image_file).strip()
    if raw_text.casefold() in {"", "0", "none", "null", "nan", "n/a"}:
        return None

    # Workbook paths may have been authored on Windows but loaded on Linux.
    raw_text = raw_text.replace("\\", "/")
    raw = Path(raw_text)

    if raw.is_absolute() and raw.is_file():
        return raw.resolve()

    root = _project_root()
    candidates = [
        root / raw,
        root / "assets" / raw,
        root / "assets" / "help" / raw.name,
        root / "data" / "COT" / raw,
        root / "data" / "COT" / "help" / raw.name,
        root / "frontend" / "assets" / raw,
        root / "frontend" / "assets" / "help" / raw.name,
        root / "backend" / "assets" / raw,
        root / "backend" / "assets" / "help" / raw.name,
    ]

    # Avoid checking the same candidate more than once.
    seen = set()
    for candidate in candidates:
        candidate = candidate.resolve()
        if candidate in seen:
            continue
        seen.add(candidate)
        if candidate.is_file():
            return candidate

    return None

# =========================================================
# WORKBOOK HELP CONTENT
# =========================================================

def _normalise_help_payload(help_data: Any) -> Dict[str, Any]:
    """
    Accept both frontend-style help dictionaries and raw workbook-loader
    records without changing the diagnostic workflow.
    """
    if not isinstance(help_data, dict):
        return {}

    payload = dict(help_data)

    # Workbook loader schema:
    # content, image_asset_uri, image_caption, help_type, content_status.
    help_type = str(payload.get("help_type") or "").strip().casefold()
    content = payload.get("content")

    if "text" in help_type:
        payload.setdefault("text_help", content)
    elif "picture" in help_type or "image" in help_type:
        payload.setdefault("image_help", content)

    payload.setdefault(
        "image_file",
        payload.get("image_asset_uri")
        or payload.get("image_uri")
        or payload.get("asset_uri")
        or "",
    )
    payload.setdefault(
        "title",
        payload.get("image_caption")
        or payload.get("caption")
        or payload.get("help_id")
        or "Diagnostic Help",
    )

    return payload


def _render_help_item(
    help_data: Any,
    heading: str = "Help",
) -> None:
    """Display text help and picture help independently."""
    payload = _normalise_help_payload(help_data)

    if not payload:
        st.caption(_ui(
            "diagnostic.help.no_additional_help",
            "No additional help is available for this option.",
        ))
        return

    help_id = _safe_text(payload.get("help_id") or payload.get("translation_id"))
    help_key = (
        "diagnostic.dynamic.help." + "".join(
            char.lower() if char.isalnum() else "_" for char in help_id
        ).strip("_")
        if help_id else None
    )
    title = _safe_text(payload.get("title"), heading) or heading
    title = _dynamic_display_text(title, f"{help_key}.title" if help_key else None)
    text_help_original = payload.get("text_help") or payload.get("text") or payload.get("content")
    text_help = _dynamic_display_text(
        text_help_original,
        f"{help_key}.text_help" if help_key else None,
    )
    image_file = _safe_text(
        payload.get("image_file") or payload.get("image_asset_uri") or ""
    )
    image_help_original = payload.get("image_help") or payload.get("image_description") or ""
    image_help = _dynamic_display_text(
        image_help_original,
        f"{help_key}.image_help" if help_key else None,
    )
    next_original = payload.get("next")
    next_text = _dynamic_display_text(
        next_original,
        f"{help_key}.next" if help_key else None,
    )
    content_status = _safe_text(payload.get("content_status"))

    text_col, picture_col = st.columns(2)

    with text_col:
        with st.popover(
            _ui("diagnostic.help.text_help", "📖 Text Help"),
            use_container_width=True,
        ):
            st.markdown(f"### {title}")
            if text_help:
                st.write(text_help)
            else:
                st.info(_ui(
                    "diagnostic.help.no_text",
                    "No text explanation is configured for this item.",
                ))
            if next_text:
                st.caption(f"Next: {next_text}")

    with picture_col:
        with st.popover(
            _ui("diagnostic.help.picture_help", "🖼️ Picture Help"),
            use_container_width=True,
        ):
            st.markdown(f"### {title}")
            image_path = _resolve_help_image(image_file)

            if image_path:
                # Use the shared Base64 renderer here as well.
                # st.image() uses Streamlit's media-file endpoint, which
                # was producing broken-image icons for workbook help assets.
                render_image_preview(
                    image_path,
                    key=f"workbook_help_{help_id or title}",
                    caption=(
                        _safe_text(payload.get("image_caption"), title) or title
                    ),
                    show_details=False,
                )
            elif image_file:
                st.warning(
                    "The workbook references an image, but the file could not "
                    "be found in the configured project asset folders."
                )
                st.caption(f"Image reference: {image_file}")
            else:
                st.info("No picture file is configured for this help item.")

            # This descriptive text must be visible even when the image file exists.
            if image_help:
                st.write(image_help)
            if content_status:
                st.caption(f"Asset status: {content_status}")
            if next_text:
                st.caption(f"Next: {next_text}")

def _entry_help_for_prompt(prompt: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Return local observation guidance only for the two entry prompts."""
    step_name = str(
        prompt.get("step_name") or prompt.get("name") or ""
    ).strip().casefold().replace("_", " ").replace("-", " ")

    # Do not infer an entry prompt from question wording alone: adaptive
    # disease-specific questions can also mention wilting or growth.
    is_wilting_entry = step_name in {
        "wilting", "wilting condition", "wilting observation",
        "initial wilting condition",
    }
    is_growth_entry = step_name in {
        "growth", "growth condition", "crop growth",
        "growth observation", "initial growth condition",
    }

    if is_wilting_entry:
        return {
            "title": "How to observe wilting",
            "text_help": (
                "Look at the potato leaves and shoots across the plant. "
                "Wilting means leaves or shoots look limp, droop, or collapse "
                "instead of remaining firm. Check whether the plant remains "
                "wilted during cooler parts of the day and whether it recovers "
                "after watering. Compare several plants in the same area. "
                "If you cannot confidently tell, select Not sure. Wilting is "
                "an observation only; it does not identify the disease."
            ),
            "image_file": "help/wilting_condition.jpg",
            "image_help": (
                "Use the project photograph to compare a potato plant with "
                "visibly drooping or limp leaves/shoots against a healthy plant."
            ),
        }

    if is_growth_entry:
        return {
            "title": "How to compare crop growth",
            "text_help": (
                "Compare the plant with nearby potato plants of the same "
                "variety and similar planting date or growth stage. Stunted "
                "growth means the plant is noticeably shorter, smaller, or "
                "less vigorous than comparable plants. Do not compare plants "
                "at different growth stages. If uncertain, select Not sure. "
                "Growth condition is a routing observation, not a diagnosis."
            ),
            "image_file": "help/growth_condition_comparison.jpg",
            "image_help": (
                "Use the side-by-side project photograph to compare normal "
                "growth with visibly stunted or poorly growing potato plants."
            ),
        }

    return None

def _get_prompt_identifier(prompt: Dict[str, Any]) -> Optional[str]:
    """
    Return the stable identifier for the active backend prompt.

    The backend should provide prompt_id. The aliases below preserve
    compatibility with existing question_id/id response schemas.
    """
    if not isinstance(prompt, dict):
        return None

    meta = prompt.get("meta")
    if not isinstance(meta, dict):
        meta = {}

    value = (
        prompt.get("prompt_id")
        or prompt.get("question_id")
        or prompt.get("id")
        or meta.get("prompt_id")
        or meta.get("question_id")
    )

    if value is None:
        return None

    value = str(value).strip()
    return value or None


def _get_help_prompt_identifier(
    help_data: Dict[str, Any],
    meta: Dict[str, Any],
) -> Optional[str]:
    """
    Return the question ID explicitly attached to a help object.

    A generic help_id is deliberately NOT accepted as a prompt ID:
    help_id identifies the help content, not the question it belongs to.
    """
    if not isinstance(help_data, dict):
        return None

    value = (
        help_data.get("prompt_id")
        or help_data.get("question_id")
        or help_data.get("for_prompt_id")
        or meta.get("help_prompt_id")
    )

    if value is None:
        return None

    value = str(value).strip()
    return value or None


def _render_prompt_help(prompt: Dict[str, Any]) -> None:
    """
    Render workbook help only when its prompt identifier exactly matches
    the currently displayed prompt identifier.

    If either identifier is missing, question-specific workbook help is
    suppressed. The two explicitly defined entry observation guides remain
    available because they are local guides tied to named entry steps.
    """
    if not isinstance(prompt, dict):
        return

    meta = _get_prompt_metadata(prompt)
    help_data = meta.get("help")

    if isinstance(help_data, dict) and help_data:
        help_prompt_id = _get_help_prompt_identifier(help_data, meta)
        current_prompt_id = _get_prompt_identifier(prompt)

        # Strict association: never show question-specific help without
        # both IDs, and never show help belonging to another prompt.
        if (
            help_prompt_id is not None
            and current_prompt_id is not None
            and help_prompt_id == current_prompt_id
        ):
            _render_help_item(
                help_data,
                heading="Question Help",
            )
            return

        # Do not fall back to displaying unmatched workbook help.
        # The warning is useful during integration and can be removed
        # after all backend prompt/help records carry matching IDs.
        if help_prompt_id is None or current_prompt_id is None:
            st.caption(
                "Question-specific help is hidden because the backend "
                "did not provide both matching prompt IDs."
            )

    # These two local guides are only returned for the initial wilting
    # and growth observation prompts, never for adaptive questions.
    entry_help = _entry_help_for_prompt(prompt)
    if entry_help:
        _render_help_item(
            entry_help,
            heading="Observation Help",
        )

# =========================================================
# PROMPT CLASSIFICATION
# =========================================================

def _get_prompt_metadata(
    prompt: Dict[str, Any],
) -> Dict[str, Any]:

    meta = prompt.get("meta")

    return meta if isinstance(meta, dict) else {}


def _get_prompt_kind(
    prompt: Dict[str, Any],
) -> str:

    return str(
        prompt.get("kind") or ""
    ).strip().casefold()


def _get_prompt_step_name(
    prompt: Dict[str, Any],
) -> str:

    return str(
        prompt.get("step_name")
        or prompt.get("name")
        or "Diagnostic Question"
    ).strip()


def _is_route_prompt(
    prompt: Dict[str, Any],
) -> bool:
    """
    Detect route-selection prompts from their returned
    metadata, question text, and route option values.

    Does not depend on a fixed numerical step.
    """

    meta = _get_prompt_metadata(prompt)

    explicit_type = str(
        _get_first(
            meta,
            ("type", "prompt_type", "stage"),
            "",
        )
    ).casefold()

    explicit_kind = str(
        _get_first(
            prompt,
            ("type", "prompt_type", "stage"),
            "",
        )
    ).casefold()

    if any(
        marker in explicit_type or marker in explicit_kind
        for marker in ("route", "crop_condition")
    ):
        return True

    options = _normalise_options(
        prompt.get("options")
    )

    route_values = {
        value.strip().upper()
        for _, value in options
    }

    if (
        route_values
        and route_values.issubset(
            set(ROUTE_DESCRIPTIONS.keys())
        )
    ):
        return True

    text = " ".join([
        _get_prompt_step_name(prompt),
        _safe_text(prompt.get("text")),
    ]).casefold()

    return (
        "select route" in text
        or "crop condition" in text
        and "route" in text
    )


def _is_image_prompt(
    prompt: Dict[str, Any],
) -> bool:
    """
    Identify the optional Dynamic CoT image prompt.

    Detection is semantic, not based on a fixed step number.
    """

    meta = _get_prompt_metadata(prompt)

    explicit_type = str(
        _get_first(
            meta,
            ("type", "prompt_type", "stage"),
            "",
        )
    ).casefold()

    explicit_kind = str(
        _get_first(
            prompt,
            ("type", "prompt_type", "stage", "kind"),
            "",
        )
    ).casefold()

    if "image" in explicit_type or "upload" in explicit_type:
        return True

    if "image" in explicit_kind or "upload" in explicit_kind:
        return True

    text = " ".join([
        _get_prompt_step_name(prompt),
        _safe_text(prompt.get("text")),
    ]).casefold()

    return (
        "optional image" in text
        or "upload an image" in text
        or "supporting image" in text
        or "image upload" in text
    )


def _get_progress(
    prompt: Dict[str, Any],
) -> Tuple[Optional[float], str]:
    """
    Use backend progress metadata when supplied.

    No fixed eight-step denominator is assumed.
    """

    meta = _get_prompt_metadata(prompt)

    current = _get_first(
        prompt,
        ("step", "step_number", "current_step"),
    )

    total = _get_first(
        prompt,
        ("total_steps", "step_count"),
    )

    if total is None:
        total = _get_first(
            meta,
            ("total_steps", "step_count"),
        )

    if current is None:
        return None, "Diagnostic progress"

    try:
        current_number = float(current)

        if total is not None:

            total_number = float(total)

            if total_number > 0:
                progress = min(
                    max(current_number / total_number, 0.0),
                    1.0,
                )

                return (
                    progress,
                    f"Diagnostic stage {current} of {total}",
                )

        # A current stage without a total is not enough
        # to calculate a truthful percentage.
        return (
            None,
            f"Diagnostic stage {current}",
        )

    except (TypeError, ValueError):
        return None, "Diagnostic progress"


# =========================================================
# DYNAMIC COT SESSION MANAGEMENT
# =========================================================

def _refresh_prompt() -> Dict[str, Any]:
    session_id = _get("session_id")

    if not session_id:
        raise APIError(
            "Dynamic CoT session has not started."
        )

    response = get_dynamic_cot_session(
        session_id
    )

    if not isinstance(response, dict):
        raise APIError(
            "The backend returned an invalid session response."
        )

    _set(
        "prompt",
        response.get("prompt"),
    )

    _set(
        "complete",
        bool(response.get("completed")),
    )

    if response.get("result") is not None:
        _set(
            "result",
            response["result"],
        )

    return response


def _start_cot() -> None:
    with st.spinner(
        "Starting workbook-driven diagnosis..."
    ):
        response = start_dynamic_cot_session()

    if not isinstance(response, dict):
        raise APIError(
            "The backend returned an invalid Dynamic CoT response."
        )

    session_id = response.get("session_id")

    if not session_id:
        raise APIError(
            "The backend did not return a Dynamic CoT session ID."
        )

    _set(
        "session_id",
        str(session_id),
    )

    _set(
        "prompt",
        response.get("prompt"),
    )

    _set(
        "complete",
        bool(response.get("completed")),
    )

    _set(
        "cot_history",
        [],
    )

    _set(
        "result",
        response.get("result"),
    )

    _set(
        "reconciliation",
        None,
    )

    st.rerun()


def _submit_answer(
    answer: Any,
) -> None:

    session_id = _get("session_id")

    if not session_id:
        st.error(
            "Dynamic CoT session is missing."
        )
        return

    previous_prompt = _get("prompt") or {}

    with st.spinner(
        "Processing your answer..."
    ):
        response = submit_dynamic_cot_answer(
            session_id=session_id,
            answer=answer,
        )

    if not isinstance(response, dict):
        raise APIError(
            "The backend returned an invalid answer response."
        )

    history = _get("cot_history", [])

    if not isinstance(history, list):
        history = []

    history.append({
        "prompt_id": previous_prompt.get("prompt_id")
        or previous_prompt.get("question_id")
        or previous_prompt.get("id"),
        "step": previous_prompt.get("step"),
        "step_name": previous_prompt.get("step_name"),
        "question": previous_prompt.get("text"),
        "answer": answer,
    })

    _set(
        "cot_history",
        history,
    )

    _set(
        "prompt",
        response.get("prompt"),
    )

    _set(
        "complete",
        bool(response.get("completed")),
    )

    if response.get("result") is not None:
        _set(
            "result",
            response["result"],
        )

    st.rerun()


# =========================================================
# INDEPENDENT CNN IMAGE ANALYSIS
# =========================================================

def _render_cnn_section() -> None:

    st.markdown(
        "## 📷 Optional Image Analysis"
    )

    st.caption(
        "Image upload is optional. If you upload an image, the backend can run "
        "ConvNeXt CNN analysis and provide an optional RAG explanation. "
        "If you skip the image, Dynamic CoT will continue independently."
    )

    image = st.file_uploader(
        "Upload potato leaf, stem, plant or tuber image",
        type=["jpg", "jpeg", "png", "webp"],
        key="dynamic_cot_cnn_image",
    )

    observation = st.text_area(
        "Field Observation (Optional)",
        value=_get("field_observation", ""),
        placeholder=(
            "Example: Lower leaves are yellowing "
            "and some plants are wilting."
        ),
        height=110,
        key="dynamic_cot_observation_input",
    )

    _set(
        "field_observation",
        observation.strip(),
    )

    if image is not None:

        render_image_preview(
            image,
            key="dynamic_cot_cnn_preview",
            caption="Farmer's uploaded image",
            show_details=True,
        )

        if st.button(
            "Run CNN Analysis + RAG Explanation",
            type="primary",
            use_container_width=True,
            key="dynamic_cot_run_cnn",
        ):

            try:

                with st.spinner(
                    "Running CNN image analysis and RAG retrieval..."
                ):

                    chat_id = _get("chat_id")

                    if not chat_id:
                        chat_id = create_diagnosis_chat()
                        _set("chat_id", chat_id)

                    cnn_response = analyze_crop_image(
                        chat_id=chat_id,
                        image=image,
                        language=st.session_state.get(
                            "answer_language",
                            "English",
                        ),
                        trigger_rag=True,
                    )

                if not isinstance(cnn_response, dict):
                    raise ValueError(
                        "Invalid image-analysis response."
                    )

                # Preserve the complete backend response, including nested CNN,
                # CLIP, RAG and source-document information. CNN remains
                # independent and is never sent to Dynamic CoT.
                _set(
                    "cnn",
                    cnn_response,
                )
                _set(
                    "rag",
                    cnn_response.get("rag_response"),
                )

                _set(
                    "cnn_error",
                    None,
                )

                _set(
                    "image_name",
                    image.name,
                )

                # A previous comparison is no longer current.
                _set(
                    "reconciliation",
                    None,
                )

                st.success(
                    "Independent CNN analysis completed."
                )

            except Exception as error:

                _set(
                    "cnn_error",
                    str(error),
                )

                st.error(
                    f"CNN analysis failed: {error}"
                )

    cnn_result = _get("cnn")

    if isinstance(cnn_result, dict):

        with st.container(border=True):

            render_cnn_result_card(
                cnn_result,
                title="Independent CNN Image Result",
            )

    if _get("cnn_error"):
        st.warning(
            _get("cnn_error")
        )

    # -----------------------------------------------------
    # OPTIONAL RAG EXPLANATION FROM IMAGE ANALYSIS
    # -----------------------------------------------------

    rag_response = (
        cnn_result.get("rag_response")
        if isinstance(cnn_result, dict)
        else _get("rag")
    )

    if rag_response:
        with st.container(border=True):
            st.markdown("### 📚 RAG Supporting Explanation")
            if isinstance(rag_response, dict):
                rag_text = (
                    rag_response.get("answer")
                    or rag_response.get("response")
                    or rag_response.get("content")
                    or str(rag_response)
                )
            else:
                rag_text = str(rag_response)
            st.write(rag_text)

            source_documents = (
                cnn_result.get("source_documents", [])
                if isinstance(cnn_result, dict)
                else []
            )
            if source_documents:
                with st.expander("View RAG source documents"):
                    for source_index, source in enumerate(
                        source_documents,
                        start=1,
                    ):
                        st.markdown(f"**Source {source_index}**")
                        if isinstance(source, dict):
                            source_name = (
                                source.get("source")
                                or source.get("file_name")
                                or source.get("title")
                            )
                            if source_name:
                                st.caption(str(source_name))
                            source_text = (
                                source.get("page_content")
                                or source.get("content")
                                or source.get("text")
                            )
                            if source_text:
                                st.write(str(source_text))
                            metadata = source.get("metadata")
                            if isinstance(metadata, dict) and metadata:
                                st.caption(str(metadata))
                        else:
                            st.write(str(source))
    elif isinstance(cnn_result, dict):
        rag_status = cnn_result.get("rag_status", "not_requested")
        if rag_status not in ("not_requested", "disabled", None):
            st.info(
                "CNN analysis is available, but the backend did not return "
                "a RAG explanation. You can still continue with Dynamic CoT."
            )


# =========================================================
# ROUTE SELECTION
# =========================================================

def _render_route_prompt(
    prompt: Dict[str, Any],
) -> None:

    st.markdown(
        _ui("diagnostic.route.title", "### Select the crop condition")
    )

    meta = _get_prompt_metadata(prompt)

    options = _normalise_options(
        prompt.get("options")
    )

    if not options:
        st.error(
            _ui("diagnostic.route.no_routes", "The backend returned no available routes.")
        )
        return

    # Preserve backend route IDs.
    route_values = [
        value.strip().upper()
        for _, value in options
    ]

    def route_label(route: str) -> str:
        description = _ui(
            f"diagnostic.route.{route.lower()}",
            ROUTE_DESCRIPTIONS.get(route, f"Route {route}"),
        )

        return (
            f"Route {route}: {description}"
        )

    st.caption(
        _ui(
            "diagnostic.route.instructions",
            "Choose the description that best matches your potato crop. "
            "Open Text Help or Picture Help if you need guidance.",
        )
    )

    growth = meta.get("growth")
    wilting = meta.get("wilting")

    if growth or wilting:

        st.info(
            f"Your observations — "
            f"Growth: {growth or 'Not available'} | "
            f"Wilting: {wilting or 'Not available'}"
        )

    selected = st.radio(
        _ui("diagnostic.route.available_conditions", "Available crop conditions:"),
        route_values,
        format_func=route_label,
        key="dynamic_cot_route_choice",
    )

    # Route-specific help must be supplied as a route-keyed mapping.
    # Generic question help is not a substitute for route help.
    routes_help = meta.get("routes") or {}

    selected_help = {}

    if isinstance(routes_help, dict):
        selected_help = (
            routes_help.get(selected)
            or routes_help.get(selected.lower())
            or routes_help.get(f"ROUTE_{selected}")
            or {}
        )

    if selected_help:

        _render_help_item(
            selected_help,
            heading=route_label(selected),
        )

    else:

        st.warning(
            "No route-specific Text Help or Picture Help "
            "was returned by the workbook."
        )

    if st.button(
        _ui("diagnostic.route.confirm", "Confirm Crop Condition and Continue"),
        type="primary",
        use_container_width=True,
        key="dynamic_cot_submit_route",
    ):

        # Submit the exact backend route value.
        _submit_answer(selected)


# =========================================================
# MULTIPLE-SELECTION PROMPT
# =========================================================

def _render_multi_prompt(
    prompt: Dict[str, Any],
) -> None:

    options = _normalise_options(
        prompt.get("options")
    )

    values = [
        value
        for _, value in options
    ]

    labels = {
        value: _ui(f"diagnostic.options.values.{_safe_text(value).lower().replace(' ', '_')}", label)
        for label, value in options
    }

    if not values:
        st.error(
            _ui("diagnostic.options.none", "No answer options were returned by the backend.")
        )
        return

    selected = st.multiselect(
        _ui("diagnostic.options.select_all", "Select all that apply:"),
        values,
        format_func=lambda value: labels.get(
            value,
            value,
        ),
        key="dynamic_cot_multi_answer",
    )

    meta = _get_prompt_metadata(prompt)

    help_by_option = (
        meta.get("help_by_option") or {}
    )

    # Display workbook help only for selected options.
    for selected_part in selected:

        part_help = help_by_option.get(
            selected_part
        )

        if part_help:

            st.markdown(
                f"**{selected_part} — help**"
            )

            _render_help_item(
                part_help,
                heading=selected_part,
            )

    if st.button(
        _ui("diagnostic.actions.submit_selection", "Submit Selection"),
        type="primary",
        use_container_width=True,
        key="dynamic_cot_submit_multi",
        disabled=not selected,
    ):

        _submit_answer(selected)


# =========================================================
# SINGLE-SELECTION PROMPT
# =========================================================

def _render_single_prompt(
    prompt: Dict[str, Any],
) -> None:

    options = _normalise_options(
        prompt.get("options")
    )

    if not options:
        st.error(
            _ui("diagnostic.options.none", "No answer options were returned by the backend.")
        )
        return

    values = [
        value
        for _, value in options
    ]

    labels = {
        value: _ui(f"diagnostic.options.values.{_safe_text(value).lower().replace(' ', '_')}", label)
        for label, value in options
    }

    selected = st.radio(
        _ui("diagnostic.options.select_one", "Select the answer that best matches your observation:"),
        values,
        format_func=lambda value: labels.get(
            value,
            value,
        ),
        key="dynamic_cot_single_answer",
    )

    if st.button(
        _ui("diagnostic.actions.submit_answer", "Submit Answer"),
        type="primary",
        use_container_width=True,
        key="dynamic_cot_submit_single",
    ):

        _submit_answer(selected)


# =========================================================
# OPTIONAL DYNAMIC COT IMAGE STEP
# =========================================================

def _render_image_step(
    prompt: Dict[str, Any],
) -> None:

    st.markdown(
        _ui("diagnostic.image.title", "### 📷 Optional Supporting Image")
    )

    st.info(
        "You may upload a clear image of the affected potato plant "
        "or skip this step. This upload provides supporting evidence "
        "for Dynamic CoT and does not run independent CNN inference."
    )

    _render_prompt_help(prompt)

    image = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png", "webp"],
        key="dynamic_cot_evidence_image",
    )

    if image is not None:

        render_image_preview(
            image,
            key="dynamic_cot_evidence_preview",
            caption="Image for Dynamic CoT supporting evidence",
            show_details=True,
        )

    upload_col, skip_col = st.columns(2)

    with upload_col:

        if st.button(
            "Upload Image and Continue",
            type="primary",
            use_container_width=True,
            disabled=image is None,
            key="dynamic_cot_upload_evidence",
        ):

            try:

                with st.spinner(
                    "Uploading supporting image..."
                ):

                    response = upload_dynamic_cot_image(
                        session_id=_get("session_id"),
                        image=image,
                    )

                _set(
                    "image_done",
                    True,
                )

                _set(
                    "prompt",
                    response.get("prompt"),
                )

                _set(
                    "complete",
                    bool(response.get("completed")),
                )

                if response.get("result") is not None:
                    _set(
                        "result",
                        response["result"],
                    )

                st.rerun()

            except Exception as error:
                st.error(
                    f"Unable to upload supporting image: {error}"
                )

    with skip_col:

        if st.button(
            "Skip Image",
            use_container_width=True,
            key="dynamic_cot_skip_evidence",
        ):

            _submit_answer("skip")


def _get_explicit_cnn_payload(response: Any) -> Dict[str, Any]:
    """Extract only explicit CNN fields; never treat CLIP/RAG labels as CNN."""
    if not isinstance(response, dict):
        return {}

    nested = response.get("cnn")
    if not isinstance(nested, dict):
        nested = response.get("cnn_result")

    payload = dict(nested) if isinstance(nested, dict) else {}

    for source_key, target_key in (
        ("cnn_prediction", "prediction"),
        ("cnn_confidence", "confidence"),
        ("cnn_top_predictions", "top_predictions"),
        ("cnn_model_name", "model_name"),
        ("cnn_model_version", "model_version"),
        ("cnn_confidence_type", "confidence_type"),
    ):
        value = response.get(source_key)
        if value is not None and value != "":
            payload.setdefault(target_key, value)

    # A direct result is accepted only when it has explicit classifier fields
    # and does not look like a combined CLIP-only response.
    if not payload:
        has_direct_prediction = any(
            response.get(key) not in (None, "")
            for key in ("predicted_class", "class_name", "predicted_label")
        )
        has_direct_score = any(
            response.get(key) is not None
            for key in ("confidence", "confidence_score", "softmax_score")
        )
        if has_direct_prediction and has_direct_score:
            payload = dict(response)

    return payload


def _has_explicit_cnn_prediction(response: Any) -> bool:
    """True only when an explicit CNN classifier label is available."""
    payload = _get_explicit_cnn_payload(response)
    return any(
        payload.get(key) not in (None, "")
        for key in (
            "prediction", "predicted_class", "class_name", "disease",
            "label", "predicted_label",
        )
    )


# =========================================================
# FINAL DYNAMIC COT RESULT
# =========================================================

def _get_final_cot_result() -> Optional[Dict[str, Any]]:
    """
    Retrieve the final result from session state or backend.
    """

    result = _get("result")

    if isinstance(result, dict):
        return result

    session_id = _get("session_id")

    if not session_id:
        return None

    response = get_dynamic_cot_result(
        session_id
    )

    if not isinstance(response, dict):
        return None

    # Support both common response structures:
    # {"result": {...}}
    # or a direct result dictionary.
    result = response.get("result")

    if not isinstance(result, dict):
        result = response

    _set(
        "result",
        result,
    )

    return result


def _render_final_result() -> None:

    st.markdown(
        "## 🩺 Diagnostic Results"
    )

    try:

        result = _get_final_cot_result()

    except Exception as error:

        st.error(
            f"Could not retrieve final Dynamic CoT result: {error}"
        )
        return

    if not isinstance(result, dict):

        st.warning(
            "No final Dynamic CoT result is available."
        )
        return

    # -----------------------------------------------------
    # DYNAMIC COT RESULT
    # -----------------------------------------------------

    with st.container(border=True):

        render_cot_result_card(
            result,
            title="Dynamic CoT Diagnostic Result",
        )

    # -----------------------------------------------------
    # INDEPENDENT CNN RESULT
    # -----------------------------------------------------

    cnn_result = _get("cnn")

    if isinstance(cnn_result, dict):

        with st.container(border=True):

            render_cnn_result_card(
                cnn_result,
                title="Independent ConvNeXt CNN Image Result",
            )

        rag_response = cnn_result.get("rag_response")
        if rag_response:
            with st.container(border=True):
                st.markdown("### 📚 RAG Explanation")
                if isinstance(rag_response, dict):
                    st.write(
                        rag_response.get("answer")
                        or rag_response.get("response")
                        or rag_response.get("content")
                        or str(rag_response)
                    )
                else:
                    st.write(str(rag_response))

                source_documents = cnn_result.get("source_documents", [])
                if isinstance(source_documents, list) and source_documents:
                    with st.expander("View supporting sources"):
                        for source_index, source in enumerate(
                            source_documents,
                            start=1,
                        ):
                            st.markdown(f"**Source {source_index}**")
                            if isinstance(source, dict):
                                st.write(
                                    source.get("source")
                                    or source.get("title")
                                    or source.get("file_name")
                                    or source.get("page_content")
                                    or str(source)
                                )
                            else:
                                st.write(str(source))
    else:

        st.info(
            "CNN image analysis was not performed. "
            "The Dynamic CoT diagnosis was completed independently "
            "using the farmer's observations and workbook-driven questions."
        )

    # -----------------------------------------------------
    # RECONCILIATION
    # -----------------------------------------------------

    st.markdown(
        "### 🔄 CNN + Dynamic CoT Reconciliation"
    )

    if _has_explicit_cnn_prediction(cnn_result):

        try:

            comparison = reconcile_results(
                cnn_result,
                result,
                cnn_class_names=CNN_CLASS_NAMES,
                low_confidence_threshold=(
                    CNN_LOW_CONFIDENCE_THRESHOLD
                ),
            )

            _set(
                "reconciliation",
                comparison,
            )

            with st.container(border=True):

                render_reconciliation_card(
                    cnn_result,
                    result,
                    reconciliation_result=comparison,
                    title="CNN + Dynamic CoT Comparison",
                )

        except Exception as error:

            st.warning(
                "Both diagnostic results are available, but "
                f"reconciliation could not be completed: {error}"
            )

    else:

        st.info(
            "No explicit CNN classifier prediction is available to compare. "
            "CLIP/reference-image matches and RAG explanations are supporting "
            "information only and are not substituted for a CNN prediction."
        )

    # -----------------------------------------------------
    # IMPORTANT INTERPRETATION
    # -----------------------------------------------------

    st.caption(
        "CNN confidence is a model softmax score and is not "
        "necessarily a calibrated probability. Dynamic CoT "
        "symptom evidence support is a separate measure. "
        "These values must not be compared numerically."
    )

    st.warning(
        "The system does not automatically select CNN or "
        "Dynamic CoT as the final winner. If the results differ, "
        "review the image, symptom evidence and field observations "
        "before deciding on disease management."
    )

    st.divider()

    if st.button(
        "🔄 Start New Diagnosis",
        type="primary",
        use_container_width=True,
        key="dynamic_cot_new_diagnosis",
    ):

        _clear_workflow()


# =========================================================
# MAIN DYNAMIC COT WORKFLOW
# =========================================================

def _render_cot_workflow() -> None:

    session_id = _get("session_id")

    # -----------------------------------------------------
    # START SCREEN
    # -----------------------------------------------------

    if not session_id:

        st.markdown(
            "## 🌿 Dynamic Potato Diagnosis"
        )

        st.write(
            "You can diagnose your potato crop with or without an image. "
            "Image upload and CNN analysis are optional. If you do not upload "
            "an image, the system starts the workbook-driven Dynamic CoT "
            "questions directly using your field observations. CNN results, "
            "when available, remain independent and never control CoT "
            "route selection or question generation."
        )

        if st.button(
            "Continue to Dynamic Diagnosis (Image Optional)",
            type="primary",
            use_container_width=True,
            key="dynamic_cot_start",
        ):

            try:
                _start_cot()

            except Exception as error:
                st.error(
                    f"Unable to start diagnosis: {error}"
                )

        return

    # -----------------------------------------------------
    # LOAD CURRENT PROMPT
    # -----------------------------------------------------

    prompt = _get("prompt")

    if not isinstance(prompt, dict):

        try:

            response = _refresh_prompt()
            prompt = response.get("prompt")

        except Exception as error:

            st.error(
                f"Unable to load current question: {error}"
            )
            return

    if not isinstance(prompt, dict):

        st.error(
            "The backend did not return a diagnostic question."
        )
        return

    # -----------------------------------------------------
    # COMPLETION CHECK
    # -----------------------------------------------------

    if (
        _get("complete")
        or _get_prompt_kind(prompt) == "done"
    ):

        _render_final_result()
        return

    # -----------------------------------------------------
    # PROMPT HEADER
    # -----------------------------------------------------

    step_name = _get_prompt_step_name(
        prompt
    )

    question_original = prompt.get("text")
    question = _dynamic_display_text(
        question_original,
        _prompt_translation_key(prompt, "question"),
    )

    step_key = _prompt_translation_key(prompt, "step_name")
    translated_step_name = _dynamic_display_text(step_name, step_key)
    if translated_step_name == step_name:
        translated_step_name = _ui(
            "diagnostic.dynamic.step." + str(step_name).lower().replace(" ", "_"),
            step_name,
        )
    st.markdown(
        f"## {translated_step_name}"
    )

    progress, progress_text = _get_progress(
        prompt
    )

    if progress is not None:

        st.progress(
            progress,
            text=progress_text,
        )

    else:

        st.caption(
            progress_text
        )

    if question:
        st.markdown(
            f"### {question}"
        )

    # -----------------------------------------------------
    # SEMANTIC PROMPT DETECTION
    # -----------------------------------------------------

    # Do not rely on hard-coded step == 3 or step == 6.
    # The backend may change the sequence or number of
    # adaptive questions.

    if _is_route_prompt(prompt):

        _render_route_prompt(prompt)
        return

    if _is_image_prompt(prompt):

        _render_image_step(prompt)
        return

    # -----------------------------------------------------
    # WORKBOOK HELP
    # -----------------------------------------------------

    _render_prompt_help(prompt)

    # -----------------------------------------------------
    # PROMPT KIND
    # -----------------------------------------------------

    kind = _get_prompt_kind(prompt)

    if kind == "multi":

        _render_multi_prompt(prompt)

    elif kind == "single":

        _render_single_prompt(prompt)

    else:

        st.error(
            "Unsupported question type returned by backend: "
            f"{kind or 'Not specified'}"
        )

        with st.expander(
            "Backend prompt details"
        ):

            st.json(prompt)


# =========================================================
# PAGE ENTRY POINT
# =========================================================

def render_page() -> None:

    st.title(
        "🥔 Aloo Sahayak 2.0"
    )

    st.subheader(
        _ui("diagnostic.page_title", "Potato Disease & Pest Diagnosis")
    )

    st.caption(
        "One diagnostic interface: optional image → independent CNN and "
        "optional RAG explanation, followed by workbook-driven Dynamic CoT. "
        "Without an image, Dynamic CoT starts directly."
    )

    # -----------------------------------------------------
    # OPTIONAL CNN SECTION
    # -----------------------------------------------------

    with st.expander(
        _ui("diagnostic.image_section", "1. Optional image upload, CNN analysis and RAG explanation"),
        expanded=not bool(_get("session_id")),
    ):

        _render_cnn_section()

    st.divider()

    # -----------------------------------------------------
    # DYNAMIC COT SECTION
    # -----------------------------------------------------

    try:

        _render_cot_workflow()

    except APIError as error:

        st.error(
            f"Backend API error: {error}"
        )

    except Exception as error:

        st.error(
            f"Unexpected diagnostic UI error: {error}"
        )


# =========================================================
# STREAMLIT ENTRY POINT
# =========================================================

if __name__ == "__main__":
    render_page()
