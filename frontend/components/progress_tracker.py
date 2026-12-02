"""
=========================================================
Aloo Sahayak 2.0
Diagnostic Progress Tracker
=========================================================

Displays progress through the guided diagnostic workflow.

Supports:
- Existing diagnostic workflow.
- Integrated CNN + Dynamic CoT workflow.
- Custom workflow steps.
- Backend-reported Dynamic CoT progress when supplied.

This component is presentation-only. It does not define the
workbook question sequence or alter backend diagnostic state.
=========================================================
"""

from html import escape
from typing import Sequence, Optional

import streamlit as st

from utils.constants import (
    DIAGNOSTIC_STEPS,
    INTEGRATED_DIAGNOSTIC_STEPS,
)
from utils.helpers import render_html
from utils.i18n import t


# ==========================================================
# Translation Helpers
# ==========================================================

def _ui(key: str, default: str) -> str:
    """Translate fixed interface text with a safe English fallback."""
    try:
        translated = t(key, default=default)
        return str(translated) if translated is not None else default
    except Exception:
        return default


def _translate_step_label(step: str) -> str:
    """
    Translate known, fixed frontend workflow labels.

    Custom step names and workbook/backend-provided Dynamic CoT
    stage names are returned unchanged unless a matching locale
    key is explicitly provided. The underlying step values are
    never modified.
    """
    normalized = str(step).strip().casefold()

    known_labels = {
        "image upload": ("progress.step.image_upload", "Image Upload"),
        "image analysis": ("progress.step.image_analysis", "Image Analysis"),
        "cnn analysis": ("progress.step.cnn_analysis", "CNN Analysis"),
        "clip analysis": ("progress.step.clip_analysis", "CLIP Analysis"),
        "dynamic cot": ("progress.step.dynamic_cot", "Dynamic CoT"),
        "dynamic cot diagnosis": (
            "progress.step.dynamic_cot_diagnosis",
            "Dynamic CoT Diagnosis",
        ),
        "symptom assessment": (
            "progress.step.symptom_assessment",
            "Symptom Assessment",
        ),
        "rag retrieval": ("progress.step.rag_retrieval", "RAG Retrieval"),
        "knowledge retrieval": (
            "progress.step.knowledge_retrieval",
            "Knowledge Retrieval",
        ),
        "reconciliation": ("progress.step.reconciliation", "Reconciliation"),
        "final result": ("progress.step.final_result", "Final Result"),
        "diagnosis": ("progress.step.diagnosis", "Diagnosis"),
        "wilting condition": (
            "progress.step.wilting_condition",
            "Wilting Condition",
        ),
        "growth condition": (
            "progress.step.growth_condition",
            "Growth Condition",
        ),
        "select route": ("progress.step.select_route", "Select Route"),
        "picture help": ("progress.step.picture_help", "Picture Help"),
        "affected plant parts": (
            "progress.step.affected_plant_parts",
            "Affected Plant Parts",
        ),
        "targeted questions": (
            "progress.step.targeted_questions",
            "Targeted Questions",
        ),
    }

    translation = known_labels.get(normalized)
    if translation is None:
        return str(step)

    key, default = translation
    return _ui(key, default)


# ==========================================================
# Step Helpers
# ==========================================================

def _get_step_index(
    current_step: int | str,
    steps: Sequence[str],
) -> int:
    """Convert a step name or number into a zero-based index."""
    if not steps:
        return 0

    if isinstance(current_step, str):
        normalized_step = current_step.strip().casefold()

        for index, step in enumerate(steps):
            if normalized_step == str(step).strip().casefold():
                return index

        # Also accept numeric strings such as "2".
        try:
            current_step = int(current_step.strip())
        except (TypeError, ValueError):
            return 0

    try:
        step_index = int(current_step)
    except (TypeError, ValueError):
        return 0

    # Support both conventional zero-based indexes and one-based
    # step numbers only when the caller passes a value beyond range.
    return max(0, min(step_index, len(steps) - 1))


def _get_step_status(
    step_index: int,
    current_index: int,
) -> str:
    """Return the status of a workflow step."""
    if step_index < current_index:
        return "completed"

    if step_index == current_index:
        return "current"

    return "pending"


def _get_status_icon(status: str) -> str:
    """Return the icon associated with a step status."""
    icons = {
        "completed": "✅",
        "current": "🔵",
        "pending": "⚪",
    }
    return icons.get(status, "⚪")


# ==========================================================
# Compact Tracker
# ==========================================================

def _render_compact_tracker(
    steps: Sequence[str],
    current_index: int,
) -> None:
    """Render a compact vertical tracker."""
    for index, step in enumerate(steps):
        status = _get_step_status(index, current_index)
        icon = _get_status_icon(status)
        display_step = _translate_step_label(str(step))

        if status == "current":
            st.markdown(f"**{icon} {display_step}**")
        elif status == "completed":
            st.caption(f"{icon} {display_step}")
        else:
            st.caption(f"{icon} {display_step}")


# ==========================================================
# Horizontal Tracker
# ==========================================================

def _render_horizontal_tracker(
    steps: Sequence[str],
    current_index: int,
) -> None:
    """Render workflow steps horizontally."""
    columns = st.columns(
        len(steps),
        gap="small",
    )

    for index, (column, step) in enumerate(zip(columns, steps)):
        status = _get_step_status(index, current_index)
        icon = _get_status_icon(status)
        display_step = _translate_step_label(str(step))

        if status == "completed":
            color = "#10B981"
        elif status == "current":
            color = "#2563EB"
        else:
            color = "#94A3B8"

        with column:
            render_html(
                f"""
                <div style="
                    text-align: center;
                    color: {color};
                    padding: 0.35rem 0.15rem;
                    min-height: 4rem;
                ">
                    <div style="font-size: 1.25rem;">
                        {icon}
                    </div>
                    <div style="
                        font-size: 0.78rem;
                        font-weight: 600;
                        line-height: 1.2;
                        margin-top: 0.2rem;
                        overflow-wrap: anywhere;
                    ">
                        {escape(display_step)}
                    </div>
                </div>
                """
            )


# ==========================================================
# Backend Progress Helper
# ==========================================================

def _resolve_backend_progress(
    current_step: Optional[int],
    total_steps: Optional[int],
) -> Optional[float]:
    """
    Convert backend progress metadata to a safe 0..1 value.

    Dynamic CoT prompt count is determined by the workbook.
    This helper only visualizes progress when the backend supplies
    both current_step and total_steps.
    """
    if current_step is None or total_steps is None:
        return None

    try:
        current = float(current_step)
        total = float(total_steps)
    except (TypeError, ValueError):
        return None

    if total <= 0:
        return None

    return max(0.0, min(current / total, 1.0))


# ==========================================================
# Progress Tracker
# ==========================================================

def render_progress_tracker(
    current_step: int | str,
    *,
    steps: Sequence[str] | None = None,
    compact: bool = False,
    title: str = "Diagnostic Progress",
    backend_current_step: Optional[int] = None,
    backend_total_steps: Optional[int] = None,
) -> int:
    """
    Render the diagnostic workflow progress tracker.

    Args:
        current_step:
            Zero-based step index or exact step name.

        steps:
            Optional custom workflow steps.
            If omitted, DIAGNOSTIC_STEPS is used.

        compact:
            True renders a vertical tracker.
            False renders a horizontal tracker.

        title:
            Tracker heading.

        backend_current_step:
            Optional current Dynamic CoT stage reported by backend.

        backend_total_steps:
            Optional total Dynamic CoT stages reported by backend.

    Returns:
        Zero-based current step index.
    """
    workflow_steps = (
        [str(step) for step in steps]
        if steps is not None
        else [str(step) for step in DIAGNOSTIC_STEPS]
    )

    if not workflow_steps:
        st.warning(
            _ui(
                "progress.no_steps",
                "No diagnostic workflow steps are configured.",
            )
        )
        return 0

    current_index = _get_step_index(
        current_step,
        workflow_steps,
    )

    # Prefer backend progress only when both values are provided.
    backend_progress = _resolve_backend_progress(
        backend_current_step,
        backend_total_steps,
    )

    # Otherwise calculate frontend workflow progress.
    if backend_progress is not None:
        progress = backend_progress
        progress_caption = _ui(
            "progress.backend_stage",
            "Diagnostic stage {current} of {total}",
        ).format(
            current=backend_current_step,
            total=backend_total_steps,
        )
    elif len(workflow_steps) == 1:
        progress = 1.0
        progress_caption = _ui(
            "progress.single_stage",
            "1 of 1 workflow stages",
        )
    else:
        progress = current_index / (len(workflow_steps) - 1)
        progress_caption = _ui(
            "progress.step_count",
            "Step {current} of {total}",
        ).format(
            current=current_index + 1,
            total=len(workflow_steps),
        )

    progress = max(0.0, min(progress, 1.0))

    display_title = (
        _ui("progress.title", title)
        if title == "Diagnostic Progress"
        else (
            _ui("progress.integrated_title", title)
            if title == "Aloo Sahayak Diagnostic Progress"
            else title
        )
    )

    with st.container(border=True):
        heading_column, count_column = st.columns(
            [4, 1],
            vertical_alignment="center",
        )

        with heading_column:
            st.markdown(f"### 🧭 {display_title}")

        with count_column:
            st.caption(
                f"{current_index + 1} / {len(workflow_steps)}"
            )

        st.progress(progress)

        st.caption(
            _ui("progress.percentage_caption", "{percentage}% — {caption}").format(
                percentage=f"{progress * 100:.0f}",
                caption=progress_caption,
            )
        )

        if compact:
            _render_compact_tracker(
                workflow_steps,
                current_index,
            )
        else:
            _render_horizontal_tracker(
                workflow_steps,
                current_index,
            )

    return current_index


def render_integrated_diagnostic_progress(
    current_step: int | str,
    *,
    compact: bool = False,
    title: str = "Aloo Sahayak Diagnostic Progress",
) -> int:
    """
    Convenience wrapper for the integrated CNN + Dynamic CoT
    frontend stages. These stages do not replace workbook prompts.
    """
    return render_progress_tracker(
        current_step,
        steps=INTEGRATED_DIAGNOSTIC_STEPS,
        compact=compact,
        title=title,
    )


def render_legacy_diagnostic_progress(
    current_step: int | str,
    *,
    compact: bool = False,
    title: str = "Diagnostic Progress",
) -> int:
    """Compatibility wrapper for the original diagnostic workflow."""
    return render_progress_tracker(
        current_step,
        steps=DIAGNOSTIC_STEPS,
        compact=compact,
        title=title,
    )
