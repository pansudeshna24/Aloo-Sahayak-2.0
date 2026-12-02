"""Farmer-facing prompts and diagnostic result formatting."""
from __future__ import annotations
from typing import Any, Dict
from backend.ai.translation.gemini_translator import translate_from_english

DISCLAIMER = ("This is symptom-based decision support, not laboratory confirmation. "
              "For severe or spreading symptoms, consult a local agricultural expert.")
INCONCLUSIVE = ("The available observations are insufficient to identify one condition reliably. "
                "Please provide a clear plant image or seek field assessment.")
NO_CANDIDATES = "No disease matched the selected route and plant-part observations."
ROUTE_EMPTY = "This route has no supported disease entries in the current workbook."

WILTING_PROMPT = ("Are the potato leaves or shoots wilting? Look for drooping, limp or "
                  "collapsed leaves or shoots that do not recover by evening or after watering.")
WILTING_OPTIONS = ["Yes", "No", "Not sure"]
GROWTH_PROMPT = ("How is the overall growth of the potato plants compared with healthy "
                 "plants of the same variety and age?")
GROWTH_OPTIONS = ["Stunted/poor", "Normal-looking", "Not sure"]
ROUTE_PROMPT = ("Choose the diagnostic route that best matches the crop. Read the "
                "route descriptions and help information before selecting.")
PARTS_PROMPT = ("Which parts of the potato plant are affected? Select all that apply. "
                "You can select leaves, stems, roots, tubers or the whole plant.")
IMAGE_PROMPT = ("You may provide an image of the affected potato plant, leaves, stems, roots or tubers. "
                "This step is optional. Skip it if you do not want to upload an image.")
STEP_TITLES = {
    1: "Wilting condition", 2: "Growth condition", 3: "Select diagnostic route",
    4: "Select affected plant parts", 5: "General symptom questions",
    6: "Optional image upload", 7: "Adaptive disease-specific questions",
    8: "Final diagnostic result",
}
LLM_FINAL_TEMPLATE = """Explain this potato diagnostic assessment in farmer-friendly language.
Route: {route}
Plant parts: {selected_parts}
Wilting: {wilting}
Growth: {growth}
General answers: {general_answers}
Disease-specific answers:
{answers}
Status: {status}
Primary candidate:
{candidates}
Explain the likely cause only from the supplied knowledge-base description.
State confidence as symptom evidence support, not a calibrated probability.
Do not introduce alternative diagnoses or claim certainty beyond the workbook threshold.
"""

def _translate_display(text: str, language: str) -> str:
    if (language or "en").strip().casefold() in {"", "en", "eng", "english"}:
        return text
    try:
        value = translate_from_english(text, language)
        return value.strip() if isinstance(value, str) and value.strip() else text
    except Exception:
        # Translation is optional; never interrupt the diagnostic session.
        return text

def render_result(result: Dict[str, Any], language: str = "en") -> str:
    """Render existing diagnostic values; translate only farmer-facing text."""
    result = result if isinstance(result, dict) else {}
    primary = result.get("primary_diagnosis") or {}
    if not isinstance(primary, dict):
        primary = {}
    lines = ["FINAL DIAGNOSTIC RESULT", "-" * 44]
    if not primary:
        lines.extend(["Diagnosis: Not established.",
                      str(result.get("message") or INCONCLUSIVE), "",
                      "Next step: Provide a clear image of the affected plant parts or request "
                      "a local agricultural field assessment."])
    else:
        status = str(result.get("status", "possible")).casefold()
        name = str(primary.get("name") or "Unspecified condition")
        if status == "confirmed":
            lines.extend([f"Diagnosis: {name}",
                          "The workbook's disease-specific confirmation criteria were met."])
        elif status == "review_required":
            lines.extend([f"Leading diagnosis: {name}", "Expert field review is required."])
        else:
            lines.extend([f"Possible diagnosis: {name}",
                          "This is not confirmed; verify the key symptoms first."])
        confidence = primary.get("confidence_pct")
        lines.append(
            f"Symptom-evidence confidence: {confidence}% (not a calibrated probability)"
            if confidence is not None else
            "Symptom-evidence confidence: Insufficient data"
        )
        cause = str(primary.get("cause") or primary.get("final_diagnosis") or "").strip()
        if cause:
            lines.extend(["", f"Cause / symptom explanation: {cause}"])
        recommendation = str(primary.get("recommendation") or primary.get("next_steps") or "").strip()
        if recommendation:
            lines.extend(["", f"Recommendation: {recommendation}"])
        message = str(result.get("message") or "").strip()
        if message:
            lines.extend(["", message])
    lines.extend(["", DISCLAIMER])
    return _translate_display("\\n".join(lines), language)

def entry_help_payload(kb, step):
    """Return workbook-authored text/image help for every option at an entry step."""
    result = {}
    method = getattr(kb, "help_for", None)
    if not callable(method):
        return result
    options = WILTING_OPTIONS if step == 1 else GROWTH_OPTIONS if step == 2 else []
    for option in options:
        try:
            item = method(step, option)
            if item is None:
                continue
            as_dict = getattr(item, "as_dict", None)
            result[option] = as_dict() if callable(as_dict) else dict(item)
        except Exception:
            continue
    return result
