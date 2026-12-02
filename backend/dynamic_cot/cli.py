
"""Command-line runner for the route-first adaptive Dynamic CoT engine."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Optional

from .engine import DynamicCOTEngine
from .knowledge_base import KnowledgeBase

from backend.services.image_storage_service import (
    save_farmer_image,
    attach_cot_diagnosis,
)


TOTAL_STEPS = 8


# ------------------------------------------------------------
# OPTION HELPERS
# ------------------------------------------------------------

def _option_value(option: Any) -> str:
    if isinstance(option, dict):
        return str(
            option.get("value", option.get("label", ""))
        )
    return str(option)


def _option_label(option: Any) -> str:
    if isinstance(option, dict):
        return str(
            option.get("label", option.get("value", ""))
        )
    return str(option)


# ------------------------------------------------------------
# DISPLAY PROMPTS
# ------------------------------------------------------------

def show_prompt(prompt: dict):
    print()
    print("=" * 75)

    step = prompt.get("step", "?")
    step_name = prompt.get(
        "step_name",
        "Diagnostic question",
    )

    print(f"[Step {step}/{TOTAL_STEPS}] {step_name}")
    print("-" * 75)
    print(prompt.get("text", ""))

    for index, option in enumerate(
        prompt.get("options") or [],
        start=1,
    ):
        print(f"  {index}. {_option_label(option)}")

    if prompt.get("kind") == "multi":
        print(
            "\nYou may enter multiple choices separated by commas."
        )

    print()


# ------------------------------------------------------------
# FARMER-FACING RESULT
# ------------------------------------------------------------

def render_farmer_result(result: dict) -> str:
    """Render a concise farmer-facing diagnostic result."""

    result = result or {}

    status = str(
        result.get("status", "inconclusive")
    ).casefold()

    primary = result.get("primary_diagnosis") or {}

    lines = [
        "FINAL DIAGNOSTIC RESULT",
        "-" * 44,
    ]

    if not primary:
        lines.extend([
            "Diagnosis: Not established.",
            str(
                result.get("message")
                or (
                    "The observed symptoms are not sufficient "
                    "to identify one condition reliably."
                )
            ),
            "",
            (
                "Next step: Upload a clear image of the affected "
                "plant parts or request an assessment from a "
                "local agricultural expert."
            ),
        ])

    else:
        name = str(
            primary.get("name") or "Unspecified condition"
        )

        if status == "confirmed":
            lines.extend([
                f"Diagnosis: {name}",
                (
                    "The workbook's disease-specific "
                    "confirmation criteria were met."
                ),
            ])

        elif status == "review_required":
            lines.extend([
                f"Leading diagnosis: {name}",
                (
                    "Conflicting or multiple confirmed patterns "
                    "require expert review."
                ),
            ])

        else:
            lines.extend([
                f"Possible diagnosis: {name}",
                (
                    "This is a symptom-based possibility, "
                    "not a confirmed diagnosis."
                ),
            ])

        confidence = primary.get("confidence_pct")

        if confidence is not None:
            lines.append(
                f"Symptom-evidence confidence: {confidence}% "
                "(not a calibrated probability)"
            )
        else:
            lines.append(
                "Symptom-evidence confidence: Insufficient data"
            )

        cause = str(
            primary.get("cause")
            or primary.get("final_diagnosis")
            or ""
        ).strip()

        if cause:
            lines.extend([
                "",
                f"Cause / symptom explanation: {cause}",
            ])

        supporting = primary.get("supporting") or []

        if supporting:
            lines.extend([
                "",
                "Key observed evidence:",
                *[
                    f"- {item}"
                    for item in supporting[:3]
                ],
            ])

        recommendation = str(
            primary.get("recommendation")
            or primary.get("next_steps")
            or ""
        ).strip()

        if recommendation:
            lines.extend([
                "",
                f"Recommendation: {recommendation}",
            ])

    lines.extend([
        "",
        (
            "This is symptom-based decision support, not "
            "laboratory confirmation. Confirm with a soil, "
            "tissue or plant-pathology assessment before "
            "applying fertilisers or pesticides."
        ),
    ])

    return "\n".join(lines)


# ------------------------------------------------------------
# SIMULATION HELPERS
# ------------------------------------------------------------

def _get_disease_value(disease, *field_names):
    for field_name in field_names:

        if isinstance(disease, dict):
            value = disease.get(field_name)
        else:
            value = getattr(
                disease,
                field_name,
                None,
            )

        if value is not None:
            return value

    return None


def _get_simulation_target(kb, target_id):
    disease = kb.diseases.get(target_id)

    if disease is None:
        raise ValueError(
            f"Disease ID {target_id} does not exist "
            "in the knowledge base."
        )

    return disease


def simulated_answer(prompt, target_id, kb):
    """
    Synthetic software-flow test.

    This is not a field diagnosis.
    """

    step = prompt.get("step")

    disease = _get_simulation_target(
        kb,
        target_id,
    )

    if step == 1:
        value = _get_disease_value(
            disease,
            "wilting",
            "wilting_status",
        )

        if value is None:
            raise ValueError(
                f"Disease ID {target_id} has no wilting value."
            )

        return str(value)

    if step == 2:
        value = _get_disease_value(
            disease,
            "growth",
            "growth_status",
        )

        if value is None:
            raise ValueError(
                f"Disease ID {target_id} has no growth value."
            )

        return str(value)

    if step == 3:
        route = _get_disease_value(
            disease,
            "route",
        )

        if route is None:
            raise ValueError(
                f"Disease ID {target_id} has no diagnostic route."
            )

        return str(route)

    if step == 4:
        parts = _get_disease_value(
            disease,
            "parts",
            "plant_parts",
            "dominant_parts",
            "dominant_plant_parts",
        )

        if not parts:
            raise ValueError(
                f"Disease ID {target_id} has no plant-part information."
            )

        if isinstance(parts, str):
            return [
                part.strip()
                for part in parts.split(",")
                if part.strip()
            ]

        return list(parts)

    if step == 5:
        options = [
            _option_value(option)
            for option in prompt.get("options", [])
        ]

        question_id = (
            prompt.get("meta", {}).get("question_id")
        )

        if target_id == 10 and question_id == "G01":
            match = next(
                (
                    option
                    for option in options
                    if "curling" in option.casefold()
                ),
                None,
            )

            if match:
                return match

        if target_id == 10 and question_id == "G03":
            match = next(
                (
                    option
                    for option in options
                    if "patch" in option.casefold()
                ),
                None,
            )

            if match:
                return match

        for option in options:
            if option.casefold() in {
                "not sure",
                "unsure",
            }:
                return option

        return options[-1] if options else "Not sure"

    if step == 6:
        return "skip"

    if step == 7:
        question_disease_id = (
            prompt.get("meta", {}).get("disease_id")
        )

        return (
            "Yes"
            if question_disease_id == target_id
            else "No"
        )

    return "Not sure"


# ------------------------------------------------------------
# IMAGE UPLOAD INPUT
# ------------------------------------------------------------

def request_farmer_image(
    session_id: str,
) -> tuple[str, Optional[dict]]:
    """
    Ask the farmer to provide an image path.

    Returns:
        engine_answer, upload_record

    The image is stored separately.
    No CNN inference is performed here.
    """

    print("\n" + "=" * 75)
    print("OPTIONAL POTATO IMAGE UPLOAD")
    print("=" * 75)

    print(
        "You may upload a photograph of the affected "
        "potato plant, leaf, stem, root or tuber."
    )

    print("\n1. Upload image")
    print("2. Skip image upload")

    while True:

        choice = input(
            "\nSelect an option (1 or 2): "
        ).strip()

        if choice == "2":
            print("Image upload skipped.")
            return "skip", None

        if choice != "1":
            print("Please enter 1 or 2.")
            continue

        image_path = input(
            "\nEnter the complete image file path: "
        ).strip().strip('"').strip("'")

        if not image_path:
            print("Image path cannot be empty.")
            continue

        print(
            "\nThe image will be stored for this "
            "diagnostic session."
        )

        consent = input(
            "Do you consent to storing this image? (yes/no): "
        ).strip().casefold()

        if consent not in {"yes", "y"}:
            print(
                "Consent was not provided. "
                "The image will not be stored."
            )
            return "skip", None

        try:
            upload_record = save_farmer_image(
                image_path=image_path,
                session_id=session_id,
                consent_given=True,
            )

            print("\nImage uploaded successfully.")
            print(
                f"Upload ID: {upload_record['upload_id']}"
            )
            print(
                f"Stored at: {upload_record['storage_path']}"
            )
            print(
                "CNN analysis: Not performed."
            )

            return "provided", upload_record

        except (
            FileNotFoundError,
            ValueError,
            PermissionError,
            OSError,
        ) as exc:

            print(f"\nImage upload failed: {exc}")
            print("Please try again or select Skip.")


# ------------------------------------------------------------
# SAVE RESULT JSON
# ------------------------------------------------------------

def _save_result(
    result: dict,
    output_path: Path,
):
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
            default=str,
        ),
        encoding="utf-8",
    )

    print(
        f"\nResult saved to: {output_path.resolve()}"
    )


# ------------------------------------------------------------
# ATTACH IMAGE TO FINAL COT RESULT
# ------------------------------------------------------------

def attach_image_to_result(
    result: dict,
    upload_record: Optional[dict],
) -> None:
    """
    Attach upload metadata to the result JSON.

    The final CoT diagnosis is used only as a provisional
    organisation label. It is not an expert-verified label.
    """

    if not upload_record:
        return

    primary = result.get("primary_diagnosis") or {}

    diagnosis_name = primary.get("name")

    cot_status = result.get("status")

    try:
        stored_record = attach_cot_diagnosis(
            upload_id=upload_record["upload_id"],
            diagnosis=diagnosis_name,
            cot_status=cot_status,
        )

        result["image_upload"] = stored_record

        result.setdefault("filters", {})

        result["filters"]["image_upload"] = {
            "provided": True,
            "upload_id": upload_record["upload_id"],
            "cnn_analysis_performed": False,
            "expert_verified": False,
            "training_eligible": False,
        }

        print("\nIMAGE STORAGE SUMMARY")
        print("-" * 60)

        print(
            f"Upload ID: {stored_record['upload_id']}"
        )

        print(
            f"CoT diagnosis: "
            f"{stored_record.get('cot_diagnosis') or 'Not established'}"
        )

        print(
            f"Storage status: {stored_record['storage_status']}"
        )

        print(
            f"Image path: {stored_record['storage_path']}"
        )

        print("CNN analysis performed: No")
        print("Expert verified: No")
        print("Eligible for training: No")

    except Exception as exc:

        print(
            "\nWarning: Image storage association failed."
        )

        print(str(exc))

        result["image_upload"] = {
            "upload_id": upload_record["upload_id"],
            "storage_status": "association_failed",
            "error": str(exc),
            "cnn_analysis_performed": False,
            "expert_verified": False,
            "training_eligible": False,
        }


# ------------------------------------------------------------
# MAIN DIAGNOSTIC SESSION
# ------------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Run the potato disease route-first "
            "adaptive Dynamic CoT."
        )
    )

    parser.add_argument(
        "--workbook",
        type=str,
        default=None,
        help="Optional path to the Dynamic CoT Excel workbook.",
    )

    parser.add_argument(
        "--simulate",
        type=int,
        default=None,
        help=(
            "Run a synthetic software-flow simulation "
            "for a disease ID."
        ),
    )

    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print a compact diagnostic trace.",
    )

    parser.add_argument(
        "--full-debug",
        action="store_true",
        help=(
            "Print the full candidate assessment JSON "
            "for developers."
        ),
    )

    parser.add_argument(
        "--json",
        type=str,
        default="diagnostic_result.json",
        help="Output JSON filename.",
    )

    args = parser.parse_args()

    workbook_path = (
        Path(args.workbook)
        if args.workbook
        else None
    )

    kb = (
        KnowledgeBase(workbook_path)
        if workbook_path
        else KnowledgeBase()
    )

    if args.simulate is not None:
        _get_simulation_target(
            kb,
            args.simulate,
        )

    engine = DynamicCOTEngine(kb)

    uploaded_image_record = None

    print("\nPotato Disease Adaptive Diagnostic System")
    print("-" * 75)

    print(
        "Answer according to what you can observe in the field."
    )

    print(
        "For multiple selections, separate choices by commas."
    )

    print(
        "Type 'quit' to stop the diagnostic session."
    )

    print("-" * 75)

    # --------------------------------------------------------
    # DIAGNOSTIC LOOP
    # --------------------------------------------------------

    while True:

        prompt = engine.next_prompt()

        if not prompt:
            print(
                "The engine did not return a prompt."
            )
            break

        if prompt.get("kind") == "done":

            print(
                "\n"
                + render_farmer_result(
                    prompt.get("result")
                    or engine.result
                    or {}
                )
            )

            break

        show_prompt(prompt)

        # ----------------------------------------------------
        # SIMULATION MODE
        # ----------------------------------------------------

        if args.simulate is not None:

            try:
                answer = simulated_answer(
                    prompt,
                    args.simulate,
                    kb,
                )

            except (
                ValueError,
                KeyError,
                AttributeError,
            ) as exc:

                raise SystemExit(
                    f"Simulation configuration error: {exc}"
                ) from exc

            print(
                f"Simulation answer: {answer}"
            )

        # ----------------------------------------------------
        # REAL IMAGE UPLOAD AT STEP 6
        # ----------------------------------------------------

        elif prompt.get("step") == 6:

            answer, uploaded_image_record = (
                request_farmer_image(
                    engine.session_id
                )
            )

        # ----------------------------------------------------
        # NORMAL DIAGNOSTIC QUESTIONS
        # ----------------------------------------------------

        else:

            answer = input(
                "Your answer: "
            ).strip()

            if answer.casefold() in {
                "quit",
                "exit",
            }:

                print(
                    "Diagnostic session stopped."
                )

                return

        # ----------------------------------------------------
        # SUBMIT ANSWER TO DYNAMIC COT ENGINE
        # ----------------------------------------------------

        try:

            engine.submit(answer)

        except ValueError as exc:

            print(
                f"Invalid answer: {exc}"
            )

            print(
                "Please try again."
            )

            continue

    # --------------------------------------------------------
    # FINALIZE RESULT AND IMAGE ASSOCIATION
    # --------------------------------------------------------

    if engine.result is not None:

        attach_image_to_result(
            engine.result,
            uploaded_image_record,
        )

        _save_result(
            engine.result,
            Path(args.json),
        )

        # ----------------------------------------------------
        # COMPACT DEBUG OUTPUT
        # ----------------------------------------------------

        if args.debug or args.full_debug:

            trace = engine.result.get(
                "trace",
                [],
            )

            print(
                "\nDiagnostic trace (compact):"
            )

            for item in trace:

                if item.get("step") == 8:
                    continue

                qid = (
                    item.get("question_id")
                    or item.get("source", "")
                )

                disease_id = item.get(
                    "disease_id"
                )

                suffix = (
                    f" [Disease ID {disease_id}]"
                    if disease_id is not None
                    else ""
                )

                print(
                    f"- Step {item.get('step', '?')} "
                    f"{qid}{suffix}: "
                    f"{item.get('answer', '')}"
                )

        # ----------------------------------------------------
        # FULL DEBUG OUTPUT
        # ----------------------------------------------------

        if args.full_debug:

            print(
                "\nFull candidate assessments "
                "(developer view):"
            )

            print(
                json.dumps(
                    engine.result.get(
                        "candidate_assessments",
                        [],
                    ),
                    indent=2,
                    ensure_ascii=False,
                    default=str,
                )
            )

    else:

        print(
            "\nThe session ended without "
            "a finalized diagnostic result."
        )


if __name__ == "__main__":
    main()
