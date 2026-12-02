"""Route-first, workbook-driven potato Dynamic CoT diagnostic engine.

The Excel workbook remains the source of truth for:
- Disease IDs and route membership
- Disease-specific questions
- Confirmation and rule-out thresholds
- Plant-part mappings
- Diagnostic evidence and next steps

Route I intentionally permits wilting or no wilting. Its workbook disease
rows may contain "Wilting status = No"; that field must not override the
explicit Route I definition when the farmer reports wilting.
"""

from __future__ import annotations

import re
import uuid
from typing import Any, Callable, Optional

from . import config, prompts
from .adaptive_question_selector import AdaptiveQuestionSelector
from .response_logger import ResponseLogger
from .translation_service import normalize_language, translate_text, translate_many


# Keep numeric step IDs compatible with the existing CLI and UI.
STEP_WILTING = 1
STEP_GROWTH = 2
STEP_ROUTE = 3
STEP_PARTS = 4
STEP_GENERAL = 5
STEP_IMAGE = 6
STEP_QUESTIONS = 7
STEP_RESULT = 8

ROUTES = ("I", "II", "III", "IV", "V", "VI")

# Initial disease-specific evidence weights. These are symptom-support
# weights, not scientifically calibrated disease probabilities. A matching
# config.DISEASE_QUESTION_EVIDENCE_WEIGHTS entry overrides these defaults.
_DEFAULT_DISEASE_QUESTION_EVIDENCE_WEIGHTS = {
    9: [
        (("concentric", "target-board", "target board", "ringed"), 3.0),
        (("yellow zone", "yellow halo", "yellow ring"), 2.5),
        (("lower leaves", "bottom upward", "older leaves"), 2.0),
        (("dry up", "drying", "stay hanging", "remain attached"), 1.5),
        (
            (
                "stem lesion",
                "stem lesions",
                "lesions on the stem",
                "lesions on the stems",
                "stem streak",
            ),
            0.5,
        ),
    ],
}

ANSWER_OPTIONS = ["Yes", "No", "Not sure", "Not observable"]

NEUTRAL_ANSWERS = {
    "",
    "not sure",
    "unsure",
    "not observable",
    "unknown",
    "cannot tell",
    "unable to observe",
    "skip",
    "none",
}


# ---------------------------------------------------------------------
# NORMALIZATION AND COMPATIBILITY HELPERS
# ---------------------------------------------------------------------

def _safe_int(value: Any, default: Optional[int] = None) -> Optional[int]:
    try:
        if value is None or str(value).strip() == "":
            return default
        return int(float(value))
    except (TypeError, ValueError, OverflowError):
        return default


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return default


def _norm(value: Any) -> str:
    """Normalize text for comparisons."""
    return re.sub(r"[^a-z0-9]", "", str(value or "").casefold())


def _get(item: Any, *names: str, default=None):
    """Read a value from either a dictionary or an object."""
    for name in names:
        if isinstance(item, dict):
            value = item.get(name)
        else:
            value = getattr(item, name, None)

        if value is not None:
            return value

    return default


def _question_id(question: Any) -> str:
    return str(
        _get(question, "qid", "question_id", "id", default="") or ""
    ).strip()


def _question_text(question: Any) -> str:
    return str(
        _get(question, "text", "question", default="") or ""
    ).strip()


def _question_options(question: Any) -> list:
    options = _get(
        question,
        "options",
        "answer_options",
        "answers",
        default=[],
    )
    return list(options or [])


def _option_value(option: Any) -> str:
    if isinstance(option, dict):
        return str(
            option.get("value", option.get("label", ""))
        ).strip()
    return str(option).strip()


def normalize_choice(value: Any, options: list) -> str:
    """Resolve a farmer's input against the available options.

    Accepts an exact option, a case-insensitive option, or a displayed
    option number such as "1". It does not silently accept an unknown
    answer.
    """
    if isinstance(value, (list, tuple, set)):
        if len(value) != 1:
            raise ValueError("Please select exactly one answer.")
        value = next(iter(value))

    raw = str(value or "").strip()
    if not raw:
        raise ValueError("Please provide an answer.")

    option_values = [_option_value(option) for option in options]
    normalized = {_norm(item): item for item in option_values}

    if raw.isdigit():
        index = int(raw) - 1
        if 0 <= index < len(option_values):
            return option_values[index]

    matched = normalized.get(_norm(raw))
    if matched is not None:
        return matched

    # Accept a route written as "Route I" when the option is "I".
    route_match = re.fullmatch(
        r"(?:route\s*)?([ivx]+)",
        raw.casefold(),
    )
    if route_match:
        route = route_match.group(1).upper()
        matched = normalized.get(_norm(route))
        if matched is not None:
            return matched

    available = ", ".join(option_values)
    raise ValueError(
        f"Invalid answer '{raw}'. Available options: {available}"
    )


def _is_neutral(value: Any) -> bool:
    return _norm(value) in {_norm(x) for x in NEUTRAL_ANSWERS}


# ---------------------------------------------------------------------
# ENGINE
# ---------------------------------------------------------------------

class DynamicCOTEngine:
    """Workbook-driven, route-first adaptive diagnostic engine."""

    def __init__(
        self,
        kb,
        image_classifier: Optional[Callable] = None,
        llm: Optional[Callable] = None,
        logger=None,
    ):
        if kb is None or not getattr(kb, "diseases", None):
            raise ValueError(
                "A loaded KnowledgeBase with disease records is required."
            )

        self.kb = kb
        self.selector = AdaptiveQuestionSelector(kb)
        self.image_classifier = image_classifier
        self.llm = llm
        self.logger = logger if logger is not None else ResponseLogger()
        self.reset()

    # -----------------------------------------------------------------
    # SESSION INITIALIZATION
    # -----------------------------------------------------------------

    def reset(self):
        self.session_id = str(uuid.uuid4())

        self.step = STEP_WILTING

        self.wilting = None
        self.growth = None
        self.route = None
        self.parts = []

        self.candidates = []
        self.initial_candidates = []
        self.question_candidates = []
        self.candidate_ranking = []

        self.general_questions = []
        self.general_answers = {}
        self.general_asked = []

        self.state = {}
        self.pending = None
        self.asked_total = 0

        self.prior = {}
        self.image_hint = None

        self.trace = []
        self.notes = []
        self.result = None
        # Presentation language is session-local; diagnostic values stay canonical.
        self.language = "en"
        self._display_option_map = {}

    # -----------------------------------------------------------------
    # LOGGING
    # -----------------------------------------------------------------

    def _log(self, step, question, answer, effect=""):
        self.trace.append({
            "step": step,
            "question": str(question),
            "answer": str(answer),
            "effect": str(effect),
        })

    def _save_response(
        self,
        question_id,
        source,
        question_text,
        answer,
        before=None,
        after=None,
        status="IN_PROGRESS",
    ):
        """Write an event to the separate response workbook."""
        if not getattr(config, "SAVE_DIAGNOSTIC_RESPONSES", True):
            return

        if self.logger is None:
            return

        try:
            self.logger.log(
                session_id=self.session_id,
                plant_parts=list(self.parts),
                question_id=question_id,
                question_source=source,
                question_text=question_text,
                answer=answer,
                candidates_before=list(before or []),
                candidates_after=list(after or []),
                status=status,
                wilting=self.wilting,
                growth=self.growth,
                route=self.route,
                diagnostic_status=status,
            )
        except Exception as exc:
            # Logging must not interrupt a farmer's diagnostic session.
            self.notes.append(f"Response logging failed: {exc}")

    def _record_answer(
        self,
        step,
        question,
        answer,
        effect="",
        question_id="",
        source="Entry",
        before=None,
        after=None,
    ):
        self._log(step, question, answer, effect)

        self._save_response(
            question_id=question_id,
            source=source,
            question_text=question,
            answer=answer,
            before=before,
            after=after,
        )

    # -----------------------------------------------------------------
    # ROUTE DISCOVERY AND HELP
    # -----------------------------------------------------------------

    def _route_options_from_workbook(self):
        """Read the six route definitions from the loaded workbook."""
        routes = set()

        summary_method = getattr(self.kb, "get_route_summary", None)
        if callable(summary_method):
            try:
                summary = summary_method() or {}
                routes.update(str(key).strip().upper() for key in summary)
            except Exception as exc:
                self.notes.append(
                    f"Could not read route summary: {exc}"
                )

        # Route III may have no disease records but can still be defined
        # in Help_Popups.
        for item in getattr(self.kb, "help_items", []) or []:
            option = _get(item, "option", default="")
            route = str(option or "").strip().upper()
            if route in ROUTES:
                routes.add(route)

        # Only use the known six route identifiers.
        return [route for route in ROUTES if route in routes]

    def _route_help(self, route):
        """Return the route's help-popup content from the workbook."""
        method = getattr(self.kb, "help_for", None)
        if callable(method):
            try:
                result = method(3, route)
                if isinstance(result, dict):
                    return result
                if result is not None and callable(
                    getattr(result, "as_dict", None)
                ):
                    return result.as_dict()
            except Exception as exc:
                self.notes.append(
                    f"Could not load help for Route {route}: {exc}"
                )

        return {}

    def _available_routes(self):
        """Filter route choices using the workbook's entry-route logic.

        The observations narrow route choices; they do not diagnose.
        """
        routes = self._route_options_from_workbook()

        if self.growth == "Stunted/poor":
            allowed = {"I", "II"}
        elif self.growth == "Normal-looking":
            allowed = {"III", "IV", "V", "VI"}
        else:
            allowed = set(ROUTES)

        routes = [route for route in routes if route in allowed]

        if self.wilting == "Yes":
            if self.growth == "Normal-looking":
                # Route III covers wilt/vascular/root/stem rot conditions.
                # Route V is also available because the workbook explicitly
                # includes lightning injury there despite its wilting flag.
                routes = [route for route in routes if route in {"III", "V"}]
            elif self.growth == "Stunted/poor":
                routes = [route for route in routes if route == "I"]

        elif self.wilting == "No":
            routes = [route for route in routes if route != "III"]

        return routes

    def _get_route_candidates(self, route):
        method = getattr(self.kb, "get_diseases_by_route", None)
        if callable(method):
            return list(method(route) or [])

        return sorted(
            disease_id
            for disease_id, disease in self.kb.diseases.items()
            if str(_get(disease, "route", default="")).strip().upper()
            == route
        )

    # -----------------------------------------------------------------
    # ROUTE-AWARE ENTRY FILTERING
    # -----------------------------------------------------------------

    def _filter_by_entry_observations(self, disease_ids):
        """Apply entry observations without contradicting route definitions.

        Important workbook-specific rule:
        Route I is defined as stunted growth, with or without wilting.
        Therefore, the per-disease Wilting status column must not remove
        Route I candidates when the farmer answers "Yes" to wilting.

        For the other routes, the route selection itself encodes the
        relevant wilting/growth combination. This method validates that
        combination but does not reapply contradictory row-level wilting
        metadata to Route I.
        """
        route = str(self.route or "").strip().upper()

        if route not in ROUTES:
            return []

        result = []

        for disease_id in disease_ids:
            disease = self.kb.diseases.get(disease_id)
            if disease is None:
                continue

            disease_route = str(
                _get(disease, "route", default="")
            ).strip().upper()

            if disease_route != route:
                continue

            disease_growth = _norm(
                _get(disease, "growth", "growth_status", default="")
            )

            if self.growth in {"Stunted/poor", "Normal-looking"}:
                if disease_growth and disease_growth != _norm(self.growth):
                    continue

            # Route I explicitly allows wilting Yes OR No.
            if route == "I":
                if self.growth not in {None, "Stunted/poor", "Not sure"}:
                    continue
                result.append(disease_id)
                continue

            # Routes II, IV and VI are no-wilting routes. Route V is
            # allowed with wilting because the workbook assigns lightning
            # injury (ID 32) to Route V while marking its wilting status Yes.
            if route in {"II", "IV", "VI"}:
                if self.wilting == "Yes":
                    continue
                disease_wilting = _norm(
                    _get(disease, "wilting", "wilting_status", default="")
                )
                if disease_wilting and disease_wilting != _norm("No"):
                    continue

            if route == "III" and self.wilting == "No":
                continue

            if route == "V" and self.wilting in {"Yes", "No"}:
                disease_wilting = _norm(
                    _get(disease, "wilting", "wilting_status", default="")
                )
                if disease_wilting and disease_wilting != _norm(self.wilting):
                    continue

            result.append(disease_id)

        return sorted(set(result))

    # -----------------------------------------------------------------
    # PLANT-PART FILTERING
    # -----------------------------------------------------------------

    def _normalize_parts(self, value):
        if isinstance(value, str):
            raw_values = re.split(r"[,;]", value)
        elif isinstance(value, (list, tuple, set)):
            raw_values = list(value)
        else:
            raw_values = [value]

        selected = []
        valid = {
            _norm(item): item
            for item in list(getattr(config, "PART_OPTIONS", []))
            + ["Not sure"]
        }

        for raw in raw_values:
            text = str(raw or "").strip()
            if not text:
                continue

            if text.isdigit():
                index = int(text) - 1
                options = list(getattr(config, "PART_OPTIONS", [])) + [
                    "Not sure"
                ]
                if 0 <= index < len(options):
                    text = options[index]

            match = valid.get(_norm(text))
            if match and match not in selected:
                selected.append(match)

        if not selected:
            raise ValueError(
                "Select at least one affected plant part, or choose Not sure."
            )

        if "Not sure" in selected:
            return ["Not sure"]

        return selected

    def _filter_by_parts(self, disease_ids):
        """Filter only within the already-selected route candidate pool."""
        if not self.parts or "Not sure" in self.parts:
            return list(disease_ids)

        method = getattr(self.kb, "get_diseases_by_plant_parts", None)
        if callable(method):
            try:
                matches = method(
                    self.parts,
                    candidate_ids=disease_ids,
                )
                matching_ids = set(matches or [])
                return [
                    disease_id
                    for disease_id in disease_ids
                    if disease_id in matching_ids
                ]
            except TypeError:
                # Compatibility with an older KB signature.
                pass

        selected = {_norm(part) for part in self.parts}
        result = []

        for disease_id in disease_ids:
            disease = self.kb.diseases.get(disease_id)
            if disease is None:
                continue

            raw_parts = _get(
                disease,
                "parts",
                "plant_parts",
                "dominant_parts",
                default=[],
            )

            if isinstance(raw_parts, str):
                raw_parts = re.split(r"[,;]", raw_parts)

            disease_parts = {_norm(part) for part in (raw_parts or [])}

            if selected.intersection(disease_parts):
                result.append(disease_id)

        return sorted(set(result))

    # -----------------------------------------------------------------
    # PROMPT CREATION
    # -----------------------------------------------------------------

    def set_language(self, language: Optional[str] = None) -> str:
        """Set the language used for displayed prompts and return its code.

        This changes presentation only. Workbook records, question IDs,
        route IDs, accepted answer values, scoring and logging stay canonical.
        """
        self.language = normalize_language(language)
        return self.language

    def _localize_help(self, value):
        """Translate human-readable help fields while preserving file paths/IDs."""
        if isinstance(value, list):
            return [self._localize_help(item) for item in value]
        if not isinstance(value, dict):
            return value

        output = dict(value)
        translatable_keys = {
            "title",
            "text_help",
            "image_help",
            "next",
            "step_name",
            "description",
            "message",
        }
        for key in translatable_keys:
            if isinstance(output.get(key), str) and output[key].strip():
                output[key] = translate_text(output[key], self.language)

        # Route help is a dictionary keyed by stable route identifiers.
        for key, item in list(output.items()):
            if isinstance(item, (dict, list)):
                output[key] = self._localize_help(item)
        return output

    def _localize_prompt(self, prompt):
        """Translate display fields and retain a reversible answer-value map."""
        self._display_option_map = {}
        if self.language == "en":
            prompt["meta"]["language"] = "en"
            return prompt

        original_text = prompt.get("text", "")
        prompt["meta"]["canonical_text"] = original_text
        prompt["text"] = translate_text(original_text, self.language)

        original_step_name = prompt.get("step_name", "")
        if original_step_name:
            prompt["step_name"] = translate_text(
                original_step_name, self.language
            )

        displayed_options = []
        for option in prompt.get("options", []):
            if isinstance(option, dict):
                item = dict(option)
                canonical_value = _option_value(option)
                original_label = str(
                    option.get("label", canonical_value) or canonical_value
                )
                translated_label = translate_text(
                    original_label, self.language
                )
                item["label"] = translated_label
                # Keep stable values for UI components that submit option.value.
                if "value" not in item:
                    item["value"] = canonical_value
                displayed_options.append(item)
                self._display_option_map[_norm(translated_label)] = canonical_value
                self._display_option_map[_norm(canonical_value)] = canonical_value
            else:
                canonical_value = str(option)
                translated_value = translate_text(
                    canonical_value, self.language
                )
                displayed_options.append(translated_value)
                self._display_option_map[_norm(translated_value)] = canonical_value
                self._display_option_map[_norm(canonical_value)] = canonical_value

        prompt["options"] = displayed_options
        prompt["meta"]["help"] = self._localize_help(
            prompt["meta"].get("help")
        )
        if "help_by_option" in prompt["meta"]:
            prompt["meta"]["help_by_option"] = self._localize_help(
                prompt["meta"]["help_by_option"]
            )
        if "routes" in prompt["meta"]:
            prompt["meta"]["routes"] = self._localize_help(
                prompt["meta"]["routes"]
            )
        prompt["meta"]["language"] = self.language
        return prompt

    def _canonicalize_submission(self, value):
        """Map translated labels back to the original workbook answer values."""
        if isinstance(value, (list, tuple, set)):
            return [
                self._display_option_map.get(_norm(item), item)
                for item in value
            ]
        return self._display_option_map.get(_norm(value), value)

    def _prompt(self, step, kind, text, options=None, meta=None):
        prompt = {
            "step": step,
            "step_name": prompts.STEP_TITLES.get(
                step,
                "Diagnostic question",
            ),
            "kind": kind,
            "text": text,
            "options": list(options or []),
            "meta": dict(meta or {}),
        }
        return self._localize_prompt(prompt)

    def _workbook_help_for(self, step, *option_keys):
        """
        Return workbook help for the given step and one of the supplied keys.

        Matching is exact after normalization. This prevents unrelated help
        entries from being displayed for a question or plant-part option.
        """
        help_items = getattr(self.kb, "help_items", []) or []
        wanted = {_norm(key) for key in option_keys if str(key or "").strip()}

        if not wanted:
            return {}

        for item in help_items:
            item_step = _safe_int(_get(item, "step", default=None), None)
            item_option = _norm(_get(item, "option", default=""))
            if item_step == step and item_option in wanted:
                as_dict = getattr(item, "as_dict", None)
                if callable(as_dict):
                    data = as_dict()
                elif isinstance(item, dict):
                    data = dict(item)
                else:
                    data = {
                        "title": _get(item, "title", default=""),
                        "text_help": _get(item, "text_help", default=""),
                        "image_file": _get(item, "image_file", default=""),
                        "image_help": _get(item, "image_help", default=""),
                        "next": _get(item, "next", default=""),
                    }
                return data

        return {}

    def _workbook_help_map(self, step, options):
        """Build an option-to-help map using only matching workbook rows."""
        output = {}
        for option in options:
            value = _option_value(option)
            help_data = self._workbook_help_for(step, value)
            if help_data:
                output[value] = help_data
        return output

    def next_prompt(self, language: Optional[str] = None):
        """Return the current prompt without consuming an answer.

        Pass a language code/name to localize this prompt, or call
        set_language() once when the diagnostic session starts.
        """
        if language is not None:
            self.set_language(language)
        if self.step == STEP_RESULT:
            result_text = prompts.render_result(self.result)
            return {
                "step": STEP_RESULT,
                "step_name": prompts.STEP_TITLES[STEP_RESULT],
                "kind": "done",
                "text": result_text,
                "options": [],
                "result": self.result,
            }

        if self.step == STEP_WILTING:
            return self._prompt(
                STEP_WILTING,
                "single",
                prompts.WILTING_PROMPT,
                prompts.WILTING_OPTIONS,
                {
                    "help_enabled": True,
                    "help": prompts.entry_help_payload(self.kb, STEP_WILTING),
                },
            )

        if self.step == STEP_GROWTH:
            return self._prompt(
                STEP_GROWTH,
                "single",
                prompts.GROWTH_PROMPT,
                prompts.GROWTH_OPTIONS,
                {
                    "help_enabled": True,
                    "help": prompts.entry_help_payload(self.kb, STEP_GROWTH),
                },
            )

        if self.step == STEP_ROUTE:
            routes = self._available_routes()
            help_data = {
                route: self._route_help(route)
                for route in routes
            }

            route_options = [
                {
                    "value": route,
                    "label": route,
                    "help": help_data.get(route),
                }
                for route in routes
            ]

            return self._prompt(
                STEP_ROUTE,
                "single",
                prompts.ROUTE_PROMPT,
                route_options,
                {
                    "routes": help_data,
                    "help": help_data,
                    "wilting": self.wilting,
                    "growth": self.growth,
                },
            )

        if self.step == STEP_PARTS:
            part_options = (
                list(getattr(config, "PART_OPTIONS", []))
                + ["Not sure"]
            )
            return self._prompt(
                STEP_PARTS,
                "multi",
                prompts.PARTS_PROMPT,
                part_options,
                {
                    "route": self.route,
                    "help_by_option": self._workbook_help_map(
                        STEP_PARTS,
                        part_options,
                    ),
                },
            )

        if self.step == STEP_GENERAL:
            question = self._next_general_question()

            if question is None:
                self.step = STEP_IMAGE
                return self.next_prompt()

            question_id = _question_id(question)
            question_text = _question_text(question)
            help_data = self._workbook_help_for(
                STEP_GENERAL,
                question_id,
                question_text,
            )

            return self._prompt(
                STEP_GENERAL,
                "single",
                question_text,
                _question_options(question),
                {
                    "question_id": question_id,
                    "feature_tag": _get(
                        question,
                        "feature_tag",
                        default="",
                    ),
                    "question_type": "general",
                    "help": help_data,
                },
            )

        if self.step == STEP_IMAGE:
            image_help = self._workbook_help_for(
                STEP_IMAGE,
                "Upload image",
                "Image",
                "Optional image",
            )
            return self._prompt(
                STEP_IMAGE,
                "text",
                prompts.IMAGE_PROMPT,
                ["Upload image", "Skip"],
                {
                    "optional": True,
                    "help": image_help,
                },
            )

        if self.step == STEP_QUESTIONS:
            if self.pending is None:
                self._advance()

            if self.step == STEP_RESULT:
                return self.next_prompt()

            if self.pending is None:
                self._finalize()
                return self.next_prompt()

            item = self.pending
            question_id = item.get("question_id", "")
            question_text = item.get("question", "")
            help_data = self._workbook_help_for(
                STEP_QUESTIONS,
                question_id,
                question_text,
            )

            return self._prompt(
                STEP_QUESTIONS,
                "single",
                question_text,
                ANSWER_OPTIONS,
                {
                    "question_id": question_id,
                    "disease_id": item["disease_id"],
                    "disease_name": item["disease_name"],
                    "question_number": item["question_number"],
                    "feature_tag": item.get("feature_tag", ""),
                    "score": item.get("score", 0),
                    "plant_part": item.get("plant_part", ""),
                    "part_weight": item.get("part_weight", 1.0),
                    "question_type": "disease_specific",
                    "help": help_data,
                },
            )

        raise RuntimeError(f"Invalid diagnostic step: {self.step}")


    # -----------------------------------------------------------------
    # SUBMISSION DISPATCH
    # -----------------------------------------------------------------

    def submit(self, value):
        """Submit one answer for the current diagnostic step.

        Values selected from translated labels are converted back to their
        original workbook values before any diagnostic filtering or logging.
        """
        value = self._canonicalize_submission(value)
        if self.step == STEP_RESULT:
            raise ValueError(
                "The diagnostic session is finished. Call reset() to start again."
            )

        if self.step == STEP_WILTING:
            answer = normalize_choice(value, prompts.WILTING_OPTIONS)
            self.wilting = answer

            self._record_answer(
                STEP_WILTING,
                prompts.WILTING_PROMPT,
                answer,
                "Entry observation recorded.",
                source="Wilting",
            )
            self.step = STEP_GROWTH
            return

        if self.step == STEP_GROWTH:
            answer = normalize_choice(value, prompts.GROWTH_OPTIONS)
            self.growth = answer

            self._record_answer(
                STEP_GROWTH,
                prompts.GROWTH_PROMPT,
                answer,
                "Entry observation recorded; route choices narrowed.",
                source="Growth",
            )

            if not self._available_routes():
                self._finalize(
                    status="inconclusive",
                    message=prompts.INCONCLUSIVE,
                )
            else:
                self.step = STEP_ROUTE
            return

        if self.step == STEP_ROUTE:
            available = self._available_routes()
            answer = normalize_choice(value, available).upper()
            self.route = answer

            help_data = self._route_help(answer)
            help_text = (
                help_data.get("text_help")
                or help_data.get("text")
                or ""
            )
            if help_text:
                self.notes.append(
                    f"{help_data.get('title') or 'Route ' + answer}: "
                    f"{help_text}"
                )

            route_candidates = self._get_route_candidates(answer)
            route_candidates = self._filter_by_entry_observations(
                route_candidates
            )

            self.initial_candidates = list(route_candidates)
            self.candidates = list(route_candidates)

            self._record_answer(
                STEP_ROUTE,
                prompts.ROUTE_PROMPT,
                answer,
                (
                    f"Route {answer} selected. "
                    f"{len(route_candidates)} candidate(s) remain. "
                    "Route selection is not a diagnosis."
                ),
                source="Route",
                before=self._all_disease_ids(),
                after=route_candidates,
            )

            if not route_candidates:
                if answer == "III":
                    self._finalize(
                        status="out_of_scope",
                        message=prompts.ROUTE_EMPTY,
                    )
                else:
                    self._finalize(
                        status="out_of_scope",
                        message=prompts.NO_CANDIDATES,
                    )
                return

            self.step = STEP_PARTS
            return

        if self.step == STEP_PARTS:
            selected = self._normalize_parts(value)
            before = list(self.candidates)

            self.parts = selected
            self.candidates = self._filter_by_parts(before)

            self._record_answer(
                STEP_PARTS,
                prompts.PARTS_PROMPT,
                ", ".join(selected),
                (
                    f"{len(before)} route candidate(s) narrowed to "
                    f"{len(self.candidates)} by plant-part selection."
                ),
                source="Plant parts",
                before=before,
                after=self.candidates,
            )

            if not self.candidates:
                self._finalize(
                    status="out_of_scope",
                    message=prompts.NO_CANDIDATES,
                )
                return

            self._load_general_questions()
            self.step = (
                STEP_GENERAL
                if self.general_questions
                else STEP_IMAGE
            )
            return

        if self.step == STEP_GENERAL:
            self._handle_general_answer(value)
            return

        if self.step == STEP_IMAGE:
            self._handle_image(value)
            self._start_disease_questions()
            return

        if self.step == STEP_QUESTIONS:
            answer = normalize_choice(value, ANSWER_OPTIONS)
            self._handle_disease_answer(answer)
            return

        raise RuntimeError(
            f"Cannot accept an answer at diagnostic step {self.step}."
        )

    # -----------------------------------------------------------------
    # GENERAL QUESTIONS
    # -----------------------------------------------------------------

    def _load_general_questions(self):
        method = getattr(self.kb, "get_general_questions", None)

        if not callable(method):
            self.general_questions = []
            return

        try:
            questions = method(
                self.parts,
                candidate_ids=self.candidates,
            )
        except TypeError:
            questions = method(self.parts)

        self.general_questions = list(questions or [])
        self.general_asked = []
        self.general_answers = {}

    def _selector_context_answers(self):
        """Include entry observations when ranking, without storing them as G answers."""
        context = dict(self.general_answers)
        if self.growth:
            context["__ENTRY_GROWTH__"] = self.growth
        if self.wilting:
            context["__ENTRY_WILTING__"] = self.wilting
        return context

    def _next_general_question(self):
        if not self.general_questions:
            return None

        configured_maximum = _safe_int(
            getattr(config, "MAX_GENERAL_QUESTIONS", 2),
            2,
        )
        maximum = min(max(1, configured_maximum), 2)
        if len(self.general_asked) >= maximum:
            return None

        ranked = []
        method = getattr(
            self.selector,
            "rank_general_questions",
            None,
        )

        if callable(method):
            try:
                ranked = method(
                    selected_parts=self.parts,
                    candidates=self.candidates,
                    general_answers=self._selector_context_answers(),
                    answered_question_ids=self.general_asked,
                ) or []
            except Exception as exc:
                self.notes.append(
                    f"General-question ranking failed; "
                    f"using workbook order: {exc}"
                )

        lookup = {
            _question_id(question): question
            for question in self.general_questions
            if _question_id(question)
        }

        minimum_score = float(
            getattr(config, "GENERAL_QUESTION_MIN_SCORE", 0.15)
        )
        for item in ranked:
            qid = _question_id(item)
            score = _safe_float(_get(item, "score", default=0.0), 0.0)
            if (
                qid
                and qid not in self.general_asked
                and qid in lookup
                and score >= minimum_score
            ):
                return lookup[qid]

        # No fallback to workbook order: low-value questions are skipped.
        return None

    def _handle_general_answer(self, value):
        question = self._next_general_question()
        if question is None:
            self.step = STEP_IMAGE
            return

        qid = _question_id(question)
        text = _question_text(question)
        options = _question_options(question)

        if not qid or not text:
            raise ValueError(
                "A general workbook question is missing its ID or text."
            )

        if qid in self.general_asked:
            raise ValueError(
                f"General question {qid} has already been answered."
            )

        answer = normalize_choice(value, options)
        before = list(self.candidates)

        self.general_asked.append(qid)
        self.general_answers[qid] = answer

        self._record_answer(
            STEP_GENERAL,
            text,
            answer,
            (
                "General symptom context only. "
                "It does not independently confirm or rule out a disease."
            ),
            question_id=qid,
            source="General",
            before=before,
            after=before,
        )

        configured_maximum = _safe_int(
            getattr(config, "MAX_GENERAL_QUESTIONS", 2),
            2,
        )
        maximum = min(max(1, configured_maximum), 2)

        if (
            len(self.general_asked) >= maximum
            or len(self.general_asked) >= len(self.general_questions)
        ):
            self.step = STEP_IMAGE

    # -----------------------------------------------------------------
    # OPTIONAL IMAGE EVIDENCE
    # -----------------------------------------------------------------

    def _handle_image(self, value):
        """Accept optional image evidence without making it diagnostic proof."""
        if isinstance(value, dict):
            image_input = (
                value.get("file")
                or value.get("image")
                or value.get("path")
                or value.get("image_path")
            )
        else:
            image_input = value

        if image_input is None:
            self._record_answer(
                STEP_IMAGE,
                prompts.IMAGE_PROMPT,
                "skip",
                "No image supplied.",
                source="Image",
                before=self.candidates,
                after=self.candidates,
            )
            return

        if isinstance(image_input, str) and _norm(image_input) in {
            "skip", "no", "none", ""
        }:
            self._record_answer(
                STEP_IMAGE,
                prompts.IMAGE_PROMPT,
                "skip",
                "No image supplied.",
                source="Image",
                before=self.candidates,
                after=self.candidates,
            )
            return

        if self.image_classifier is None:
            self.image_hint = {
                "provided": True,
                "classifier_available": False,
                "supporting_only": True,
            }
            self.notes.append(
                "An image was supplied, but no image classifier is connected."
            )
            self._record_answer(
                STEP_IMAGE,
                prompts.IMAGE_PROMPT,
                "provided",
                "No image classifier was available; no disease inference was made.",
                source="Image",
                before=self.candidates,
                after=self.candidates,
            )
            return

        try:
            predictions = self.image_classifier(image_input) or {}

            if not isinstance(predictions, dict):
                raise ValueError(
                    "The image classifier must return a dictionary."
                )

            if "label" in predictions:
                prediction_items = [(
                    str(predictions.get("label") or ""),
                    _safe_float(
                        predictions.get(
                            "score",
                            predictions.get("confidence", 0.0),
                        )
                    ),
                )]
            else:
                prediction_items = [
                    (str(label), _safe_float(score))
                    for label, score in predictions.items()
                    if isinstance(score, (int, float))
                ]

            accepted = {}
            for label, score in prediction_items:
                disease_id = self.kb.find_by_label(label)

                # Image predictions outside the selected route/part
                # candidate pool are ignored.
                if disease_id not in self.candidates:
                    continue

                accepted[disease_id] = max(
                    accepted.get(disease_id, 0.0),
                    min(max(score, 0.0), 1.0),
                )

            self.prior.update(accepted)
            self.image_hint = {
                "provided": True,
                "matched_candidates": accepted,
                "supporting_only": True,
            }

            self._record_answer(
                STEP_IMAGE,
                prompts.IMAGE_PROMPT,
                "provided",
                (
                    f"{len(accepted)} image label(s) matched current candidates. "
                    "Image evidence is supporting only."
                ),
                source="Image",
                before=self.candidates,
                after=self.candidates,
            )

        except Exception as exc:
            self.image_hint = {
                "provided": True,
                "processing_error": str(exc),
                "supporting_only": True,
            }
            self.notes.append(f"Image classification failed: {exc}")
            self._record_answer(
                STEP_IMAGE,
                prompts.IMAGE_PROMPT,
                "provided",
                f"Image processing failed: {exc}",
                source="Image",
                before=self.candidates,
                after=self.candidates,
            )

    # -----------------------------------------------------------------
    # DISEASE-SPECIFIC QUESTION STATES
    # -----------------------------------------------------------------

    
    def _start_disease_questions(self):
        """
        Rank route/plant-part-compatible diseases and create a limited
        disease-specific question pool.
    
        Keep all compatible candidates separately for transparency.
        Only the top-ranked candidates enter the adaptive question pool.
        """
    
        # Rank all compatible candidates using the existing selector.
        try:
            self.candidate_ranking = self.selector.rank_candidate_diseases(
                self.candidates,
                self._selector_context_answers()
            ) or []
    
        except Exception as exc:
            self.notes.append(
                f"Candidate ranking failed; using route order: {exc}"
            )
            self.candidate_ranking = [
                {"disease_id": disease_id, "score": 0.0}
                for disease_id in self.candidates
            ]
    
        # Extract valid disease IDs in ranking order.
        ranked_ids = []
    
        for item in self.candidate_ranking:
            disease_id = _safe_int(
                _get(item, "disease_id", default=None),
                -1
            )
    
            if (
                disease_id in self.candidates
                and disease_id in self.kb.diseases
                and disease_id not in ranked_ids
            ):
                ranked_ids.append(disease_id)
    
        # Include any compatible candidates missing from the ranking.
        for disease_id in self.candidates:
            if disease_id not in ranked_ids:
                ranked_ids.append(disease_id)
    
        # Configurable maximum question candidates.
        configured_limit = _safe_int(
            getattr(config, "MAX_QUESTION_CANDIDATES", 2),
            2
        )
    
        candidate_limit = max(1, configured_limit or 2)
    
        # Limit only the adaptive question pool.
        self.question_candidates = ranked_ids[:candidate_limit]
    
        if not self.question_candidates:
            self._finalize(
                status="inconclusive",
                message=prompts.INCONCLUSIVE
            )
            return
    
        # Initialize disease-specific evidence states.
        self.state = {
            disease_id: {
                "yes": 0,
                "no": 0,
                "unsure": 0,
                "asked": [],
                "answers": {},
                "question_meta": {},
                "confirmed": False,
                "ruled_out": False,
                "stalled": False,
            }
            for disease_id in self.question_candidates
        }
    
        self.asked_total = 0
        self.pending = None
        self.step = STEP_QUESTIONS
    
        self._advance()
    
    
    def _alive(self):
        return [
            disease_id
            for disease_id in (self.question_candidates or self.candidates)
            if disease_id in self.state
            and not self.state[disease_id]["confirmed"]
            and not self.state[disease_id]["ruled_out"]
            and not self.state[disease_id]["stalled"]
        ]

    def _score(self, disease_id):
        state = self.state[disease_id]
        no_penalty = _safe_float(
            getattr(config, "NO_PENALTY", 0.5),
            0.5,
        )
        return (
            state["yes"]
            - no_penalty * state["no"]
        )

    def _advance(self):
        """Choose the next high-value unanswered question.

        A candidate with one or more positive disease-specific observations
        receives a focused follow-up sequence. The engine only switches to
        another candidate when the positive candidate is confirmed, ruled out,
        or has no remaining eligible questions.
        """
        if self.step == STEP_RESULT:
            return

        self.pending = None

        # Keep the farmer interaction short. Old config files may still
        # contain MAX_QUESTIONS=10 / MAX_ADAPTIVE_QUESTIONS=12; clamp those
        # legacy values so they cannot silently restore long interviews.
        configured_max = _safe_int(
            getattr(config, "MAX_QUESTIONS", 4), 4
        ) or 4
        hard_max = _safe_int(
            getattr(config, "MAX_ADAPTIVE_QUESTIONS", 5), 5
        ) or 5
        base_maximum = min(4, max(3, configured_max))
        hard_maximum = min(5, max(base_maximum, hard_max))

        # A fifth question is allowed only when a leading candidate already
        # has at least two Yes answers and at least one neutral answer. This
        # is a targeted clarification, not a default extension.
        needs_one_clarification = any(
            not state.get("confirmed")
            and not state.get("ruled_out")
            and state.get("yes", 0) >= 2
            and (
                state.get("unsure", 0) >= 1
                or state.get("yes", 0) <= state.get("no", 0)
            )
            for state in self.state.values()
        )
        maximum = (
            hard_maximum
            if self.asked_total >= base_maximum and needs_one_clarification
            else base_maximum
        )

        if self.asked_total >= maximum:
            self.notes.append(
                f"Stopped after {maximum} disease-specific questions "
                "(short adaptive limit)."
            )
            self._finalize()
            return

        confirmed_now = [
            disease_id for disease_id, state in self.state.items()
            if state.get("confirmed") and not state.get("ruled_out")
        ]
        if confirmed_now:
            self._finalize()
            return

        alive = self._alive()
        if not alive:
            self._finalize()
            return

        try:
            ranked = self.selector.rank_questions(
                candidates=alive,
                states=self.state,
                general_answers=self._selector_context_answers(),
                prior=self.prior,
                selected_parts=self.parts,
            ) or []
        except Exception as exc:
            self.notes.append(f"Disease-question ranking failed: {exc}")
            ranked = []

        # Critical adaptive rule: after a disease-specific Yes, ask its
        # remaining discriminating questions before spending the budget on
        # unrelated candidates. If multiple candidates have positive evidence,
        # rank questions among those candidates only.
        positive_focus_ids = {
            disease_id for disease_id in alive
            if self.state.get(disease_id, {}).get("yes", 0) > 0
        }
        if positive_focus_ids:
            focused = [
                item for item in ranked
                if _safe_int(_get(item, "disease_id", default=None), -1)
                in positive_focus_ids
            ]
            if focused:
                ranked = focused

        for item in ranked:
            disease_id = _safe_int(
                _get(item, "disease_id", default=None), -1
            )
            if disease_id not in alive or disease_id not in self.state:
                continue

            question_id = str(
                _get(item, "question_id", "qid", default="") or ""
            ).strip()
            question_text = str(
                _get(item, "question", "text", default="") or ""
            ).strip()

            if not question_id or not question_text:
                continue
            if question_id in self.state[disease_id]["asked"]:
                continue

            disease = self.kb.diseases[disease_id]
            self.pending = {
                "disease_id": disease_id,
                "disease_name": str(
                    _get(item, "disease_name", default=disease.name)
                ),
                "question_id": question_id,
                "question": question_text,
                "question_number": _safe_int(
                    _get(item, "question_number", "number", default=0), 0
                ),
                "feature_tag": _get(item, "feature_tag", default=""),
                "score": _safe_float(_get(item, "score", default=0.0)),
                "plant_part": _get(item, "plant_part", default=""),
                "part_weight": _safe_float(
                    _get(item, "part_weight", default=1.0), 1.0
                ),
            }
            return

        self._finalize()

    def _rule_out_threshold_reached(self, disease_id, disease, state, threshold):
        """Apply the workbook rule-out threshold without false exclusion.

        Magnesium deficiency has two defining questions in this workbook:
        (1) older/lower leaves pale or yellow while young leaves remain green;
        (2) yellowing between veins while veins remain green.
        The other questions are supporting/variable symptoms. Two No answers
        to secondary questions must not rule out magnesium when either core
        symptom is positive or has not been checked.
        """
        if threshold is None or threshold < 1:
            return False

        disease_name = str(_get(disease, "name", default="") or "").casefold()
        if "magnesium" in disease_name:
            core_question_ids = set()
            for question in getattr(disease, "questions", []) or []:
                text = _question_text(question).casefold()
                is_age_chlorosis = (
                    "older" in text and "young" in text
                    and ("pale" in text or "yellow" in text)
                )
                is_interveinal = (
                    "yellowing between the veins" in text
                    or "yellowing between veins" in text
                    or ("interveinal" in text and "yellow" in text)
                )
                if is_age_chlorosis or is_interveinal:
                    core_question_ids.add(_question_id(question))

            core_no = sum(
                1 for qid in core_question_ids
                if state.get("answers", {}).get(qid) == "No"
            )
            # Require both hallmark questions to be observed absent.
            return len(core_question_ids) >= 2 and core_no >= 2

        return state.get("no", 0) >= threshold

    def _handle_disease_answer(self, answer):
        item = self.pending
        if not item:
            self._advance()
            return

        disease_id = item["disease_id"]
        if disease_id not in self.state:
            self.pending = None
            self._advance()
            return

        state = self.state[disease_id]
        question_id = item["question_id"]

        if question_id in state["asked"]:
            self.pending = None
            self._advance()
            return

        before = list(self._alive())

        state["asked"].append(question_id)
        state["answers"][question_id] = answer
        state.setdefault("question_meta", {})[question_id] = {
            "text": item.get("question", ""),
            "plant_part": item.get("plant_part", ""),
            "feature_tag": item.get("feature_tag", ""),
            "part_weight": item.get("part_weight", 1.0),
        }

        if answer == "Yes":
            state["yes"] += 1
        elif answer == "No":
            state["no"] += 1
        else:
            # Not sure and Not observable are neutral.
            state["unsure"] += 1

        self.asked_total += 1

        disease = self.kb.diseases[disease_id]

        # Do not use a permissive fallback such as 1. A missing or invalid
        # workbook threshold must never create an accidental diagnosis.
        confirm_threshold = _safe_int(
            _get(disease, "confirm_yes", default=None),
            None,
        )
        rule_out_threshold = _safe_int(
            _get(disease, "rule_out_no", default=None),
            None,
        )

        if confirm_threshold is None or confirm_threshold < 1:
            self.notes.append(
                f"Disease ID {disease_id} has no valid confirmation "
                "threshold; it cannot be confirmed by this session."
            )

        if rule_out_threshold is None or rule_out_threshold < 1:
            self.notes.append(
                f"Disease ID {disease_id} has no valid rule-out "
                "threshold; it cannot be ruled out by this session."
            )

        if self._rule_out_threshold_reached(
            disease_id, disease, state, rule_out_threshold
        ):
            state["ruled_out"] = True

        elif (
            confirm_threshold is not None
            and confirm_threshold > 0
            and state["yes"] >= confirm_threshold
        ):
            state["confirmed"] = True

        effect = (
            "CONFIRMED BY WORKBOOK YES THRESHOLD"
            if state["confirmed"]
            else "RULED OUT BY WORKBOOK NO THRESHOLD"
            if state["ruled_out"]
            else "STILL POSSIBLE"
        )

        self._log(
            STEP_QUESTIONS,
            item["question"],
            answer,
            (
                f"{disease.name}: {state['yes']} Yes, "
                f"{state['no']} No, {state['unsure']} neutral. {effect}"
            ),
        )

        self.trace[-1]["question_id"] = question_id
        self.trace[-1]["disease_id"] = disease_id
        self.trace[-1]["feature_tag"] = item.get("feature_tag", "")

        after = list(self._alive())
        self._save_response(
            question_id=question_id,
            source="Disease-specific",
            question_text=item["question"],
            answer=answer,
            before=before,
            after=after,
        )

        self.pending = None

        # Re-rank immediately after every disease-specific answer.
        self._advance()

    # -----------------------------------------------------------------
    # DIAGNOSIS FORMATTING
    # -----------------------------------------------------------------

    def _question_evidence_weight(
        self,
        disease_id,
        question_text,
        plant_part="",
    ):
        """Return a symptom-evidence weight for one disease question.

        Disease-specific keyword rules are used when available. The
        configurable rules in config.py override the built-in initial rules.
        Plant-part and question-ranking weights are deliberately not reused
        as diagnostic evidence weights.

        These weights produce a weighted symptom-support score, not a
        calibrated probability of disease.
        """
        text = str(question_text or "").casefold()

        configured_weights = getattr(
            config,
            "DISEASE_QUESTION_EVIDENCE_WEIGHTS",
            {},
        ) or {}

        rules = configured_weights.get(
            disease_id,
            configured_weights.get(str(disease_id)),
        )

        if rules is None:
            rules = _DEFAULT_DISEASE_QUESTION_EVIDENCE_WEIGHTS.get(
                disease_id,
                _DEFAULT_DISEASE_QUESTION_EVIDENCE_WEIGHTS.get(
                    str(disease_id),
                    [],
                ),
            )

        for rule in rules:
            try:
                keywords, weight = rule
            except (TypeError, ValueError):
                continue

            if any(
                str(keyword).casefold() in text
                for keyword in keywords
            ):
                try:
                    return max(0.0, float(weight))
                except (TypeError, ValueError, OverflowError):
                    continue

        return max(
            0.0,
            _safe_float(
                getattr(
                    config,
                    "DEFAULT_QUESTION_EVIDENCE_WEIGHT",
                    1.0,
                ),
                1.0,
            ),
        )

    def _diagnosis(self, disease_id):
        """Build one candidate assessment from workbook-authored evidence."""
        disease = self.kb.diseases[disease_id]
        state = self.state[disease_id]

        question_lookup = {
            _question_id(question): _question_text(question)
            for question in (getattr(disease, "questions", []) or [])
            if _question_id(question)
        }
        question_meta = state.get("question_meta", {})
        weighted_positive = 0.0
        weighted_negative = 0.0
        supporting = []
        against = []

        for question_id, answer in state["answers"].items():
            question_id = str(question_id)
            metadata = question_meta.get(question_id, {})
            question_text = (
                metadata.get("text") or question_lookup.get(question_id, "")
            )
            weight = self._question_evidence_weight(
                disease_id=disease_id,
                question_text=question_text,
                plant_part=metadata.get("plant_part", ""),
            )
            if answer == "Yes":
                weighted_positive += weight
                if question_text:
                    supporting.append(question_text)
            elif answer == "No":
                weighted_negative += weight
                if question_text:
                    against.append(question_text)

        weighted_observed = weighted_positive + weighted_negative
        answered = len(state["asked"])
        observed = state["yes"] + state["no"]
        total_questions = len(getattr(disease, "questions", []) or [])
        confirm_threshold = max(
            1, _safe_int(_get(disease, "confirm_yes", default=1), 1) or 1
        )

        if weighted_observed > 0:
            support_ratio = weighted_positive / weighted_observed
            coverage_factor = min(1.0, observed / confirm_threshold)
            confidence = round(100.0 * support_ratio * coverage_factor)
        else:
            confidence = None

        if state["confirmed"]:
            evidence_status = "confirmed"
        elif state["ruled_out"]:
            evidence_status = "ruled_out"
        elif state["yes"] > 0:
            evidence_status = "possible"
        else:
            evidence_status = "insufficient"

        # The workbook's final-diagnosis field is the authoritative source
        # for the condition description/cause explanation. Do not invent a
        # pathogen or agronomic cause not present in the workbook.
        cause = str(getattr(disease, "final_diagnosis", "") or "").strip()
        recommendation = str(getattr(disease, "next_steps", "") or "").strip()

        return {
            "disease_id": disease_id,
            "id": disease_id,
            "name": disease.name,
            "route": disease.route,
            "yes": state["yes"],
            "no": state["no"],
            "not_sure": state["unsure"],
            "questions_answered": answered,
            "total_questions": total_questions,
            "confidence_pct": confidence,
            "confidence_label": (
                f"{confidence}% symptom evidence support"
                if confidence is not None
                else "Insufficient observable evidence"
            ),
            "confidence_available": confidence is not None,
            "confidence_interpretation": (
                "A symptom-evidence support index, not a calibrated probability "
                "or laboratory-confirmed diagnostic accuracy."
            ),
            "weighted_positive": round(weighted_positive, 2),
            "weighted_negative": round(weighted_negative, 2),
            "weighted_observed": round(weighted_observed, 2),
            "question_coverage_pct": (
                round(100.0 * answered / total_questions)
                if total_questions else 0
            ),
            "observable_answers": observed,
            "evidence_strength": (
                "insufficient" if confidence is None
                else "strong" if confidence >= 85
                else "moderate" if confidence >= 65
                else "limited" if confidence >= 40
                else "weak"
            ),
            "supporting": supporting,
            "against": against,
            "cause": cause,
            "final_diagnosis": cause,
            "recommendation": recommendation,
            "next_steps": recommendation,
            "confused_with": list(getattr(disease, "confused_with", []) or []),
            "image_hint": round(self.prior.get(disease_id, 0.0), 3),
            "evidence_status": evidence_status,
        }

    def _finalize(self, status=None, message=None):
        """Create exactly one primary diagnosis; never list alternatives.

        A disease is labelled confirmed only when its Excel confirmation
        threshold was reached. Otherwise the leading candidate is reported
        as most likely / not confirmed, or inconclusive if evidence is absent.
        """
        primary = None

        if status != "out_of_scope":
            considered = [
                disease_id for disease_id in (self.question_candidates or self.candidates)
                if disease_id in self.state
            ]
            confirmed = [
                disease_id for disease_id in considered
                if self.state[disease_id].get("confirmed")
                and not self.state[disease_id].get("ruled_out")
            ]
            # A single Yes can be a broad overlapping symptom (for example,
            # rolled leaves can occur in both nutritional and chemical injury).
            # Require at least two disease-specific positive observations
            # before presenting an unconfirmed condition as the leading
            # "possible" diagnosis. A workbook confirmation threshold still
            # takes precedence for confirmed cases.
            configured_possible_min = _safe_int(
                getattr(config, "POSSIBLE_MIN_YES", 2), 2
            )
            possible_min_yes = max(2, configured_possible_min or 2)
            supported = [
                disease_id for disease_id in considered
                if not self.state[disease_id].get("ruled_out")
                and self.state[disease_id].get("yes", 0) >= possible_min_yes
                and self.state[disease_id].get("yes", 0)
                    > self.state[disease_id].get("no", 0)
            ]

            def rank_key(disease_id):
                state = self.state[disease_id]
                general_score = next(
                    (item.get("score", 0.0) for item in self.candidate_ranking
                     if item.get("disease_id") == disease_id), 0.0
                )
                return (
                    -int(bool(state.get("confirmed"))),
                    -self._score(disease_id),
                    -float(general_score),
                    disease_id,
                )

            if confirmed:
                primary_id = sorted(confirmed, key=rank_key)[0]
                primary = self._diagnosis(primary_id)
                if len(confirmed) == 1:
                    status = "confirmed"
                    message = message or (
                        "One disease reached its Excel confirmation threshold. "
                        "Please verify the symptoms in the field."
                    )
                else:
                    status = "review_required"
                    message = message or (
                        "More than one disease reached its workbook threshold. "
                        "The leading diagnosis is shown, but expert field review is required."
                    )
            elif supported:
                primary_id = sorted(supported, key=rank_key)[0]
                primary = self._diagnosis(primary_id)
                primary["evidence_status"] = "most_likely_not_confirmed"
                status = "possible"
                message = message or (
                    "This is the single leading candidate based on the observed "
                    "symptoms. It did not reach the Excel confirmation threshold."
                )
            else:
                # Do not promote a candidate using general-question ranking
                # alone. If no disease-specific Yes evidence was collected,
                # there is no defensible primary diagnosis to display.
                primary = None
                status = "inconclusive"
                message = message or (
                    "No disease has enough supporting disease-specific evidence. "
                    "Continue with targeted questions or request an image/field review."
                )

        diagnoses = [primary] if primary else []
        candidate_assessments = [
            self._diagnosis(disease_id)
            for disease_id in considered
            if disease_id in self.state
        ] if status != "out_of_scope" else []
        self.result = {
            "session_id": self.session_id,
            "language": self.language,
            "status": status or "inconclusive",
            "message": message or prompts.INCONCLUSIVE,
            "route": self.route,
            "wilting": self.wilting,
            "growth": self.growth,
            "parts": list(self.parts),
            "primary_diagnosis": primary,
            "diagnoses": diagnoses,
            "candidate_assessments": candidate_assessments,
            "uncertainty": prompts.DISCLAIMER,
            "filters": {
                "route": self.route,
                "wilting": self.wilting,
                "growth": self.growth,
                "parts": list(self.parts),
                "general_answers": dict(self.general_answers),
                "image_hint": self.image_hint,
                "initial_candidates": list(self.initial_candidates),
                "ranked_candidates": list(self.candidate_ranking),
                "question_candidates": list(self.question_candidates),
                "final_candidates": list(self.question_candidates),
            },
            "general_answers": dict(self.general_answers),
            "image_hint": self.image_hint,
            "questions_asked": self.asked_total,
            "notes": list(self.notes),
            "trace": list(self.trace),
        }

        self.step = STEP_RESULT
        self.pending = None
        self._log(
            STEP_RESULT,
            "Final result",
            self.result["status"],
            primary["name"] if primary else "No diagnosis",
        )
        self.result["trace"] = list(self.trace)
        self._save_response(
            question_id="FINAL",
            source="Final diagnosis",
            question_text="Final diagnostic assessment",
            answer=(primary["name"] if primary else self.result["status"]),
            before=self.candidates,
            after=self.question_candidates,
            status=self.result["status"],
        )

        if self.llm and primary:
            try:
                self.result["llm_explanation"] = self.llm(self.build_llm_prompt())
            except Exception as exc:
                self.result["notes"].append(f"LLM explanation failed: {exc}")

    # -----------------------------------------------------------------
    # SUMMARY AND LLM SUPPORT
    # -----------------------------------------------------------------

    def _all_disease_ids(self):
        return sorted(self.kb.diseases)

    def answers_summary(self):
        return "\n".join(
            f"- {item['question']}: {item['answer']}"
            for item in self.trace
            if item.get("step") != STEP_RESULT
        )

    def build_llm_prompt(self):
        if not self.result:
            raise ValueError(
                "A final result is required before building the LLM prompt."
            )

        candidate_lines = []
        for index, item in enumerate(
            self.result.get("diagnoses", []),
            start=1,
        ):
            candidate_lines.append(
                f"{index}. {self.kb.disease_context(item['disease_id'])} "
                f"(Yes: {item['yes']}, No: {item['no']}, "
                f"answered: {item['questions_answered']})"
            )

        return prompts.LLM_FINAL_TEMPLATE.format(
            route=self.route or "Not selected",
            selected_parts=", ".join(self.parts) or "Not specified",
            wilting=self.wilting or "Not specified",
            growth=self.growth or "Not specified",
            general_answers=self.general_answers,
            answers=self.answers_summary(),
            status=self.result["status"],
            candidates="\n".join(candidate_lines)
            or "No supported candidate conditions.",
        )

    def get_result(self):
        return self.result if self.step == STEP_RESULT else None
