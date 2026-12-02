"""Loads, validates and provides route-aware access to the Dynamic CoT Excel knowledge base."""

from __future__ import annotations

import re

from dataclasses import dataclass, field

from pathlib import Path

from typing import Dict, List, Optional, Sequence, Set, Union

from openpyxl import load_workbook

from . import config

ROUTES = ["I", "II", "III", "IV", "V", "VI"]

REQUIRED_DISEASE_COLUMNS = [

    "Disease ID",

    "Disease name",

    "Wilting status",

    "Growth status",

    "Route",

    "Dominant plant part(s)",

    "Q1",

    "Answer options",

    "Confirm if Yes >=",

    "Rule out if No >=",

    "Often confused with",

    "Final diagnosis (evidence)",

    "Next steps",

]

# Kept for compatibility with existing code.

REQUIRED = REQUIRED_DISEASE_COLUMNS

IMAGE_LABEL_COL = "Image model label (optional)"

GENERAL_QUESTION_COLUMNS = [

    "Question ID",

    "Plant Part",

    "Question",

    "Answer Options",

    "Feature Tag",

    "Priority",

]

HELP_COLUMNS = [

    "Step",

    "Step name",

    "Option",

    "Popup title",

    "Text help",

    "Image file",

    "Image help (what the annotated picture should show)",

    "Next",

]

# ---------------------------------------------------------------------

# DATA MODELS

# ---------------------------------------------------------------------

@dataclass

class Question:

    qid: str

    number: int

    text: str

@dataclass

class Disease:

    id: int

    name: str

    wilting: str

    growth: str

    route: str

    parts: List[str]

    questions: List[Question]

    confirm_yes: int

    rule_out_no: int

    confused_with: List[str]

    final_diagnosis: str

    next_steps: str

    image_labels: List[str] = field(default_factory=list)

    @property

    def disease_id(self) -> int:

        """Backward-compatible alias for the disease identifier."""

        return self.id

@dataclass

class GeneralQuestion:

    qid: str

    plant_part: str

    text: str

    options: List[str]

    feature_tag: str

    priority: int

    notes: str = ""

@dataclass

class HelpItem:

    step: int

    step_name: str

    option: str

    title: str

    text_help: str

    image_file: str

    image_help: str

    next: str

    def as_dict(self) -> dict:

        return {

            "title": self.title,

            "text_help": self.text_help,

            "image_file": self.image_file,

            "image_help": self.image_help,

            "step": self.step,

            "step_name": self.step_name,

            "option": self.option,

            "next": self.next,

        }

# ---------------------------------------------------------------------

# VALUE NORMALIZATION AND EXCEL HELPERS

# ---------------------------------------------------------------------

def _s(value) -> str:

    """Convert an Excel value to a clean string."""

    if value is None:

        return ""

    return str(value).strip()

def _int(value) -> Optional[int]:

    """Safely convert an Excel number to an integer."""

    if value is None:

        return None

    try:

        return int(float(str(value).strip()))

    except (TypeError, ValueError, OverflowError):

        return None

def _norm(value: str) -> str:

    """Normalize text for comparisons."""

    value = _s(value).lower()

    return re.sub(r"[^a-z0-9]", "", value)

def _split_values(value) -> List[str]:

    """

    Split Excel values separated by commas, semicolons or newlines.

    Example:

        Leaves, Stems

        Leaves; Stems

    """

    text = _s(value)

    if not text:

        return []

    parts = re.split(r"[,;**\n\r**]+", text)

    return [

        item.strip()

        for item in parts

        if item.strip()

    ]

def _split_options(value) -> List[str]:

    """

    Split answer options separated by slash, semicolon or newline.

    Commas are intentionally preserved because some answer labels

    may contain commas.

    """

    text = _s(value)

    if not text:

        return []

    parts = re.split(r"[/;**\n\r**]+", text)

    return [

        item.strip()

        for item in parts

        if item.strip()

    ]

def _header_key(value) -> str:

    """Normalize Excel header names for flexible matching."""

    return _norm(_s(value))

def _find_header_row(ws, required_columns: Sequence[str],

                     max_scan_rows: int = 10) -> tuple:

    """

    Find the Excel header row.

    This supports workbooks where a title or blank row appears

    before the actual column headings.

    """

    required = {

        _header_key(column)

        for column in required_columns

    }

    max_row = min(ws.max_row, max_scan_rows)

    for row_number in range(1, max_row + 1):

        header = {}

        for column_index, cell in enumerate(

            ws[row_number], start=0

        ):

            value = _s(cell.value)

            if value:

                header[_header_key(value)] = column_index

        if required.issubset(set(header.keys())):

            return row_number, header

    raise ValueError(

        f"Could not locate the header row in sheet '{ws.title}'. "

        f"Expected columns: {list(required_columns)}"

    )

def _column_index(header: dict, column_name: str) -> Optional[int]:

    """Get a column index using normalized header matching."""

    return header.get(_header_key(column_name))

def _cell(row, header: dict, column_name: str, default=None):

    """Safely retrieve a cell value using its column name."""

    index = _column_index(header, column_name)

    if index is None or index >= len(row):

        return default

    value = row[index]

    return default if value is None else value

def _matches_any(value: str, choices: Sequence[str]) -> bool:

    """Case-insensitive normalized matching."""

    target = _norm(value)

    return any(

        target == _norm(choice)

        for choice in choices

        if _s(choice)

    )

def _parse_threshold(value, default: int) -> int:

    """Read a threshold without treating zero as a missing value."""

    parsed = _int(value)

    if parsed is None:

        return default

    return parsed

# ---------------------------------------------------------------------

# KNOWLEDGE BASE

# ---------------------------------------------------------------------

class KnowledgeBase:

    """

    Excel-backed knowledge base for the Dynamic CoT diagnostic system.

    Existing Excel structure is preserved:

    Decision_Tree:

        Disease details, routes, plant parts, Q1-Q6,

        confirmation thresholds and management guidance.

    General_Questions:

        General symptom questions and their answer options.

    Help_Popups:

        Route and step-specific text/image help.

    """

    def __init__(self, path: Optional[Path] = None):

        self.path = (

            Path(path)

            if path is not None

            else Path(config.WORKBOOK_PATH)

        )

        if not self.path.exists():

            raise FileNotFoundError(

                f"Knowledge base workbook not found: {self.path}"

            )

        self.diseases: Dict[int, Disease] = {}

        self.general_questions: List[GeneralQuestion] = []

        self.help_items: List[HelpItem] = []

        self._aliases: Dict[str, int] = {}

        self._load_workbook()

    # -----------------------------------------------------------------

    # WORKBOOK INITIALIZATION

    # -----------------------------------------------------------------

    def _load_workbook(self) -> None:

        wb = load_workbook(

            self.path,

            data_only=True,

            read_only=True,

        )

        try:

            decision_sheet = getattr(

                config,

                "DECISION_SHEET",

                "Decision_Tree",

            )

            help_sheet = getattr(

                config,

                "HELP_SHEET",

                "Help_Popups",

            )

            for sheet_name in (decision_sheet, help_sheet):

                if sheet_name not in wb.sheetnames:

                    raise ValueError(

                        f"Sheet '{sheet_name}' is missing in "

                        f"workbook '{self.path.name}'. "

                        f"Available sheets: {wb.sheetnames}"

                    )

            self._load_diseases(wb[decision_sheet])

            self._load_help(wb[help_sheet])

            general_sheet = getattr(

                config,

                "GENERAL_QUESTIONS_SHEET",

                "General_Questions",

            )

            if general_sheet in wb.sheetnames:

                self._load_general_questions(

                    wb[general_sheet]

                )

            self._validate_loaded_knowledge_base()

        finally:

            wb.close()

    def _validate_loaded_knowledge_base(self) -> None:

        if not self.diseases:

            raise ValueError(

                "The Decision_Tree sheet contains no valid disease records."

            )

        if not self.help_items:

            raise ValueError(

                "The Help_Popups sheet contains no valid help records."

            )

        invalid_routes = sorted({

            disease.route

            for disease in self.diseases.values()

            if disease.route not in ROUTES

        })

        if invalid_routes:

            raise ValueError(

                f"Invalid routes found in workbook: {invalid_routes}"

            )

    # -----------------------------------------------------------------

    # DISEASE LOADING

    # -----------------------------------------------------------------

    def _load_diseases(self, ws) -> None:

        header_row, header = _find_header_row(

            ws,

            REQUIRED_DISEASE_COLUMNS,

        )

        missing = [

            column

            for column in REQUIRED_DISEASE_COLUMNS

            if _column_index(header, column) is None

        ]

        if missing:

            raise ValueError(

                f"Decision_Tree is missing columns: {missing}"

            )

        for row in ws.iter_rows(

            min_row=header_row + 1,

            values_only=True,

        ):

            did = _int(

                _cell(row, header, "Disease ID")

            )

            # Ignore blank rows rather than stopping at the first

            # blank row. This allows formatted Excel sheets.

            if did is None:

                continue

            if did in self.diseases:

                raise ValueError(

                    f"Duplicate Disease ID found: {did}"

                )

            questions = self._load_disease_questions(

                did,

                row,

                header,

            )

            image_labels = _split_values(

                _cell(row, header, IMAGE_LABEL_COL)

            )

            disease = Disease(

                id=did,

                name=_s(

                    _cell(row, header, "Disease name")

                ),

                wilting=_s(

                    _cell(row, header, "Wilting status")

                ),

                growth=_s(

                    _cell(row, header, "Growth status")

                ),

                route=_s(

                    _cell(row, header, "Route")

                ).upper(),

                parts=_split_values(

                    _cell(

                        row,

                        header,

                        "Dominant plant part(s)",

                    )

                ),

                questions=questions,

                confirm_yes=_parse_threshold(

                    _cell(row, header, "Confirm if Yes >="),

                    default=4,

                ),

                rule_out_no=_parse_threshold(

                    _cell(row, header, "Rule out if No >="),

                    default=3,

                ),

                confused_with=_split_values(

                    _cell(row, header, "Often confused with")

                ),

                final_diagnosis=_s(

                    _cell(

                        row,

                        header,

                        "Final diagnosis (evidence)",

                    )

                ),

                next_steps=_s(

                    _cell(row, header, "Next steps")

                ),

                image_labels=image_labels,

            )

            self._validate_disease(disease)

            self.diseases[did] = disease

            self._index_aliases(disease)

        if not self.diseases:

            raise ValueError(

                "Decision_Tree has no valid disease rows."

            )

    @staticmethod

    def _load_disease_questions(

        disease_id: int,

        row,

        header: dict,

    ) -> List[Question]:

        questions = []

        for number in range(1, 7):

            column = f"Q{number}"

            text = _s(

                _cell(row, header, column)

            )

            if not text:

                continue

            questions.append(

                Question(

                    qid=f"D{disease_id}_Q{number}",

                    number=number,

                    text=text,

                )

            )

        return questions

    @staticmethod

    def _validate_disease(disease: Disease) -> None:

        if not disease.name:

            raise ValueError(

                f"Disease ID {disease.id}: disease name is empty."

            )

        if disease.wilting not in ("Yes", "No"):

            raise ValueError(

                f"Disease ID {disease.id}: invalid Wilting status "

                f"'{disease.wilting}'. Expected Yes or No."

            )

        valid_growth = {

            "stuntedpoor",

            "normallooking",

        }

        if _norm(disease.growth) not in valid_growth:

            raise ValueError(

                f"Disease ID {disease.id}: invalid Growth status "

                f"'{disease.growth}'. Expected Stunted/poor "

                f"or Normal-looking."

            )

        if disease.route not in ROUTES:

            raise ValueError(

                f"Disease ID {disease.id}: invalid Route "

                f"'{disease.route}'. Expected one of {ROUTES}."

            )

        if not disease.parts:

            raise ValueError(

                f"Disease ID {disease.id}: plant parts are empty."

            )

        if not disease.questions:

            raise ValueError(

                f"Disease ID {disease.id}: no disease-specific "

                f"questions found in Q1-Q6."

            )

        if disease.confirm_yes < 1:

            raise ValueError(

                f"Disease ID {disease.id}: confirmation threshold "

                f"must be at least 1."

            )

        if disease.rule_out_no < 1:

            raise ValueError(

                f"Disease ID {disease.id}: rule-out threshold "

                f"must be at least 1."

            )

        if disease.confirm_yes > len(disease.questions):

            raise ValueError(

                f"Disease ID {disease.id}: confirmation threshold "

                f"({disease.confirm_yes}) exceeds the number of "

                f"available questions ({len(disease.questions)})."

            )

    # -----------------------------------------------------------------

    # DISEASE ALIASES

    # -----------------------------------------------------------------

    def _index_aliases(self, disease: Disease) -> None:

        keys = {_norm(disease.name)}

        for label in disease.image_labels:

            keys.add(_norm(label))

        for key in keys:

            if key:

                # Do not overwrite an existing alias silently.

                self._aliases.setdefault(key, disease.id)

    def find_by_label(self, label: str) -> Optional[int]:

        """Find a disease ID using its name or image-model label."""

        return self._aliases.get(_norm(label))

    # -----------------------------------------------------------------

    # ROUTE-FIRST CANDIDATE FILTERING

    # -----------------------------------------------------------------

    def get_diseases_by_route(self, route: str) -> List[int]:

        """

        Return disease IDs belonging to the selected route.

        Route selection is a filtering operation only.

        It does not confirm a disease.

        """

        selected_route = _s(route).upper()

        if selected_route not in ROUTES:

            return []

        return sorted(

            disease.id

            for disease in self.diseases.values()

            if disease.route == selected_route

        )

    def get_diseases_by_plant_parts(

        self,

        selected_parts: List[str],

        candidate_ids: Optional[Sequence[int]] = None,

    ) -> List[int]:

        """

        Return diseases matching selected plant parts.

        If candidate_ids is supplied, filtering is performed only

        within that existing candidate pool.

        'Not sure' or an empty selection does not remove candidates.

        'Whole plant' does not remove candidates either.

        """

        pool = self._valid_candidate_ids(candidate_ids)

        selected = {

            _norm(part)

            for part in (selected_parts or [])

            if _s(part)

        }

        if not selected:

            return pool

        if _norm("Not sure") in selected:

            return pool

        if _norm("Whole plant") in selected:

            return pool

        matches = []

        for disease_id in pool:

            disease = self.diseases[disease_id]

            disease_parts = {

                _norm(part)

                for part in disease.parts

            }

            if selected.intersection(disease_parts):

                matches.append(disease_id)

        return sorted(set(matches))

    def get_candidate_disease_ids(

        self,

        route: Optional[str] = None,

        selected_parts: Optional[List[str]] = None,

        wilting: Optional[str] = None,

        growth: Optional[str] = None,

        candidate_ids: Optional[Sequence[int]] = None,

    ) -> List[int]:

        """

        Apply candidate filters in this order:

            1. Existing candidate pool or all diseases.

            2. Selected route.

            3. Wilting status, if supplied.

            4. Growth status, if supplied.

            5. Selected plant parts.

        Route selection never confirms a diagnosis.

        Optional filters are ignored when their values are empty

        or are explicitly unknown.

        """

        candidates = self._valid_candidate_ids(candidate_ids)

        # 1. Route filter

        if route:

            selected_route = _s(route).upper()

            if selected_route not in ROUTES:

                return []

            candidates = [

                did

                for did in candidates

                if self.diseases[did].route == selected_route

            ]

        # 2. Wilting filter

        # Route I is explicitly defined as "with or without wilting".

        # Therefore, the farmer's wilting answer must not remove Route I

        # candidates. Other routes continue to use the workbook status.

        route_is_route_i = bool(route) and _s(route).upper() == "I"

        if (

            not route_is_route_i

            and wilting

            and _norm(wilting) not in {

                "notsure",

                "unknown",

                "notobservable",

                "skip",

                "prefernottoanswer",

            }

        ):

            selected_wilting = _s(wilting).strip().capitalize()

            if selected_wilting in ("Yes", "No"):

                candidates = [

                    did

                    for did in candidates

                    if self.diseases[did].wilting.strip().capitalize()

                    == selected_wilting

                ]

        # 3. Growth filter

        if growth and _norm(growth) not in {

            "notsure",

            "unknown",

            "notobservable",

        }:

            selected_growth = _norm(growth)

            candidates = [

                did

                for did in candidates

                if _norm(self.diseases[did].growth)

                == selected_growth

            ]

        # 4. Plant-part filter

        if selected_parts:

            candidates = self.get_diseases_by_plant_parts(

                selected_parts,

                candidate_ids=candidates,

            )

        return sorted(set(candidates))

    def filter_disease_ids(

        self,

        candidate_ids: Sequence[int],

        route: Optional[str] = None,

        selected_parts: Optional[List[str]] = None,

        wilting: Optional[str] = None,

        growth: Optional[str] = None,

    ) -> List[int]:

        """

        Compatibility-friendly filtering method for the engine.

        Keeps the supplied candidate IDs as the starting pool.

        """

        return self.get_candidate_disease_ids(

            route=route,

            selected_parts=selected_parts,

            wilting=wilting,

            growth=growth,

            candidate_ids=candidate_ids,

        )

    def _valid_candidate_ids(

        self,

        candidate_ids: Optional[Sequence[int]],

    ) -> List[int]:

        """Return sorted, unique, valid disease IDs."""

        if candidate_ids is None:

            return sorted(self.diseases)

        valid = set()

        for value in candidate_ids:

            disease_id = _int(value)

            if disease_id is not None and disease_id in self.diseases:

                valid.add(disease_id)

        return sorted(valid)

    def get_diseases_by_ids(

        self,

        disease_ids: Sequence[int],

    ) -> List[Disease]:

        """Return disease objects for valid supplied IDs."""

        return [

            self.diseases[did]

            for did in self._valid_candidate_ids(disease_ids)

        ]

    def get_disease(self, disease_id: int) -> Optional[Disease]:

        """Return a disease object or None."""

        return self.diseases.get(int(disease_id))

    # -----------------------------------------------------------------

    # GENERAL QUESTION LOADING

    # -----------------------------------------------------------------

    def _load_general_questions(self, ws) -> None:

        header_row, header = _find_header_row(

            ws,

            GENERAL_QUESTION_COLUMNS,

        )

        missing = [

            column

            for column in GENERAL_QUESTION_COLUMNS

            if _column_index(header, column) is None

        ]

        if missing:

            raise ValueError(

                f"General_Questions is missing columns: {missing}"

            )

        seen_ids: Set[str] = set()

        for row in ws.iter_rows(

            min_row=header_row + 1,

            values_only=True,

        ):

            qid = _s(

                _cell(row, header, "Question ID")

            )

            if not qid:

                continue

            if qid in seen_ids:

                raise ValueError(

                    f"Duplicate general question ID: {qid}"

                )

            options = _split_options(

                _cell(row, header, "Answer Options")

            )

            question_text = _s(

                _cell(row, header, "Question")

            )

            if not question_text:

                raise ValueError(

                    f"General question {qid} has empty question text."

                )

            if not options:

                raise ValueError(

                    f"General question {qid} has no answer options."

                )

            question = GeneralQuestion(

                qid=qid,

                plant_part=_s(

                    _cell(row, header, "Plant Part")

                ),

                text=question_text,

                options=options,

                feature_tag=_s(

                    _cell(row, header, "Feature Tag")

                ),

                priority=_parse_threshold(

                    _cell(row, header, "Priority"),

                    default=1,

                ),

                notes=_s(

                    _cell(row, header, "Purpose / Notes")

                ),

            )

            self.general_questions.append(question)

            seen_ids.add(qid)

    def get_general_questions(

        self,

        selected_parts: List[str],

        candidate_ids: Optional[Sequence[int]] = None,

        answered_question_ids: Optional[Sequence[str]] = None,

    ) -> List[GeneralQuestion]:

        """

        Return general questions relevant to selected plant parts.

        Existing calling style is preserved:

            get_general_questions(selected_parts)

        Optional candidate_ids and answered_question_ids are provided

        for adaptive engine integration.

        Candidate IDs are accepted here for API compatibility.

        The workbook's General_Questions sheet currently defines

        plant-part relevance, not disease-specific question mappings.

        """

        # Validate the candidate pool if supplied. General question

        # mapping remains governed by the workbook's Plant Part column.

        if candidate_ids is not None:

            self._valid_candidate_ids(candidate_ids)

        selected = {

            _norm(part)

            for part in (selected_parts or [])

            if _s(part)

        }

        if not selected:

            return []

        answered = {

            _s(qid).lower()

            for qid in (answered_question_ids or [])

        }

        include_all_parts = (

            _norm("Whole plant") in selected

        )

        results = []

        for question in self.general_questions:

            if question.qid.lower() in answered:

                continue

            question_part = _norm(question.plant_part)

            aliases = {
                _norm("Stem base"): {_norm("Stems"), _norm("Stem base")},
                _norm("Plant distribution"): {
                    _norm("Leaves"), _norm("Stems"), _norm("Roots"),
                    _norm("Tubers"), _norm("Whole plant"),
                },
            }
            is_relevant = (
                question_part in selected
                or question_part == _norm("Whole plant")
                or include_all_parts
                or bool(selected.intersection(aliases.get(question_part, set())))
            )

            if is_relevant:

                results.append(question)

        return results

    def get_general_question_by_id(

        self,

        question_id: str,

    ) -> Optional[GeneralQuestion]:

        """Find a general question using its ID."""

        target = _s(question_id).lower()

        for question in self.general_questions:

            if question.qid.lower() == target:

                return question

        return None

    # -----------------------------------------------------------------

    # DISEASE-SPECIFIC QUESTION LOOKUPS

    # -----------------------------------------------------------------

    def get_disease_questions(

        self,

        candidate_ids: Sequence[int],

        answered_question_ids: Optional[Sequence[str]] = None,

    ) -> List[dict]:

        """

        Return unanswered disease-specific questions belonging

        only to the current candidate diseases.

        Each returned item includes disease ID, question ID,

        question number and question text.

        """

        candidates = self._valid_candidate_ids(candidate_ids)

        answered = {

            _s(qid).lower()

            for qid in (answered_question_ids or [])

        }

        results = []

        for disease_id in candidates:

            disease = self.diseases[disease_id]

            for question in disease.questions:

                if question.qid.lower() in answered:

                    continue

                results.append({

                    "disease_id": disease.id,

                    "disease_name": disease.name,

                    "qid": question.qid,

                    "number": question.number,

                    "text": question.text,

                    "priority": question.number,

                })

        return results

    def get_questions_for_disease(

        self,

        disease_id: int,

    ) -> List[Question]:

        """Return Q1-Q6 entries for one disease."""

        disease = self.diseases.get(int(disease_id))

        if disease is None:

            return []

        return list(disease.questions)

    # -----------------------------------------------------------------

    # HELP POPUPS

    # -----------------------------------------------------------------

    def _load_help(self, ws) -> None:

        header_row, header = _find_header_row(

            ws,

            HELP_COLUMNS,

        )

        missing = [

            column

            for column in HELP_COLUMNS

            if _column_index(header, column) is None

        ]

        if missing:

            raise ValueError(

                f"Help_Popups is missing columns: {missing}"

            )

        for row in ws.iter_rows(

            min_row=header_row + 1,

            values_only=True,

        ):

            step = _int(

                _cell(row, header, "Step")

            )

            if step is None:

                continue

            option = _s(

                _cell(row, header, "Option")

            )

            if not option:

                continue

            self.help_items.append(

                HelpItem(

                    step=step,

                    step_name=_s(

                        _cell(row, header, "Step name")

                    ),

                    option=option,

                    title=_s(

                        _cell(row, header, "Popup title")

                    ),

                    text_help=_s(

                        _cell(row, header, "Text help")

                    ),

                    image_file=_s(

                        _cell(row, header, "Image file")

                    ),

                    image_help=_s(

                        _cell(

                            row,

                            header,

                            "Image help (what the annotated picture should show)",

                        )

                    ),

                    next=_s(

                        _cell(row, header, "Next")

                    ),

                )

            )

    def options_for_step(self, step: int) -> List[str]:

        """Return unique options available for a help step."""

        options = []

        seen = set()

        for item in self.help_items:

            if item.step != step:

                continue

            key = _norm(item.option)

            if key and key not in seen:

                options.append(item.option)

                seen.add(key)

        return options

    def help_for(

        self,

        step: int,

        option: str,

    ) -> Optional[dict]:

        """Return help-popup content for a selected option."""

        target = _norm(option)

        for item in self.help_items:

            if (

                item.step == step

                and _norm(item.option) == target

            ):

                return item.as_dict()

        return None

    def route_title(self, route: str) -> str:

        """Return the Excel-defined route title."""

        help_data = self.help_for(3, route)

        if help_data and help_data.get("title"):

            return help_data["title"]

        return f"Route {route}"

    def get_help_items(self, step: Optional[int] = None) -> List[HelpItem]:

        """Return all help items or those for a particular step."""

        if step is None:

            return list(self.help_items)

        return [

            item

            for item in self.help_items

            if item.step == step

        ]

    # -----------------------------------------------------------------

    # DISEASE INFORMATION AND RAG DOCUMENTS

    # -----------------------------------------------------------------

    def disease_context(self, did: int) -> str:

        disease = self.diseases.get(int(did))

        if disease is None:

            return ""

        questions = " | ".join(

            question.text

            for question in disease.questions

        )

        return (

            f"{disease.name} (ID {disease.id}, "

            f"route {disease.route}, "

            f"wilting: {disease.wilting}, "

            f"growth: {disease.growth}, "

            f"parts: {', '.join(disease.parts)}). "

            f"Key symptom questions: {questions}. "

            f"Diagnosis evidence: {disease.final_diagnosis}. "

            f"Often confused with: "

            f"{', '.join(disease.confused_with)}. "

            f"Next steps: {disease.next_steps}"

        )

    def rag_documents(

        self,

        candidate_ids: Optional[Sequence[int]] = None,

    ) -> List[dict]:

        """

        Return RAG documents.

        When candidate_ids is supplied, only those diseases are

        included. Without it, all disease records are returned.

        """

        candidates = self._valid_candidate_ids(candidate_ids)

        documents = []

        for disease_id in candidates:

            disease = self.diseases[disease_id]

            documents.append({

                "id": f"disease_{disease.id}",

                "text": self.disease_context(disease.id),

                "metadata": {

                    "disease_id": disease.id,

                    "name": disease.name,

                    "route": disease.route,

                    "wilting": disease.wilting,

                    "growth": disease.growth,

                    "parts": disease.parts,

                    "image_labels": disease.image_labels,

                },

            })

        return documents

    # -----------------------------------------------------------------

    # SUMMARY AND DEBUGGING

    # -----------------------------------------------------------------

    def get_route_summary(self) -> dict:

        """Return disease counts for all six routes."""

        summary = {}

        for route in ROUTES:

            ids = self.get_diseases_by_route(route)

            summary[route] = {

                "count": len(ids),

                "disease_ids": ids,

                "disease_names": [

                    self.diseases[did].name

                    for did in ids

                ],

            }

        return summary

    def get_summary(self) -> dict:

        """Return a compact knowledge-base loading summary."""

        return {

            "workbook": str(self.path),

            "total_diseases": len(self.diseases),

            "total_general_questions": len(

                self.general_questions

            ),

            "total_help_items": len(self.help_items),

            "routes": self.get_route_summary(),

        }
