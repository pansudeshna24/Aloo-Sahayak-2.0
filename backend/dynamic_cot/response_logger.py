"""Write diagnostic responses to a separate Excel workbook.

Supports the route-first Dynamic CoT workflow while preserving the
original logger arguments for compatibility with existing engine code.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from threading import Lock
from typing import Any

from openpyxl import Workbook, load_workbook

from . import config


class ResponseLogger:
    HEADERS = [
        "Timestamp",
        "Session ID",
        "Wilting Condition",
        "Growth Condition",
        "Diagnostic Route",
        "Plant Parts",
        "Question ID",
        "Question Source",
        "Question Text",
        "Answer",
        "Candidates Before",
        "Candidates After",
        "Diagnostic Status",
    ]

    _lock = Lock()

    def __init__(self, *args, path=None, **kwargs):
        """Initialize the response logger.

        Extra positional/keyword arguments are accepted for compatibility
        with older code that may pass a workbook or configuration object.
        """
        configured_path = path or getattr(
            config,
            "RESPONSE_LOG_PATH",
            "diagnostic_responses.xlsx",
        )

        self.path = Path(configured_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _serialize(value: Any) -> str:
        """Convert values such as lists and dictionaries into Excel-safe text."""
        if value is None:
            return ""

        if isinstance(value, (list, tuple, set, dict)):
            return json.dumps(
                list(value) if isinstance(value, set) else value,
                ensure_ascii=False,
                default=str,
            )

        return str(value)

    def _create_workbook(self):
        workbook = Workbook()

        try:
            sheet = workbook.active
            sheet.title = "Responses"
            sheet.append(self.HEADERS)
            workbook.save(self.path)
        finally:
            workbook.close()

    def _ensure_workbook(self, workbook):
        """Ensure the Responses sheet exists and contains all current columns."""
        if "Responses" in workbook.sheetnames:
            sheet = workbook["Responses"]
        else:
            sheet = workbook.create_sheet("Responses")

        existing_headers = [
            cell.value
            for cell in sheet[1]
            if cell.value is not None
        ]

        if not existing_headers:
            for header in self.HEADERS:
                sheet.cell(row=1, column=len(existing_headers) + 1, value=header)
                existing_headers.append(header)

        # Preserve old columns and append any newly introduced columns.
        for header in self.HEADERS:
            if header not in existing_headers:
                column_index = len(existing_headers) + 1
                sheet.cell(row=1, column=column_index, value=header)
                existing_headers.append(header)

        return sheet, existing_headers

    def _last_logged_date(self, sheet):
        """Return the date of the last response or date marker."""
        for row_index in range(sheet.max_row, 1, -1):
            value = sheet.cell(row=row_index, column=1).value
            if value is None:
                continue
            text = str(value).strip()
            if text.startswith("=== NEW DATE:") and text.endswith("==="):
                return text[len("=== NEW DATE:"):-3].strip()
            try:
                return datetime.fromisoformat(text).date().isoformat()
            except ValueError:
                continue
        return None

    def log(
        self,
        session_id=None,
        plant_parts=None,
        question_id=None,
        question_source=None,
        question_text=None,
        answer=None,
        candidates_before=None,
        candidates_after=None,
        status="IN_PROGRESS",
        **kwargs,
    ):
        """Append every submitted answer; insert a date divider on day changes."""
        now = datetime.now()
        today = now.date().isoformat()

        row_values = {
            "Timestamp": now.isoformat(timespec="seconds"),
            "Session ID": self._serialize(session_id),
            "Wilting Condition": self._serialize(
                kwargs.get("wilting", kwargs.get("wilting_condition"))
            ),
            "Growth Condition": self._serialize(
                kwargs.get("growth", kwargs.get("growth_condition"))
            ),
            "Diagnostic Route": self._serialize(
                kwargs.get("route", kwargs.get("diagnostic_route"))
            ),
            "Plant Parts": self._serialize(plant_parts),
            "Question ID": self._serialize(question_id),
            "Question Source": self._serialize(question_source),
            "Question Text": self._serialize(question_text),
            "Answer": self._serialize(answer),
            "Candidates Before": self._serialize(candidates_before),
            "Candidates After": self._serialize(candidates_after),
            "Diagnostic Status": self._serialize(
                kwargs.get("diagnostic_status", status)
            ),
        }

        for key, value in kwargs.items():
            normalized_key = str(key).strip()
            if normalized_key and normalized_key not in row_values:
                row_values[normalized_key] = self._serialize(value)

        with self._lock:
            if not self.path.exists():
                self._create_workbook()

            workbook = load_workbook(self.path)
            try:
                sheet, headers = self._ensure_workbook(workbook)

                if self._last_logged_date(sheet) != today:
                    divider = [""] * len(headers)
                    divider[0] = f"=== NEW DATE: {today} ==="
                    sheet.append(divider)

                # Every answer is saved as its own row, including entry,
                # route, plant-part, general and disease-specific answers.
                sheet.append([row_values.get(header, "") for header in headers])
                workbook.save(self.path)
            finally:
                workbook.close()

        return True
