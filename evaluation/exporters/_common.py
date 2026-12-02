"""
===========================================================================
Project : Potato Disease Helper RAG Chatbot (Phase-II)
Module  : evaluation.exporters._common

Purpose
-------
Shared utility functions used by all Excel exporters.

This module provides:

1. Load benchmark dataset JSON
2. Write formatted Excel workbook
3. Auto-adjust column widths
4. JSON serialization for lists/dictionaries

Used by

• export_master.py
• export_ragas.py
• export_deepeval.py
===========================================================================
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font


# ============================================================
# Load JSON Dataset
# ============================================================

def load_dataset(path: Path) -> List[Dict[str, Any]]:
    """
    Load benchmark dataset from JSON.

    Parameters
    ----------
    path : Path

    Returns
    -------
    List[Dict]
    """

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found:\n{path}"
        )

    with path.open(
        "r",
        encoding="utf-8"
    ) as f:

        data = json.load(f)

    if not isinstance(data, list):

        raise ValueError(
            "Benchmark dataset must be a JSON list."
        )

    return data


# ============================================================
# Convert Python Object to Excel Cell
# ============================================================

def _cell_value(value: Any) -> Any:
    """
    Convert complex Python objects into
    Excel-friendly strings.
    """

    if isinstance(value, (list, dict)):

        return json.dumps(
            value,
            ensure_ascii=False,
            indent=2
        )

    return value


# ============================================================
# Auto Column Width
# ============================================================

def _autosize_columns(ws) -> None:
    """
    Automatically resize worksheet columns.
    """

    for column_cells in ws.columns:

        max_length = 0

        column = column_cells[0].column_letter

        for cell in column_cells:

            try:

                value = str(cell.value)

            except Exception:

                value = ""

            if len(value) > max_length:

                max_length = len(value)

        adjusted = min(max(max_length + 2, 15), 60)

        ws.column_dimensions[column].width = adjusted


# ============================================================
# Write Workbook
# ============================================================

def write_workbook(
    rows: Sequence[Dict[str, Any]],
    columns: Sequence[Tuple[str, str]],
    output_path: Path,
    sheet_name: str,
) -> Path:
    """
    Generic Excel exporter.

    Parameters
    ----------
    rows

        Dataset rows.

    columns

        Tuple list

        Example

        [
            ("Question","question"),
            ("Ground Truth","ground_truth")
        ]

    output_path

        Output Excel path.

    sheet_name

        Worksheet name.
    """

    wb = Workbook()

    ws = wb.active

    ws.title = sheet_name

    # --------------------------------------------------------
    # Header
    # --------------------------------------------------------

    header_font = Font(
        bold=True
    )

    for col, (title, _) in enumerate(columns, start=1):

        cell = ws.cell(
            row=1,
            column=col,
            value=title
        )

        cell.font = header_font

        cell.alignment = Alignment(
            horizontal="center",
            vertical="center",
            wrap_text=True
        )

    # --------------------------------------------------------
    # Rows
    # --------------------------------------------------------

    for row_index, item in enumerate(rows, start=2):

        for col_index, (_, key) in enumerate(columns, start=1):

            value = _cell_value(
                item.get(key, "")
            )

            cell = ws.cell(
                row=row_index,
                column=col_index,
                value=value
            )

            cell.alignment = Alignment(
                vertical="top",
                wrap_text=True
            )

    # --------------------------------------------------------
    # Freeze Header
    # --------------------------------------------------------

    ws.freeze_panes = "A2"

    # --------------------------------------------------------
    # Auto Width
    # --------------------------------------------------------

    _autosize_columns(ws)

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    wb.save(output_path)

    return output_path