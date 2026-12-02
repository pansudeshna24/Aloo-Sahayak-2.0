"""
=========================================================
Aloo Sahayak 2.0
History Routes
=========================================================

FIX: The previous version registered these routes under
/api/history, but utils/constants.py's HISTORY_ENDPOINTS
actually points at:

    "history": "/history"
    "delete":  "/history/delete"
    "export":  "/history/export"

That path mismatch meant every history call from the
frontend was silently hitting a 404 — this is why nothing
ever showed up on the History page. Fixed to match exactly.

History is still derived from existing chat_db data (the
same add_chat / add_message calls Search Mode and Diagnostic
Mode already make) — no separate history table needed.

Author  : Sudeshna Pan
Project : AI Powered Potato Disease & Pest Management System
=========================================================
"""

import csv
import io
import json
from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Query, Response

from backend.ai.core.chat_db import (
    delete_chat as db_delete_chat,
    get_chats,
    get_messages,
)

router = APIRouter(
    prefix="/history",
    tags=["History"],
)


# ==========================================================
# Entry Building
# ==========================================================

def _classify_chat(messages: list) -> str:
    for msg in messages:
        metadata = msg[3] if len(msg) > 3 else None
        if isinstance(metadata, dict) and metadata.get("phase_diagnosis"):
            return "Diagnostic"
    return "Search"


def _chat_title(chat_name: str, messages: list, activity_type: str) -> str:
    if activity_type == "Diagnostic":
        for msg in reversed(messages):
            sender = msg[0]
            metadata = msg[3] if len(msg) > 3 else None
            if sender == "assistant" and isinstance(metadata, dict) and isinstance(
                metadata.get("phase_diagnosis_state"), dict
            ):
                phase4 = metadata["phase_diagnosis_state"].get("phase4") or {}
                disease = phase4.get("selected_disease_name")
                if disease:
                    return f"Diagnosis: {disease}"

    for msg in messages:
        if msg[0] == "user":
            return msg[1][:80]

    return chat_name or "Previous Activity"


def _latest_timestamp(messages: list, fallback: str) -> str:
    if messages:
        return messages[-1][2] or fallback
    return fallback


def _build_history_entries() -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []

    for chat_id, chat_name, created_at in get_chats():
        messages = get_messages(chat_id)

        if not messages:
            continue

        activity_type = _classify_chat(messages)
        title = _chat_title(chat_name, messages, activity_type)
        timestamp = _latest_timestamp(messages, created_at)

        entries.append(
            {
                "history_id": chat_id,
                "chat_id": chat_id,
                "title": title,
                "type": activity_type,
                "timestamp": timestamp,
                "message_count": len(messages),
            }
        )

    entries.sort(key=lambda e: e["timestamp"] or "", reverse=True)
    return entries


def _apply_filters(
    entries: list[dict[str, Any]],
    *,
    activity_type: Optional[str],
    search: Optional[str],
) -> list[dict[str, Any]]:

    filtered = entries

    if activity_type and activity_type.lower() != "all":
        filtered = [e for e in filtered if e["type"].lower() == activity_type.lower()]

    if search and search.strip():
        needle = search.strip().lower()
        filtered = [e for e in filtered if needle in e["title"].lower()]

    return filtered


# ==========================================================
# List (paginated) — GET /history
# ==========================================================

@router.get("")
async def list_history(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    type: Optional[str] = Query(None),
    search: Optional[str] = Query(None),
):
    try:
        all_entries = _build_history_entries()
        filtered = _apply_filters(all_entries, activity_type=type, search=search)

        total = len(filtered)
        total_pages = max(1, (total + page_size - 1) // page_size)
        page = min(page, total_pages)

        start = (page - 1) * page_size
        end = start + page_size

        return {
            "history": filtered[start:end],
            "total": total,
            "page": page,
            "page_size": page_size,
            "total_pages": total_pages,
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ==========================================================
# Clear All — DELETE /history?all=true
# ==========================================================

@router.delete("")
async def clear_all_history(all: Optional[str] = Query(None)):
    try:
        if not all or all.lower() != "true":
            raise HTTPException(status_code=400, detail="Pass ?all=true to clear all history.")

        for chat_id, _name, _created in get_chats():
            db_delete_chat(chat_id)

        return {"success": True, "cleared": True}

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ==========================================================
# Delete One — DELETE /history/delete?history_id=...
# ==========================================================

@router.delete("/delete")
async def delete_one_history(history_id: str = Query(...)):
    try:
        if not history_id or not history_id.strip():
            raise HTTPException(status_code=400, detail="history_id is required.")

        db_delete_chat(history_id)
        return {"success": True, "history_id": history_id}

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ==========================================================
# Export — GET /history/export
# ==========================================================

@router.get("/export")
async def export_history(format: str = Query("json", pattern="^(json|csv|txt)$")):
    try:
        entries = _build_history_entries()

        if format == "json":
            content = json.dumps(entries, indent=2, default=str).encode("utf-8")
            media_type = "application/json"
            filename = "aloo_sahayak_history.json"

        elif format == "csv":
            buffer = io.StringIO()
            fieldnames = ["history_id", "title", "type", "timestamp", "message_count"]
            writer = csv.DictWriter(buffer, fieldnames=fieldnames)
            writer.writeheader()
            for entry in entries:
                writer.writerow({k: entry.get(k, "") for k in fieldnames})
            content = buffer.getvalue().encode("utf-8")
            media_type = "text/csv"
            filename = "aloo_sahayak_history.csv"

        else:
            lines = [f"[{e['timestamp']}] ({e['type']}) {e['title']}" for e in entries]
            content = "\n".join(lines).encode("utf-8")
            media_type = "text/plain"
            filename = "aloo_sahayak_history.txt"

        return Response(
            content=content,
            media_type=media_type,
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))