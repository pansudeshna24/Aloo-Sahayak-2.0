import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uuid
from typing import List, Optional, Dict, Any
import asyncio
import threading
import time
import logging
import json
import io
import base64
from PIL import Image as PILImage

from backend.routes.history_routes import router as history_router
from backend.routes.profile_routes import router as profile_router
from backend.routes.diagnosis_routes import router as diagnosis_router


from backend.config import CORS_ORIGINS, API_HOST, API_PORT, DATABASE_TYPE, DEBUG
from backend.schemas import (
    ChatCreate, ChatRename, ChatResponse, ChatDetailResponse,
    MessageCreate, MessageResponse, StreamMessage, HealthResponse,
    DiagnosisStartRequest, DiagnosisAnswerRequest, DiagnosisTurnResponse,
)
from backend.ai.core.chat_db import (
    init_db, add_chat, get_chats, get_messages, 
    add_message, rename_chat as db_rename_chat, 
    delete_chat as db_delete_chat, get_chat_by_id
)
#from backend.ai.generation.generation import create_conversational_chain
#from backend.ai.retrieval.retrieval import load_retriever_from_disk
from backend.services.rag_service import rag_chat
from backend.ai.core.logging_utils import setup_logger, log_timing, log_query_start, log_query_complete
from backend.ai.cot.phase2_questionnaire_engine import (
    load_phase1_canonical_schema,
    build_phase2_initial_state,
    submit_phase2_answer,
    get_current_question,
    build_phase2_summary,
)
from backend.ai.cot.phase3_candidate_narrowing import update_state_with_phase3
from backend.ai.cot.phase4_final_decision import update_state_with_phase4
from backend.ai.coordinator.workflow_manager import WorkflowManager
from backend.ai.segmentation.potato_segmentation.service import (
    PotatoSegmentationService,
)

# ConvNeXt-Tiny adapted CNN classifier (local inference; no external API call).
try:
    from backend.ai.cnn.inference import ConvNeXtInference
    CNN_ANALYSIS_AVAILABLE = True
except ImportError as exc:
    ConvNeXtInference = None
    CNN_ANALYSIS_AVAILABLE = False
    print(f"ConvNeXt CNN inference module is unavailable: {exc}")

# Image analysis (CLIP-based, runs locally — zero API cost)
try:
    from backend.ai.clip.image_analyzer import CLIPDiseaseAnalyzer
    IMAGE_ANALYSIS_AVAILABLE = True
except ImportError:
    print("CLIP image analysis module not available. Install: pip install transformers torch")
    IMAGE_ANALYSIS_AVAILABLE = False


# =========================
# AUTH IMPORTS
# =========================

from backend.middleware.auth_middleware import (
    auth_middleware
)

from backend.auth.routes import (
    router as auth_router
)

from backend.routes.feedback_routes import (
    router as feedback_router
)

from backend.routes.chat_routes import (
    router as protected_router
)

from backend.database.models import Base

from backend.database.db import engine


# Initialize logger
api_logger = setup_logger('api')


# =========================
# CREATE DATABASE TABLES
# =========================

Base.metadata.create_all(bind=engine)


# Initialize FastAPI app
app = FastAPI(
    title="Aloo Sahayak API",
    description="Backend API for Potato Disease Assistant with RAG",
    version="1.0.0",
    docs_url="/api/docs",
    openapi_url="/api/openapi.json"
)



# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS if isinstance(CORS_ORIGINS, list) else ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =========================
# AUTH MIDDLEWARE
# =========================

app.middleware("http")(auth_middleware)


# =========================
# AUTH ROUTERS
# =========================

app.include_router(auth_router)

app.include_router(feedback_router)

app.include_router(protected_router)

app.include_router(history_router)
app.include_router(profile_router)
app.include_router(diagnosis_router)

# Global service instances.
# RAG is provided by rag_chat() and initializes its own retrieval components lazily.
image_analyzer = None
cnn_classifier = None
workflow_manager: Optional[WorkflowManager] = None
phase_schema: Optional[Dict[str, Any]] = None
phase5_profile: Dict[str, Any] = {}

PHASE_DIAGNOSIS_STATE_KEY = "phase_diagnosis_state"


class PotatoCNNClassifier:
    """
    Thin unified adapter around the adapted ConvNeXt inference implementation.

    The adapter intentionally does not change preprocessing, class ordering,
    checkpoint loading, or confidence semantics supplied by ConvNeXtInference.
    """

    def __init__(self):
        if not CNN_ANALYSIS_AVAILABLE or ConvNeXtInference is None:
            raise RuntimeError("ConvNeXt inference module is not available.")

        self.classifier = ConvNeXtInference()
        self.model_name = self.classifier.model_name
        self.model_version = self.classifier.model_version

        print("\\nPotato CNN initialized successfully.")
        print("Active architecture:", self.model_name)
        print("Active model version:", self.model_version)

    def preprocess_image(self, image):
        return self.classifier.preprocess_image(image)

    def predict(self, image):
        result = self.classifier.predict(image)
        result["model_name"] = self.model_name
        result["model_version"] = self.model_version
        return result


def _serialize_source_documents(source_docs):
    """Convert RAG source documents into JSON-safe response objects."""
    serialized = []

    for doc in source_docs or []:
        try:
            metadata = doc.metadata if hasattr(doc, "metadata") else {}
            metadata = metadata if isinstance(metadata, dict) else {}
            source = metadata.get("source")
            page_content = (
                doc.page_content
                if hasattr(doc, "page_content")
                else str(doc)
            )

            safe_metadata = {}
            for key, value in metadata.items():
                try:
                    json.dumps(value)
                    safe_metadata[str(key)] = value
                except (TypeError, ValueError):
                    safe_metadata[str(key)] = str(value)

        except Exception:
            source = None
            page_content = str(doc)
            safe_metadata = {}

        serialized.append({
            "source": str(source) if source is not None else None,
            "page_content": str(page_content),
            "metadata": safe_metadata,
        })

    return serialized


def _build_language_query(user_query: str, language: str) -> str:
    """Append the requested response-language instruction when required."""
    if (language or "").strip().lower() in {"hindi", "hi"}:
        return (
            user_query
            + "\\n\\nIMPORTANT: Respond in Hindi (हिंदी में उत्तर दें)."
        )
    return user_query


def _run_rag_query(user_query: str, language: str = "English") -> Dict[str, Any]:
    """
    Run the project's existing Phase-2 RAG service.

    rag_chat() is the active RAG integration in this backend. There is no
    initialized LangChain qa_chain in this application.
    """
    query = _build_language_query(user_query, language)
    result = rag_chat(query)

    if not isinstance(result, dict):
        return {
            "answer": str(result),
            "sources": [],
            "confidence": 0,
            "language": language,
        }

    return result


def _project_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _phase5_profile_path() -> str:
    return os.path.join(_project_root(), "data", "COT", "phase5_weight_profile.json")


def _load_phase5_profile_if_available() -> Dict[str, Any]:
    path = _phase5_profile_path()
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _compact_phase_state(state: Dict[str, Any]) -> Dict[str, Any]:
    """Persist only compact state; Phase 03/04 can be recomputed from answers."""
    compact = {
        "version": state.get("version"),
        "chat_id": state.get("chat_id"),
        "created_at": state.get("created_at"),
        "updated_at": state.get("updated_at"),
        "completed": bool(state.get("completed", False)),
        "step_index": int(state.get("step_index", 0)),
        "factor_sequence": state.get("factor_sequence", []),
        "answers": state.get("answers", {}),
        "history": state.get("history", []),
    }
    # Keep phase4 decision if present and completed.
    if isinstance(state.get("phase4"), dict):
        compact["phase4"] = state.get("phase4")
    return compact


def _extract_latest_phase_state(chat_id: str) -> Optional[Dict[str, Any]]:
    messages = get_messages(chat_id)
    for row in reversed(messages):
        metadata = row[3] if len(row) > 3 else None
        if isinstance(metadata, dict) and isinstance(metadata.get(PHASE_DIAGNOSIS_STATE_KEY), dict):
            return metadata.get(PHASE_DIAGNOSIS_STATE_KEY)
    return None


def _persist_phase_message(chat_id: str, sender: str, content: str, state: Dict[str, Any]) -> None:
    add_message(
        chat_id,
        sender,
        content,
        metadata={
            PHASE_DIAGNOSIS_STATE_KEY: _compact_phase_state(state),
            "phase_diagnosis": True,
        },
    )


def _apply_phase5_profile(state: Dict[str, Any]) -> Dict[str, Any]:
    """Apply tuned Phase 05 profile on top of Phase 02 state after each answer."""
    global phase_schema, phase5_profile
    if phase_schema is None:
        return state

    weights_override = phase5_profile.get("factor_weights") if isinstance(phase5_profile, dict) else None
    scoring_cfg = phase5_profile.get("scoring_config") if isinstance(phase5_profile, dict) else None

    update_state_with_phase3(
        state,
        phase_schema,
        factor_weights_override=weights_override,
        scoring_config=scoring_cfg,
    )
    return state


def _ensure_phase_state(chat_id: str) -> Dict[str, Any]:
    global phase_schema
    prev = _extract_latest_phase_state(chat_id)
    state = build_phase2_initial_state(chat_id=chat_id, schema=phase_schema, existing_state=prev)
    _apply_phase5_profile(state)
    return state


def _diagnosis_turn_response(chat_id: str, message: str, state: Dict[str, Any]) -> DiagnosisTurnResponse:
    summary = build_phase2_summary(state)
    return DiagnosisTurnResponse(
        chat_id=chat_id,
        completed=bool(summary.get("completed", False)),
        message=message,
        next_question=get_current_question(state),
        progress=summary.get("progress", {}),
        phase3=summary.get("phase3", {}),
        phase4=summary.get("phase4", {}),
        state=summary,
    )


def _build_next_question_message(state: Dict[str, Any]) -> str:
    next_question = get_current_question(state)
    if not next_question:
        return "[diagnosis] No pending question."
    q_no = int(state.get("step_index", 0)) + 1
    return f"[diagnosis] Q{q_no}: {next_question}"


def _build_final_diagnosis_message(state: Dict[str, Any]) -> str:
    phase4 = state.get("phase4", {}) if isinstance(state.get("phase4"), dict) else {}
    disease = phase4.get("selected_disease_name") or phase4.get("selected_disease_id") or "Unknown"
    confidence = float(phase4.get("confidence", 0.0) or 0.0)
    return f"[diagnosis] Final Disease Suggestion: {disease} (confidence {confidence:.0%})"

# Startup and Shutdown events
@app.on_event("startup")
async def startup_event():
    """Initialize database and load local image models."""
    global cnn_classifier, image_analyzer, workflow_manager
    global phase_schema, phase5_profile

    print(" Starting Aloo Sahayak API...")

    # Initialize database.
    try:
        init_db()
        print(" Database initialized successfully")
    except Exception as exc:
        print(f" Database initialization failed: {exc}")
        raise

    # Phase-2 RAG services initialize lazily inside rag_chat().
    print("Phase-2 multilingual RAG service will initialize on first request.")

    # Load the adapted ConvNeXt model independently of CLIP.
    cnn_classifier = None
    if CNN_ANALYSIS_AVAILABLE:
        try:
            cnn_classifier = PotatoCNNClassifier()
            app.state.cnn_classifier = cnn_classifier
            print(" Adapted ConvNeXt CNN classifier loaded successfully")
        except Exception as exc:
            cnn_classifier = None
            app.state.cnn_classifier = None
            api_logger.exception(
                "ConvNeXt initialization failed; CNN image predictions are unavailable."
            )
            print(f" ConvNeXt initialization failed (non-fatal): {exc}")
    else:
        app.state.cnn_classifier = None
        print(" ConvNeXt module not available; continuing without CNN.")

    # Load CLIP image analyzer independently. Failure does not disable CNN.
    image_analyzer = None
    if IMAGE_ANALYSIS_AVAILABLE:
        try:
            image_analyzer = CLIPDiseaseAnalyzer(load_faiss_index=True)
            print(" CLIP image analyzer loaded successfully")
        except Exception as exc:
            image_analyzer = None
            api_logger.exception("CLIP initialization failed; continuing without CLIP.")
            print(f" CLIP image analyzer failed (non-fatal): {exc}")

    # Initialize segmentation independently; it is optional.
    try:
        segmentation_service = PotatoSegmentationService()
    except Exception as exc:
        api_logger.exception(
            "Segmentation initialization failed; continuing without segmentation."
        )
        segmentation_error = str(exc)

        class DisabledSegmentationService:
            enabled = False

            def predict(self, image_rgb):
                return {
                    "status": "unavailable",
                    "message": segmentation_error,
                }

        segmentation_service = DisabledSegmentationService()

    workflow_manager = WorkflowManager(
        segmentation_service=segmentation_service,
        clip_analyzer=image_analyzer,
        segmentation_fail_open=True,
    )
    app.state.workflow_manager = workflow_manager
    app.state.image_analyzer = image_analyzer

    # Load Phase diagnosis assets (non-blocking).
    try:
        phase_schema = load_phase1_canonical_schema()
        print(" Phase diagnosis schema loaded")
    except Exception as exc:
        phase_schema = None
        print(f" Phase diagnosis schema load failed (non-fatal): {exc}")

    phase5_profile = _load_phase5_profile_if_available()
    if phase5_profile:
        print(" Phase 05 calibration profile loaded")
    else:
        print(" Phase 05 calibration profile not found; using default scoring")

    print(" API startup complete!")


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    print(" Shutting down Aloo Sahayak API...")

# ==================== Health Check ====================
@app.get("/api/health", response_model=HealthResponse)
async def health_check():
    """Check API health status"""
    return HealthResponse(
        status="healthy",
        message="API is running",
        database=DATABASE_TYPE
    )

# ==================== Chat Endpoints ====================

@app.get("/api/chats", response_model=List[ChatResponse])
async def list_chats():
    """Get all chats"""
    try:
        chats_data = get_chats()
        chats = []
        
        for chat_id, name, created_at in chats_data:
            messages = get_messages(chat_id)
            chats.append(ChatResponse(
                id=chat_id,
                name=name,
                created_at=created_at,
                message_count=len(messages) // 2  # Divide by 2 (user + assistant)
            ))
        
        return chats
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/chats", response_model=ChatResponse)
async def create_chat(chat: ChatCreate):
    """Create a new chat"""
    try:
        chat_id = str(uuid.uuid4())
        add_chat(chat_id, chat.name)
        
        return ChatResponse(
            id=chat_id,
            name=chat.name,
            created_at=get_chats()[0][2],  # Get created_at from newly created chat
            message_count=0
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/chats/{chat_id}", response_model=ChatDetailResponse)
async def get_chat(chat_id: str):
    """Get chat details with messages"""
    try:
        chats = get_chats()
        chat_found = False
        chat_name = None
        created_at = None
        
        for cid, name, created in chats:
            if cid == chat_id:
                chat_found = True
                chat_name = name
                created_at = created
                break
        
        if not chat_found:
            raise HTTPException(status_code=404, detail="Chat not found")
        
        messages = get_messages(chat_id)
        message_list = []
        for i, msg in enumerate(messages):
            sender = msg[0]
            content = msg[1]
            timestamp = msg[2]
            metadata = msg[3] if len(msg) > 3 else None
            message_list.append(
                MessageResponse(
                    id=i,
                    sender=sender,
                    content=content,
                    timestamp=timestamp,
                    metadata=metadata
                )
            )
        
        return ChatDetailResponse(
            id=chat_id,
            name=chat_name,
            created_at=created_at,
            messages=message_list
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.put("/api/chats/{chat_id}", response_model=ChatResponse)
async def update_chat(chat_id: str, chat: ChatRename):
    """Rename a chat"""
    try:
        chats = get_chats()
        chat_found = False
        
        for cid, name, created in chats:
            if cid == chat_id:
                chat_found = True
                created_at = created
                break
        
        if not chat_found:
            raise HTTPException(status_code=404, detail="Chat not found")
        
        db_rename_chat(chat_id, chat.new_name)
        
        return ChatResponse(
            id=chat_id,
            name=chat.new_name,
            created_at=created_at
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/api/chats/{chat_id}")
async def delete_chat(chat_id: str):
    """Delete a chat"""
    try:
        db_delete_chat(chat_id)
        return {"status": "success", "message": "Chat deleted"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ==================== Phase Diagnosis Endpoints ====================

@app.post("/api/chats/{chat_id}/diagnosis/start", response_model=DiagnosisTurnResponse)
async def diagnosis_start(chat_id: str, request: DiagnosisStartRequest):
    """Start or resume deterministic phase diagnosis workflow for a chat."""
    global phase_schema
    try:
        if phase_schema is None:
            raise HTTPException(status_code=503, detail="Phase diagnosis schema is not available")

        state = _ensure_phase_state(chat_id)
        message = "Diagnosis session started."

        if request.initial_observation and not state.get("completed", False):
            add_message(
                chat_id,
                "user",
                f"[diagnosis] {request.initial_observation}",
                metadata={"phase_diagnosis": True},
            )
            message = "Initial observation recorded."

        assistant_msg = _build_next_question_message(state)
        _persist_phase_message(chat_id, "assistant", assistant_msg, state)
        return _diagnosis_turn_response(chat_id, assistant_msg.replace("[diagnosis] ", "", 1), state)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/chats/{chat_id}/diagnosis/answer", response_model=DiagnosisTurnResponse)
async def diagnosis_answer(chat_id: str, request: DiagnosisAnswerRequest):
    """Submit one answer for the current factor in diagnosis workflow."""
    global phase_schema
    try:
        if phase_schema is None:
            raise HTTPException(status_code=503, detail="Phase diagnosis schema is not available")

        state = _ensure_phase_state(chat_id)
        if state.get("completed", False):
            _persist_phase_message(chat_id, "assistant", "[diagnosis] already completed", state)
            return _diagnosis_turn_response(chat_id, "Questionnaire already completed.", state)

        submit_phase2_answer(
            state,
            request.answer,
            schema=phase_schema,
            use_phase4_llm=request.use_llm,
        )

        # Re-apply tuned calibration after each turn.
        _apply_phase5_profile(state)

        if state.get("completed", False):
            update_state_with_phase4(state, use_llm=request.use_llm)

        add_message(
            chat_id,
            "user",
            f"[diagnosis] {request.answer}",
            metadata={"phase_diagnosis": True},
        )

        if state.get("completed", False):
            assistant_msg = _build_final_diagnosis_message(state)
        else:
            assistant_msg = _build_next_question_message(state)

        _persist_phase_message(chat_id, "assistant", assistant_msg, state)
        return _diagnosis_turn_response(chat_id, assistant_msg.replace("[diagnosis] ", "", 1), state)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/chats/{chat_id}/diagnosis/state", response_model=DiagnosisTurnResponse)
async def diagnosis_state(chat_id: str):
    """Fetch latest persisted diagnosis state for a chat."""
    try:
        state = _extract_latest_phase_state(chat_id)
        if not state:
            raise HTTPException(status_code=404, detail="Diagnosis session not started")
        return _diagnosis_turn_response(chat_id, "Diagnosis state loaded.", state)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ==================== Message Endpoints ====================

@app.get("/api/chats/{chat_id}/messages", response_model=List[MessageResponse])
async def get_chat_messages(chat_id: str):
    """Get all messages for a chat"""
    try:
        messages = get_messages(chat_id)
        
        result = []
        for i, msg in enumerate(messages):
            sender = msg[0]
            content = msg[1]
            timestamp = msg[2]
            metadata = msg[3] if len(msg) > 3 else None
            result.append(MessageResponse(id=i, sender=sender, content=content, timestamp=timestamp, metadata=metadata))
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/chats/{chat_id}/messages")
async def send_message(chat_id: str, message: MessageCreate):
    """Send message and get AI response (non-streaming)"""
    request_id = str(uuid.uuid4())[:8]
    request_start = time.perf_counter()
    
    try:
        log_query_start(api_logger, request_id, message.content[:100])
        
        if qa_chain is None:
            raise HTTPException(status_code=500, detail="RAG chain not loaded")
        
        user_query = message.content
        
        # Add user message to database
        db_start = time.perf_counter()
        add_message(
            chat_id,
            "user",
            user_query,
            metadata=None,
        )
        db_elapsed = time.perf_counter() - db_start
        
        log_timing(api_logger, "DB_ADD_USER_MESSAGE", {
            'duration_ms': round(db_elapsed * 1000, 2)
        })
        
        # Get chat history for context
        hist_start = time.perf_counter()
        messages = get_messages(chat_id)
        chat_history = [
            (msg[0], msg[1]) 
            for msg in messages[:-1]  # Exclude latest user message
            if msg[0] in ["user", "assistant"]
        ]
        
        # Reconstruct alternating pairs for context
        reconstructed_history = []
        for i in range(0, len(chat_history), 2):
            if i + 1 < len(chat_history):
                reconstructed_history.append((chat_history[i][1], chat_history[i+1][1]))
        
        hist_elapsed = time.perf_counter() - hist_start
        log_timing(api_logger, "HISTORY_RETRIEVAL", {
            'duration_ms': round(hist_elapsed * 1000, 2),
            'history_items': len(reconstructed_history)
        })
        
        # Add language instruction
        if message.language == "Hindi":
            query = user_query + "\n\nIMPORTANT: Respond to this question in Hindi (हिंदी में उत्तर दें)."
        else:
            query = user_query
        
        # =========================
        # Generate AI Response
        # =========================

        chain_start = time.perf_counter()

        response = _run_rag_query(
            user_query,
            message.language,
        )

        chain_elapsed = time.perf_counter() - chain_start

        log_timing(
            api_logger,
            "AI_CHAIN_INVOCATION",
            {
                "duration_ms": round(
                    chain_elapsed * 1000,
                    2
                )
            }
        )

        # Extract Response

        ai_response = response.get(
            "answer",
            ""
        )

        source_docs = response.get(
            "sources",
            []
        )

        confidence = response.get(
            "confidence",
            0
        )

        language = response.get(
            "language",
            "en"
        )
        
        serialized_sources = _serialize_source_documents(source_docs)

        # Add AI message to database
        db_ai_start = time.perf_counter()
        assistant_metadata = {"source_documents": serialized_sources}
        add_message(chat_id, "assistant", ai_response, metadata=assistant_metadata)
        db_ai_elapsed = time.perf_counter() - db_ai_start
        
        log_timing(api_logger, "DB_ADD_AI_MESSAGE", {
            'duration_ms': round(db_ai_elapsed * 1000, 2),
            'response_length': len(ai_response)
        })

        total_time = time.perf_counter() - request_start
        log_query_complete(api_logger, request_id, total_time, "SUCCESS")

        return {
            "user_message": user_query,
            "ai_response": ai_response,
            "sources_count": len(serialized_sources),
            "source_documents": serialized_sources,
            "language": message.language,
            "timings": {"total_ms": round(total_time * 1000, 2)}
        }
    except HTTPException:
        raise
    except Exception as e:
        total_time = time.perf_counter() - request_start
        log_query_complete(api_logger, request_id, total_time, f"FAILED: {type(e).__name__}")
        api_logger.error(f"Error in send_message: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# ==================== WebSocket for Streaming ====================

@app.websocket("/api/ws/chats/{chat_id}/stream")
async def websocket_stream(websocket: WebSocket, chat_id: str):
    """
    WebSocket chat endpoint.

    The active Phase-2 rag_chat service exposes a synchronous complete-answer
    interface, not the old qa_chain.stream interface. This endpoint preserves
    the existing WebSocket message protocol and sends the RAG answer as one
    content chunk followed by the complete event.
    """
    request_id = str(uuid.uuid4())[:8]
    request_start = time.perf_counter()

    await websocket.accept()

    try:
        while True:
            data = await websocket.receive_json()
            user_query = (data.get("message") or "").strip()
            language = data.get("language", "English")

            if not user_query:
                await websocket.send_json({
                    "type": "error",
                    "error": "Message content is required",
                })
                continue

            log_query_start(api_logger, request_id, user_query[:100])

            add_message(chat_id, "user", user_query, metadata=None)

            await websocket.send_json({
                "type": "user_received",
                "message": user_query,
            })
            await websocket.send_json({
                "type": "thinking",
                "message": "Searching knowledge base...",
            })

            stream_start = time.perf_counter()
            loop = asyncio.get_running_loop()
            queue: asyncio.Queue = asyncio.Queue()

            def run_blocking_rag():
                try:
                    result = _run_rag_query(user_query, language)
                    loop.call_soon_threadsafe(queue.put_nowait, {
                        "type": "complete",
                        "result": result,
                    })
                except Exception as exc:
                    loop.call_soon_threadsafe(queue.put_nowait, {
                        "type": "error",
                        "content": str(exc),
                    })

            thread = threading.Thread(target=run_blocking_rag, daemon=True)
            thread.start()

            stream_output = await queue.get()

            if stream_output.get("type") == "error":
                await websocket.send_json({
                    "type": "error",
                    "error": stream_output.get("content", "RAG request failed"),
                })
                log_query_complete(
                    api_logger,
                    request_id,
                    time.perf_counter() - request_start,
                    "FAILED",
                )
                continue

            result = stream_output["result"]
            full_response = str(result.get("answer", "") or "")
            serialized_sources = _serialize_source_documents(
                result.get("sources", [])
            )
            elapsed = time.perf_counter() - stream_start

            if full_response:
                await websocket.send_json({
                    "type": "chunk",
                    "content": full_response,
                })

            await websocket.send_json({
                "type": "complete",
                "content": full_response,
                "sources_count": len(serialized_sources),
                "source_documents": serialized_sources,
                "timings": {
                    "first_chunk_ms": round(elapsed * 1000, 2) if full_response else None,
                    "total_ms": round(elapsed * 1000, 2),
                },
            })

            add_message(
                chat_id,
                "assistant",
                full_response,
                metadata={"source_documents": serialized_sources},
            )

            log_query_complete(
                api_logger,
                request_id,
                time.perf_counter() - request_start,
                "SUCCESS",
            )

    except WebSocketDisconnect:
        api_logger.info(
            f"WebSocket client disconnected - request_id={request_id}"
        )
    except Exception as exc:
        api_logger.exception(f"WebSocket error: {exc}")
        try:
            await websocket.send_json({
                "type": "error",
                "error": str(exc),
            })
        except Exception:
            pass


# ==================== Image Analysis Endpoint ====================

@app.post("/api/analyze-image")
async def analyze_image(
    image: UploadFile = File(...),
    chat_id: str = Form(...),
    language: str = Form("English"),
    trigger_rag: bool = Form(True),
):
    """
    Run the adapted ConvNeXt model on an uploaded potato image.

    CNN inference is local and independent of CLIP and Dynamic CoT.
    CLIP and segmentation are optional supporting visual analyses.
    RAG explanation is optional and uses the existing rag_chat service.
    """
    request_id = str(uuid.uuid4())[:8]
    request_start = time.perf_counter()

    try:
        if cnn_classifier is None and image_analyzer is None:
            raise HTTPException(
                status_code=503,
                detail=(
                    "Image analysis is unavailable. Neither the ConvNeXt CNN "
                    "classifier nor the CLIP analyzer could be initialized."
                ),
            )

        image_bytes = await image.read()
        if not image_bytes:
            raise HTTPException(status_code=400, detail="Uploaded image is empty.")

        try:
            pil_image = PILImage.open(io.BytesIO(image_bytes)).convert("RGB")
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid image file.")

        log_query_start(
            api_logger,
            request_id,
            f"IMAGE_ANALYSIS: {image.filename or 'uploaded image'}",
        )

        # ----------------------------------------------------
        # 1. ConvNeXt CNN inference (independent model)
        # ----------------------------------------------------
        cnn_result = None
        cnn_elapsed_ms = None

        if cnn_classifier is not None:
            cnn_start = time.perf_counter()
            try:
                cnn_result = cnn_classifier.predict(pil_image)
                cnn_elapsed_ms = round(
                    (time.perf_counter() - cnn_start) * 1000,
                    2,
                )
            except Exception as exc:
                api_logger.exception("ConvNeXt prediction failed.")
                cnn_result = {
                    "status": "unavailable",
                    "error": str(exc),
                    "prediction": None,
                    "confidence": None,
                    "confidence_type": "softmax_score_not_calibrated",
                    "top_predictions": [],
                    "all_scores": {},
                }

        # ----------------------------------------------------
        # 2. Optional CLIP + segmentation supporting analysis
        # ----------------------------------------------------
        visual_result = {
            "clip": None,
            "evidence": {},
            "segmentation": {"status": "unavailable"},
            "severity": None,
            "visualizations": {},
        }

        if workflow_manager is not None:
            try:
                visual_output = workflow_manager.analyze_visual(pil_image)
                if isinstance(visual_output, dict):
                    visual_result.update(visual_output)
            except Exception as exc:
                api_logger.exception(
                    "Optional CLIP/segmentation visual analysis failed."
                )
                visual_result["visual_analysis_error"] = str(exc)

        clip_result = visual_result.get("clip")
        if not isinstance(clip_result, dict):
            clip_result = {}

        clip_prediction = (
            clip_result.get("display_name")
            or clip_result.get("prediction")
        )
        clip_confidence = clip_result.get("confidence")

        cnn_prediction = (
            cnn_result.get("prediction")
            if isinstance(cnn_result, dict)
            else None
        )
        cnn_confidence = (
            cnn_result.get("confidence")
            if isinstance(cnn_result, dict)
            else None
        )

        # The primary prediction is ConvNeXt when available. CLIP is retained
        # separately and is not allowed to overwrite or alter the CNN output.
        primary_prediction = cnn_prediction or clip_prediction or "Unknown Disease"
        primary_confidence = (
            cnn_confidence
            if cnn_prediction is not None
            else clip_confidence
        )

        matched_images = []
        for matched in (clip_result.get("matched_ref_images") or [])[:5]:
            matched_images.append({
                "image_path": matched.get("image_path", ""),
                "disease": matched.get("display_name", "Unknown"),
                "similarity_score": round(
                    float(matched.get("similarity_score", 0.0) or 0.0),
                    4,
                ),
            })

        cnn_top_candidates = (
            cnn_result.get("top_predictions", [])
            if isinstance(cnn_result, dict)
            else []
        )
        clip_candidates = clip_result.get("all_candidates", [])

        rag_query = (
            "Explain the potato disease classification and provide "
            "evidence-based symptoms, causes, and management guidance. "
            f"ConvNeXt prediction: {cnn_prediction or 'not available'}. "
            f"ConvNeXt score: {cnn_confidence if cnn_confidence is not None else 'not available'}. "
            f"CLIP reference match: {clip_prediction or 'not available'}. "
            "Treat the model outputs as image-based evidence, not as a "
            "confirmed field diagnosis. Explain uncertainty and relevant "
            "differential diagnoses."
        )

        response_data = {
            # Backward-compatible fields consumed by the existing frontend.
            "prediction": primary_prediction,
            "confidence": primary_confidence,
            "top_candidates": (
                cnn_top_candidates if cnn_top_candidates else clip_candidates
            ),
            "matched_ref_images": matched_images,
            "visual_evidence": visual_result.get("evidence", {}),
            "segmentation": visual_result.get("segmentation"),
            "severity": visual_result.get("severity"),
            "visualizations": visual_result.get("visualizations", {}),

            # Explicit independent model outputs.
            "cnn": cnn_result,
            "cnn_prediction": cnn_prediction,
            "cnn_confidence": cnn_confidence,
            "cnn_confidence_type": (
                cnn_result.get("confidence_type")
                if isinstance(cnn_result, dict)
                else None
            ),
            "cnn_top_predictions": cnn_top_candidates,
            "cnn_model_name": (
                cnn_result.get("model_name")
                if isinstance(cnn_result, dict)
                else None
            ),
            "cnn_model_version": (
                cnn_result.get("model_version")
                if isinstance(cnn_result, dict)
                else None
            ),
            "clip": clip_result or None,
            "clip_prediction": clip_prediction,
            "clip_confidence": clip_confidence,
            "rag_query": rag_query,
            "rag_response": None,
            "source_documents": [],
            "rag_status": "not_requested" if not trigger_rag else "pending",
            "model_timings": {
                "cnn_ms": cnn_elapsed_ms,
            },
        }

        # ----------------------------------------------------
        # 3. Optional RAG explanation (both CNN and CLIP evidence)
        # ----------------------------------------------------
        if trigger_rag:
            rag_start = time.perf_counter()
            rag_result = _run_rag_query(rag_query, language)

            rag_answer = str(rag_result.get("answer", "") or "")
            serialized_sources = _serialize_source_documents(
                rag_result.get("sources", [])
            )

            response_data["rag_response"] = rag_answer
            response_data["source_documents"] = serialized_sources
            response_data["rag_status"] = "success"
            response_data["model_timings"]["rag_ms"] = round(
                (time.perf_counter() - rag_start) * 1000,
                2,
            )

            # Preserve the image and analysis metadata in chat history.
            image_b64 = base64.b64encode(image_bytes).decode("utf-8")
            user_message = (
                f"[Image uploaded: {image.filename or 'uploaded image'}]\\n"
                f"{rag_query}"
            )

            add_message(
                chat_id,
                "user",
                user_message,
                metadata={
                    "image_analysis": True,
                    "image_b64": image_b64,
                    "image_filename": image.filename,
                    "cnn_prediction": cnn_prediction,
                    "cnn_confidence": cnn_confidence,
                    "clip_prediction": clip_prediction,
                },
            )

            assistant_metadata = {
                "source_documents": serialized_sources,
                "image_analysis": True,
                "cnn": cnn_result,
                "clip_prediction": clip_prediction,
                "clip_confidence": clip_confidence,
                "matched_ref_images": matched_images,
                "visual_evidence": visual_result.get("evidence", {}),
                "severity": visual_result.get("severity"),
            }
            add_message(
                chat_id,
                "assistant",
                rag_answer,
                metadata=assistant_metadata,
            )

        total_time = time.perf_counter() - request_start
        response_data["timings"] = {
            "total_ms": round(total_time * 1000, 2),
        }

        log_query_complete(
            api_logger,
            request_id,
            total_time,
            "SUCCESS",
        )
        return response_data

    except HTTPException:
        raise
    except Exception as exc:
        total_time = time.perf_counter() - request_start
        log_query_complete(
            api_logger,
            request_id,
            total_time,
            f"FAILED: {type(exc).__name__}",
        )
        api_logger.exception(f"Error in analyze_image: {exc}")
        raise HTTPException(
            status_code=500,
            detail="Image analysis failed. Check backend logs for details.",
        )


# ==================== Error Handlers ====================

@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """Custom HTTP exception handler"""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": True,
            "status_code": exc.status_code,
            "detail": exc.detail
        },
    )

@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    """General exception handler"""
    return JSONResponse(
        status_code=500,
        content={
            "error": True,
            "status_code": 500,
            "detail": "Internal server error"
        },
    )

# Root endpoint
@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Aloo Sahayak API",
        "version": "1.0.0",
        "docs": "/api/docs",
        "status": "running"
    }

if __name__ == "__main__":
    import uvicorn

    print(f"Starting API on {API_HOST}:{API_PORT}")
    print(f"Database: {DATABASE_TYPE}")
    print(f"Debug: {DEBUG}")
    print(f"API Documentation: http://{API_HOST}:{API_PORT}/api/docs")

    uvicorn.run(
        "backend.main:app",
        host=API_HOST,
        port=API_PORT,
        reload=False,
    )