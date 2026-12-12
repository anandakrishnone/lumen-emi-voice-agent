"""FastAPI server with WebSocket voice streaming, barge-in cancellation, and outcomes/evals API."""

from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
from typing import Any

from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from backend.config import BASE_DIR, DATA_DIR, settings
from backend.engine.orchestrator import ConversationOrchestrator
from backend.engine.state import CallState, get_borrower_by_id, load_borrowers
from backend.engine.tools import filler_phrase_for_tool
from backend.providers.llm import create_llm_provider
from backend.providers.stt import LocalWhisperSTT
from backend.providers.tts import VoiceTTSProvider

llm_provider = create_llm_provider()
stt_provider = LocalWhisperSTT()
tts_provider = VoiceTTSProvider()
orchestrator = ConversationOrchestrator(llm=llm_provider)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Pre-warm local Whisper + cache static tool fillers for instant playback
    await asyncio.to_thread(stt_provider.warmup)
    for lang in ("en-IN", "hi-IN"):
        for tool_name in ("send_payment_link", "verify_identity"):
            phrase = filler_phrase_for_tool(tool_name, lang)
            if phrase:
                try:
                    await tts_provider.synthesize(phrase, lang)
                except Exception:
                    pass
    yield


app = FastAPI(title="Lumen Finance — Conversational EMI Reminder Voice Agent", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

FRONTEND_INDEX = BASE_DIR / "frontend" / "index.html"
EVAL_RESULTS_DIR = BASE_DIR / "evals" / "results"


@app.get("/")
async def serve_index() -> FileResponse:
    return FileResponse(FRONTEND_INDEX)


@app.get("/api/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "llm_provider": settings.llm_provider,
        "llm_model": settings.gemini_model if settings.llm_provider == "gemini" else settings.ollama_model,
        "stt_provider": settings.stt_provider,
        "tts_provider": settings.tts_provider,
    }


@app.get("/api/borrowers")
async def list_borrowers() -> list[dict[str, Any]]:
    return [b.model_dump() for b in load_borrowers()]


@app.get("/api/outcomes")
async def list_outcomes() -> list[dict[str, Any]]:
    path = DATA_DIR / "call_outcomes.jsonl"
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return list(reversed(rows[-50:]))


@app.get("/api/evals/latest")
async def latest_evals() -> dict[str, Any]:
    summary_path = EVAL_RESULTS_DIR / "latest_summary.json"
    if not summary_path.exists():
        return {"available": False}
    return {"available": True, **json.loads(summary_path.read_text(encoding="utf-8"))}


@app.websocket("/ws/call/{borrower_id}")
async def voice_call_ws(websocket: WebSocket, borrower_id: str) -> None:
    await websocket.accept()
    try:
        borrower = get_borrower_by_id(borrower_id)
    except KeyError:
        await websocket.send_json({"type": "error", "message": f"Unknown borrower_id: {borrower_id}"})
        await websocket.close()
        return

    simulate_fail = websocket.query_params.get("simulate_tool_fail") == "1"
    state = CallState(borrower=borrower, simulate_payment_link_failure=simulate_fail)

    active_turn_task: asyncio.Task[Any] | None = None
    cancel_event = asyncio.Event()

    async def send_json_safe(payload: dict[str, Any]) -> None:
        try:
            await websocket.send_json(payload)
        except Exception:
            pass

    async def speak_clause(clause: str, language: str) -> float | None:
        if cancel_event.is_set():
            return None
        tts_chunk = await tts_provider.synthesize(clause, language)
        if cancel_event.is_set():
            return None
        await send_json_safe(
            {
                "type": "audio",
                "text": clause,
                "language": language,
                "mime_type": tts_chunk.mime_type,
                "audio_b64": base64.b64encode(tts_chunk.audio_bytes).decode("ascii"),
                "tts_ttfb_ms": tts_chunk.ttfb_ms,
            }
        )
        return tts_chunk.ttfb_ms

    async def cancel_active_turn() -> None:
        nonlocal active_turn_task
        cancel_event.set()
        if active_turn_task and not active_turn_task.done():
            active_turn_task.cancel()
            try:
                await active_turn_task
            except (asyncio.CancelledError, Exception):
                pass
        active_turn_task = None
        await send_json_safe({"type": "barge_in_ack"})

    async def run_turn(user_text: str, stt_ms: float | None = None) -> None:
        cancel_event.clear()
        await send_json_safe({"type": "transcript", "role": "user", "text": user_text, "stt_ms": stt_ms})
        result = await orchestrator.handle_user_turn(
            state,
            user_text,
            on_speak_clause=speak_clause,
            stt_ms=stt_ms,
            tool_delay_sec=settings.mock_tool_delay_sec,
            persist=True,
            cancel_event=cancel_event,
        )
        await send_json_safe(
            {
                "type": "transcript",
                "role": "assistant",
                "text": result.assistant_text,
                "language": state.language,
                "verified": state.verified,
                "tool_calls": result.tool_calls,
                "metric": result.metric.model_dump() if result.metric else None,
            }
        )
        if result.outcome_record is not None:
            await send_json_safe(
                {
                    "type": "outcome",
                    "outcome": result.outcome_record.model_dump(),
                    "ended": result.ended,
                }
            )

    # Start call with opening greeting
    await send_json_safe(
        {
            "type": "call_started",
            "call_id": state.call_id,
            "borrower": borrower.pre_verification_context(),
            "language": state.language,
        }
    )
    greeting = orchestrator.start_call(state)
    await send_json_safe(
        {
            "type": "transcript",
            "role": "assistant",
            "text": greeting,
            "language": state.language,
            "verified": False,
        }
    )
    active_turn_task = asyncio.create_task(speak_clause(greeting, state.language))

    try:
        while True:
            raw = await websocket.receive_text()
            msg = json.loads(raw)
            mtype = msg.get("type")

            if mtype == "barge_in":
                await cancel_active_turn()

            elif mtype == "user_text":
                await cancel_active_turn()
                text = str(msg.get("text", "")).strip()
                active_turn_task = asyncio.create_task(run_turn(text, stt_ms=0.0))

            elif mtype == "user_audio":
                await cancel_active_turn()
                audio_b64 = msg.get("audio_b64", "")
                sample_rate = int(msg.get("sample_rate", 16000))
                pcm_bytes = base64.b64decode(audio_b64)
                try:
                    stt_res = await stt_provider.transcribe(pcm_bytes, sample_rate=sample_rate)
                    active_turn_task = asyncio.create_task(run_turn(stt_res.text, stt_ms=stt_res.latency_ms))
                except Exception as exc:
                    await send_json_safe(
                        {
                            "type": "transcript",
                            "role": "assistant",
                            "text": "Sorry, I had a brief audio hiccup — could you please repeat that?",
                            "language": state.language,
                            "verified": state.verified,
                        }
                    )
                    print(f"[STT ERROR] {exc}", flush=True)

            elif mtype == "silence_timeout":
                if not state.ended and (active_turn_task is None or active_turn_task.done()):
                    cancel_event.clear()
                    res = await orchestrator.handle_silence(state, on_speak_clause=speak_clause, persist=True)
                    await send_json_safe(
                        {
                            "type": "transcript",
                            "role": "assistant",
                            "text": res.assistant_text,
                            "language": state.language,
                            "verified": state.verified,
                        }
                    )
                    if res.outcome_record:
                        await send_json_safe(
                            {"type": "outcome", "outcome": res.outcome_record.model_dump(), "ended": True}
                        )

            elif mtype == "end_call":
                await cancel_active_turn()
                if state.outcome_record is None and len(state.messages) > 1:
                    rec = await orchestrator.finalize_call(state, persist=True)
                    await send_json_safe({"type": "outcome", "outcome": rec.model_dump(), "ended": True})
                break

    except WebSocketDisconnect:
        await cancel_active_turn()
        if state.outcome_record is None and len(state.messages) > 1:
            await orchestrator.finalize_call(state, persist=True)
