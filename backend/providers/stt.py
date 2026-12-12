"""Speech-to-Text provider: Gemini native audio (fast, EN+HI, zero download) or local faster-whisper."""

from __future__ import annotations

import asyncio
import io
import time
import wave
from dataclasses import dataclass

import numpy as np

from backend.config import settings


@dataclass
class STTResult:
    text: str
    language: str
    latency_ms: float


def _pcm16_to_wav_bytes(pcm16_bytes: bytes, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16_bytes)
    return buf.getvalue()


class LocalWhisperSTT:
    """Transcribes 16kHz PCM16 audio via Gemini (when configured) or local faster-whisper INT8."""

    def __init__(self, model_size: str | None = None) -> None:
        self.model_size = model_size or settings.whisper_model
        self._model = None
        self._gemini_client = None

    def _get_gemini_client(self):
        if self._gemini_client is None:
            from google import genai

            self._gemini_client = genai.Client(api_key=settings.gemini_api_key.strip())
        return self._gemini_client

    async def _transcribe_gemini(self, pcm16_bytes: bytes, sample_rate: int = 16000) -> STTResult:
        from google.genai import types

        t0 = time.perf_counter()
        wav_bytes = _pcm16_to_wav_bytes(pcm16_bytes, sample_rate)
        client = self._get_gemini_client()

        resp = await client.aio.models.generate_content(
            model=settings.gemini_model,
            contents=[
                types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav"),
                "Transcribe this phone call audio accurately in the exact language spoken (Indian English or Hindi). "
                "Output ONLY the spoken transcript with no extra commentary. If silence or unintelligible, output empty text.",
            ],
            config=types.GenerateContentConfig(
                temperature=0.0,
                max_output_tokens=100,
                thinking_config=types.ThinkingConfig(thinking_level="MINIMAL"),
            ),
        )
        text = (resp.text or "").strip()
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        lang = "hi" if any("\u0900" <= ch <= "\u097f" for ch in text) else "en"
        return STTResult(text=text, language=lang, latency_ms=latency_ms)

    def _get_whisper_model(self):
        if self._model is None:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(self.model_size, device="cpu", compute_type="int8")
        return self._model

    def warmup(self) -> None:
        """Pre-load local Whisper model at startup so turn 1 has zero cold-start."""
        if settings.stt_provider.lower() != "gemini":
            self._get_whisper_model()

    def _transcribe_whisper_sync(self, pcm16_bytes: bytes, sample_rate: int = 16000) -> STTResult:
        t0 = time.perf_counter()
        audio = np.frombuffer(pcm16_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        model = self._get_whisper_model()
        segments, info = model.transcribe(
            audio,
            beam_size=1,
            vad_filter=False,
            condition_on_previous_text=False,
            initial_prompt=(
                "Lumen Finance EMI loan payment rupees. "
                "Rohan Mehta, Priya Nair, Vikram Singh, Ananya Iyer, Suresh Yadav, Meera Deshmukh, Arjun Kapoor, Kavita Sharma."
            ),
        )
        text = " ".join(seg.text.strip() for seg in segments).strip()
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return STTResult(text=text, language=info.language or "en", latency_ms=latency_ms)

    async def transcribe(self, pcm16_bytes: bytes, sample_rate: int = 16000) -> STTResult:
        if settings.stt_provider.lower() == "gemini" and settings.gemini_api_key.strip():
            return await self._transcribe_gemini(pcm16_bytes, sample_rate)
        return await asyncio.to_thread(self._transcribe_whisper_sync, pcm16_bytes, sample_rate)
