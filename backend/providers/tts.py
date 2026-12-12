"""Streaming Text-to-Speech via edge-tts (Indian English + Hindi Neural voices) with offline macOS fallback."""

from __future__ import annotations

import asyncio
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from backend.config import settings


@dataclass
class TTSChunk:
    audio_bytes: bytes
    mime_type: str
    ttfb_ms: float
    total_ms: float


class VoiceTTSProvider:
    """Generates natural Indian English & Hindi neural audio with fast TTFB and offline fallback."""

    def __init__(self, voice_en: str | None = None, voice_hi: str | None = None) -> None:
        self.voice_en = voice_en or settings.tts_voice_en
        self.voice_hi = voice_hi or settings.tts_voice_hi
        self._cache: dict[tuple[str, str], TTSChunk] = {}

    def voice_for_language(self, language: str) -> str:
        return self.voice_hi if language == "hi-IN" else self.voice_en

    async def synthesize(self, text: str, language: str = "en-IN") -> TTSChunk:
        cache_key = (text.strip(), language)
        if cache_key in self._cache:
            cached = self._cache[cache_key]
            return TTSChunk(audio_bytes=cached.audio_bytes, mime_type=cached.mime_type, ttfb_ms=0.5, total_ms=0.5)

        if settings.tts_provider == "say":
            chunk = await self._synthesize_macos_say(text, language)
        else:
            try:
                chunk = await self._synthesize_edge_tts(text, language)
            except Exception:
                # Graceful offline recovery fallback if Microsoft TTS endpoint is unreachable
                chunk = await self._synthesize_macos_say(text, language)

        if len(self._cache) < 128:
            self._cache[cache_key] = chunk
        return chunk

    async def _synthesize_edge_tts(self, text: str, language: str) -> TTSChunk:
        import edge_tts

        voice = self.voice_for_language(language)
        t0 = time.perf_counter()
        ttfb_ms: float | None = None
        buf = bytearray()

        communicate = edge_tts.Communicate(text=text, voice=voice, rate="+7%")
        async for chunk in communicate.stream():
            if chunk.get("type") == "audio":
                if ttfb_ms is None:
                    ttfb_ms = (time.perf_counter() - t0) * 1000.0
                buf.extend(chunk["data"])

        total_ms = (time.perf_counter() - t0) * 1000.0
        return TTSChunk(
            audio_bytes=bytes(buf),
            mime_type="audio/mpeg",
            ttfb_ms=round(ttfb_ms if ttfb_ms is not None else total_ms, 1),
            total_ms=round(total_ms, 1),
        )

    async def _synthesize_macos_say(self, text: str, language: str) -> TTSChunk:
        t0 = time.perf_counter()

        def _run() -> bytes:
            with tempfile.TemporaryDirectory() as td:
                aiff = Path(td) / "out.aiff"
                wav = Path(td) / "out.wav"
                voice = "Lekha" if language == "hi-IN" else "Rishi"
                cmd = ["say", "-v", voice, "-o", str(aiff), text]
                res = subprocess.run(cmd, capture_output=True)
                if res.returncode != 0:
                    subprocess.run(["say", "-o", str(aiff), text], check=True, capture_output=True)
                subprocess.run(
                    ["ffmpeg", "-y", "-i", str(aiff), "-ar", "24000", "-ac", "1", str(wav)],
                    check=True,
                    capture_output=True,
                )
                return wav.read_bytes()

        audio = await asyncio.to_thread(_run)
        total_ms = (time.perf_counter() - t0) * 1000.0
        return TTSChunk(
            audio_bytes=audio,
            mime_type="audio/wav",
            ttfb_ms=round(total_ms, 1),
            total_ms=round(total_ms, 1),
        )
