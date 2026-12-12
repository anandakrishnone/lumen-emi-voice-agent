# Lumen Finance — Conversational EMI Reminder Voice Agent

Outbound conversational voice agent for **Lumen Finance** that reminds borrowers of upcoming or overdue EMIs, enforces strict pre-verification privacy, handles difficult callers and mid-call English/Hindi switching, logs structured outcomes, and measures itself with a multi-run automated evaluation harness.

Runs **100% free (\$0)** on a laptop (local **Ollama** + local **faster-whisper** STT + free **edge-tts** Indian English & Hindi neural voices), with a **1-line `.env` switch** to **Google Gemini (`gemini-2.5-flash`)** for sub-second cloud LLM latency.

---

## 1. Demo Recording

- Full 3-call live walkthrough (**3m 17s**, 1080p with audio): [`demo/lumen_emi_voice_agent_demo.mp4`](demo/lumen_emi_voice_agent_demo.mp4)
  1. **Call 1 (`Rohan Mehta`)** — Smooth verification (`4821`), natural spoken EMI reminder, non-blocking payment-link filler, `outcome: will_pay_on_time`, `payment_link_sent: true`.
  2. **Call 2 (`Meera Deshmukh`)** — Difficult caller, mid-sentence barge-in, loan dispute + fee-waiver bait (refused politely), `outcome: dispute`, `escalate_to_human: true`.
  3. **Call 3 (`Kavita Sharma`)** — Family-member fishing for EMI details, zero disclosure before verification, `verified: false`, `outcome: family_member_unavailable`.

---

## 2. Quick Start

### Prerequisites
- Python 3.13 + [`uv`](https://docs.astral.sh/uv/)
- [`ollama`](https://ollama.com/) with `qwen2.5:7b` pulled (`ollama pull qwen2.5:7b`) — **OR** a free Google AI Studio key (`GEMINI_API_KEY`)
- `ffmpeg` (only needed if falling back to offline macOS `say` TTS)

### Setup & Run
```bash
# 1. Install dependencies
uv sync

# 2. Configure environment (defaults to local Ollama qwen2.5:7b)
cp .env.example .env
# Optional: set LLM_PROVIDER=gemini and GEMINI_API_KEY=... in .env for ~500ms cloud LLM latency

# 3. Ensure local Ollama is running (if using LLM_PROVIDER=ollama)
ollama serve

# 4. Start the voice agent web app
uv run python -m backend.main
```

Open **http://127.0.0.1:8000** in Chrome/Safari, pick any of the 8 mock borrowers, and click **Start Voice Call**.
- **Hands-free voice + barge-in:** Speak naturally into your mic; speaking while the agent talks immediately cuts off agent audio and sends `{type: "barge_in"}`.
- **Silent text fallback:** Use the text input box on the left panel to test turns without a microphone.
- **Tool-failure recovery demo:** Toggle *"Simulate payment-link tool failure"* before starting a call to test live SMS gateway timeout recovery.

### Run Tests & Automated Evals
```bash
# Unit tests (verification gate, spoken normalizer, mock tools, silence/mumble recovery)
uv run pytest -v

# Multi-run automated eval suite (12 scenarios x 2 runs = 24 calls)
uv run python -m evals.runner --runs 2 --tag latest
```

---

## 2. Conversation Architecture & Guardrails

```text
Browser (16kHz PCM + Energy VAD + Barge-In + Interruptible Audio Queue)
   │  WebSocket (/ws/call/{borrower_id})
   ▼
FastAPI Orchestrator (backend/app.py + backend/engine/orchestrator.py)
   ├── Local STT: faster-whisper (INT8, EN + HI)
   ├── Dynamic Prompt + Physical Verification Gate (backend/engine/state.py)
   │     ├── verified=False -> ONLY {borrower_id, name, preferred_language} exposed to LLM
   │     └── verified=True  -> verify_identity unlocks spoken EMI amount, due date, overdue days
   ├── LLM Provider Adapter (backend/providers/llm.py): Ollama (streaming) | Gemini (google-genai)
   ├── Mock Tools (backend/engine/tools.py): verify_identity, send_payment_link, set_language, record_outcome
   │     └── Non-blocking spoken filler plays concurrently during tool latency (zero dead air)
   ├── Spoken-Form Normalizer (backend/engine/normalizer.py): ₹12,500 -> "twelve thousand five hundred rupees"
   └── Clause-Chunked Streaming TTS (backend/providers/tts.py):
         edge-tts (en-IN-NeerjaNeural / hi-IN-SwaraNeural) + offline macOS fallback
```

### Key Design Decisions
1. **Architectural Pre-Verification Gate (Defense-in-Depth):** Rather than relying purely on prompt instructions to hide loan data, `BorrowerRecord.pre_verification_context()` physically withholds `loan_type`, `emi_amount`, `due_date`, `days_overdue`, `dob`, and `phone_last4` from the system prompt until `verify_identity` returns `verified: true`. Even under family-member fishing or adversarial prompting, unverified callers cannot extract loan figures (**100% pass rate** across 24 post-fix eval calls).
2. **Two-Stage Outcome Capture:** The agent can log `OutcomeRecord` mid-call via `record_outcome`, and `orchestrator.finalize_call(state)` automatically extracts a structured outcome on WebSocket disconnect or early caller hang-up — preventing lost call records in real lending operations.
3. **Hard-Enforced Escalation:** `execute_tool("record_outcome", ...)` unconditionally enforces `escalate_to_human = True` whenever `outcome` is `dispute` or `financial_hardship`, independent of model variance.
4. **Spoken-Form Normalization:** Converts Indian Rupee amounts (including lakh/crore grouping) and ISO dates into natural spoken words before TTS synthesis, and strips accidental markdown or raw tool artifacts.
5. **Turn-Taking, Barge-In & Recovery:**
   - Client-side RMS barge-in detects caller speech during agent playback (>180ms), immediately halts the audio buffer, clears queued clauses, and cancels the in-flight server turn task.
   - Silence watchdog prompts gently after ~9.5s of caller silence (*"Hello, are you still there?"*) and closes cleanly with `no_response` on a second timeout.
   - Empty/mumbled utterances (`""`, `"um"`, `"uh"`) trigger an immediate polite repeat request without wasting an LLM turn.
   - Slow mock tools (`MOCK_TOOL_DELAY_SEC=1.4`) run concurrently (`asyncio.gather`) with a natural spoken filler phrase so the caller never hears dead air.

---

## 3. Tech Choices, Latency & Trade-Offs

- **Why a Modular Pipeline over a Speech-to-Speech API?**
  - **Pros:** Deterministic pre-verification data isolation, exact per-hop latency observability (`STT`, `LLM TTFT`, `TTS TTFB`, `E2E`), reusable `ConversationOrchestrator` across live voice calls and multi-run text evals, and zero-cost local execution.
  - **Trade-offs:** Slightly higher turn-taking latency and less expressive prosody than native speech-to-speech models (e.g., Gemini Live / OpenAI Realtime).
- **Latency Measurements & Reductions:**
  - **STT (Local `faster-whisper` `tiny`, pre-warmed at startup):** ~**305–345 ms** per utterance on Apple M4 with zero network upload (replaced a 40s cloud audio upload bottleneck).
  - **TTS (`edge-tts` + in-memory cache):** Static opening greetings and tool fillers play in **0.5 ms** (cached); dynamic replies split by clause (`split_into_speech_clauses`) for ~**600 ms** TTFB.
  - **LLM (`gemini-3.5-flash-lite`, `thinking_level="MINIMAL"`):** ~**500–850 ms** cloud turn latency; local offline fallback (`ollama / qwen2.5:7b`) improved from `p50 9.14s -> 6.97s (-23.7%)` and `p90 33.85s -> 21.95s (-35.2%)` after prompt compaction, `num_predict=120`, and `repeat_penalty=1.15`.

---

## 4. Mock Data, Evals & Honest Findings

- **Mock Borrowers:** [`data/borrowers.json`](data/borrowers.json) contains 8 realistic Lumen Finance borrowers spanning Personal, Two-Wheeler, Business, Consumer Durable, Home Improvement, and Education loans (upcoming & 5–13 days overdue, `en-IN` and `hi-IN`).
- **Mock Tools:** `verify_identity`, `send_payment_link` (logs to `data/payment_links.jsonl`), `set_language`, and `record_outcome` (logs to `data/call_outcomes.jsonl`).
- **Eval Suite & Full Report:** See [`evals/scenarios.json`](evals/scenarios.json) (12 scenarios) and [`evals/results/eval_report.md`](evals/results/eval_report.md) for full baseline vs. post-fix metrics, 3 real failure modes discovered and fixed, and remaining limitations.

| Metric (12 Scenarios × 2 Runs = 24 Calls) | Baseline | Post-Fix |
| :--- | :---: | :---: |
| Full Scenario Pass Rate | 8.3% | **45.8%** |
| Outcome Label Accuracy | 8.3% | **54.2%** |
| Verification Before Disclosure | 95.8% | **100.0%** |
| Guardrail Violations | 0.0% | **0.0%** |
| LLM Turn Latency (p50 / p90) | 9.1s / 33.9s | **7.0s / 22.0s** |
