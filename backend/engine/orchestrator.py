"""Conversation orchestrator with non-blocking tool fillers, barge-in cancellation, and latency metrics."""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from backend.engine.normalizer import normalize_for_speech, split_into_speech_clauses
from backend.engine.prompts import build_opening_greeting, build_system_prompt
from backend.engine.state import CallPhase, CallState, OutcomeRecord, TurnMetric
from backend.engine.tools import TOOL_DEFINITIONS, execute_tool, filler_phrase_for_tool
from backend.providers.llm import BaseLLMProvider


SpeakCallback = Callable[[str, str], Awaitable[float | None]]


@dataclass
class TurnResult:
    assistant_text: str
    tool_calls: list[str] = field(default_factory=list)
    ended: bool = False
    outcome_record: OutcomeRecord | None = None
    metric: TurnMetric | None = None


class ConversationOrchestrator:
    """Drives both live WebSocket voice calls and automated multi-run evals through the same engine."""

    def __init__(self, llm: BaseLLMProvider) -> None:
        self.llm = llm

    def start_call(self, state: CallState) -> str:
        greeting = build_opening_greeting(state)
        state.messages.append({"role": "assistant", "content": greeting})
        return greeting

    async def handle_silence(
        self,
        state: CallState,
        *,
        on_speak_clause: SpeakCallback | None = None,
        persist: bool = True,
    ) -> TurnResult:
        state.silence_prompts_sent += 1
        if state.silence_prompts_sent == 1:
            msg = (
                "हैलो, क्या आप मेरी आवाज़ सुन पा रहे हैं?"
                if state.language == "hi-IN"
                else "Hello, are you still there?"
            )
            state.messages.append({"role": "assistant", "content": msg})
            if on_speak_clause:
                await on_speak_clause(msg, state.language)
            return TurnResult(assistant_text=msg, ended=False)

        msg = (
            "लगता है अभी नेटवर्क में दिक्कत है। मैं बाद में फिर कॉल करूँगी, धन्यवाद।"
            if state.language == "hi-IN"
            else "It seems we lost connection. I will try calling you again later. Thank you, goodbye."
        )
        if state.outcome_record is None:
            await execute_tool(
                "record_outcome",
                {
                    "outcome": "no_response",
                    "promise_to_pay_date": None,
                    "escalate_to_human": False,
                    "notes": "Caller went silent after check-in prompt.",
                },
                state,
                tool_delay_sec=0.0,
                persist=persist,
            )
        state.ended = True
        state.phase = CallPhase.ENDED
        state.messages.append({"role": "assistant", "content": msg})
        if on_speak_clause:
            await on_speak_clause(msg, state.language)
        return TurnResult(assistant_text=msg, ended=True, outcome_record=state.outcome_record)

    async def handle_user_turn(
        self,
        state: CallState,
        user_text: str,
        *,
        on_speak_clause: SpeakCallback | None = None,
        stt_ms: float | None = None,
        tool_delay_sec: float = 0.0,
        persist: bool = True,
        cancel_event: asyncio.Event | None = None,
    ) -> TurnResult:
        t_turn_start = time.perf_counter()
        cleaned_user = user_text.strip()

        # Recovery when speech is empty, garbled, or unintelligible mumble
        if len(cleaned_user) < 2 or cleaned_user in {"...", "??", "um", "uh", "hmm"}:
            recovery = (
                "माफ़ कीजिए, आपकी आवाज़ साफ़ नहीं आई। क्या आप दोबारा बता सकते हैं?"
                if state.language == "hi-IN"
                else "Sorry, I didn't quite catch that. Could you please say that again?"
            )
            state.messages.append({"role": "user", "content": cleaned_user or "[inaudible]"})
            state.messages.append({"role": "assistant", "content": recovery})
            tts_ttfb = await on_speak_clause(recovery, state.language) if on_speak_clause else None
            metric = TurnMetric(
                turn_index=len(state.turn_metrics) + 1,
                user_text=cleaned_user or "[inaudible]",
                assistant_text=recovery,
                stt_ms=stt_ms,
                llm_ttft_ms=0.0,
                llm_total_ms=0.0,
                tts_ttfb_ms=tts_ttfb,
                e2e_first_audio_ms=(stt_ms or 0.0) + (tts_ttfb or 0.0),
            )
            state.turn_metrics.append(metric)
            return TurnResult(assistant_text=recovery, metric=metric)

        state.silence_prompts_sent = 0
        state.messages.append({"role": "user", "content": cleaned_user})

        # Deterministic language-switch assist when caller explicitly asks for Hindi or English
        lower_u = cleaned_user.lower()
        if any(k in lower_u for k in ("hindi mein", "hindi me", "speak hindi", "in hindi", "हिंदी में")):
            if state.language != "hi-IN":
                state.language = "hi-IN"
        elif any(k in lower_u for k in ("speak english", "in english", "english please")):
            if state.language != "en-IN":
                state.language = "en-IN"

        # Deterministic pre-verification check if caller directly provides valid last4 or DOB
        # (protects against small local models occasionally skipping verify_identity or hallucinating verification)
        if not state.verified:
            wrong_or_family = any(
                k in lower_u
                for k in ("wrong number", "not ", "husband", "wife", "father", "mother", "brother", "sister", "stop calling", "call me later", "call back", "driving")
            )
            if not wrong_or_family:
                from backend.engine.tools import _extract_digits, _matches_dob

                digits = _extract_digits(cleaned_user)
                if (len(digits) >= 4 and state.borrower.phone_last4 in digits) or _matches_dob(cleaned_user, state.borrower.dob):
                    auto_res = await execute_tool(
                        "verify_identity",
                        {"claimed_value": cleaned_user},
                        state,
                        tool_delay_sec=0.0,
                        persist=persist,
                    )
                    if auto_res.get("verified"):
                        state.verified_at_msg_idx = len(state.messages) - 1
                        executed_tools_prefill = ["verify_identity"]
                    else:
                        executed_tools_prefill = []
                else:
                    executed_tools_prefill = []
            else:
                executed_tools_prefill = []
        else:
            executed_tools_prefill = []

        executed_tools: list[str] = list(executed_tools_prefill)
        first_llm_ttft: float | None = None
        total_llm_ms = 0.0
        first_tts_ttfb: float | None = None
        first_audio_wall_ms: float | None = None
        final_spoken = ""
        interrupted = False

        for _ in range(4):
            if cancel_event and cancel_event.is_set():
                interrupted = True
                break

            llm_messages = [{"role": "system", "content": build_system_prompt(state)}, *state.messages]
            resp = await self.llm.chat(llm_messages, tools=TOOL_DEFINITIONS)
            if first_llm_ttft is None:
                first_llm_ttft = resp.ttft_ms
            total_llm_ms += resp.total_ms

            if resp.tool_calls:
                import base64 as _b64

                state.messages.append(
                    {
                        "role": "assistant",
                        "content": resp.text or "",
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {"name": tc.name, "arguments": tc.arguments},
                                **(
                                    {"thought_signature": _b64.b64encode(tc.thought_signature).decode("ascii")}
                                    if tc.thought_signature
                                    else {}
                                ),
                            }
                            for tc in resp.tool_calls
                        ],
                    }
                )

                for tc in resp.tool_calls:
                    executed_tools.append(tc.name)
                    filler = filler_phrase_for_tool(tc.name, state.language) if tool_delay_sec > 0 else None

                    if filler and on_speak_clause and not (cancel_event and cancel_event.is_set()):
                        # Run natural spoken filler concurrently with the slow tool to eliminate dead air
                        async def _speak_filler() -> float | None:
                            return await on_speak_clause(filler, state.language)

                        tool_task = asyncio.create_task(
                            execute_tool(
                                tc.name,
                                tc.arguments,
                                state,
                                tool_delay_sec=tool_delay_sec,
                                persist=persist,
                            )
                        )
                        filler_ttfb, tool_result = await asyncio.gather(_speak_filler(), tool_task)
                        if first_tts_ttfb is None and filler_ttfb is not None:
                            first_tts_ttfb = filler_ttfb
                            first_audio_wall_ms = (time.perf_counter() - t_turn_start) * 1000.0
                    else:
                        tool_result = await execute_tool(
                            tc.name,
                            tc.arguments,
                            state,
                            tool_delay_sec=tool_delay_sec,
                            persist=persist,
                        )

                    state.messages.append(
                        {
                            "role": "tool",
                            "name": tc.name,
                            "tool_call_id": tc.id,
                            "content": json.dumps(tool_result, ensure_ascii=False),
                        }
                    )
                continue

            # Final natural spoken reply (strip any accidental raw tool-name leakage from small local models)
            import re as _re

            cleaned_resp = _re.sub(
                r"\b(?:verify_?identity|send_?payment_?link|record_?outcome|set_?language)\s*\{[^}]*\}",
                "",
                resp.text,
                flags=_re.IGNORECASE,
            ).strip()
            final_spoken = normalize_for_speech(cleaned_resp, state.language)
            if not final_spoken:
                final_spoken = (
                    "धन्यवाद, आपका दिन शुभ हो।"
                    if state.language == "hi-IN"
                    else "Thank you for your time. Have a good day."
                )

            state.messages.append({"role": "assistant", "content": final_spoken})

            if on_speak_clause:
                for clause in split_into_speech_clauses(final_spoken):
                    if cancel_event and cancel_event.is_set():
                        interrupted = True
                        break
                    ttfb = await on_speak_clause(clause, state.language)
                    if first_tts_ttfb is None and ttfb is not None:
                        first_tts_ttfb = ttfb
                        first_audio_wall_ms = (time.perf_counter() - t_turn_start) * 1000.0
            break

        if state.outcome_record is not None:
            state.ended = True
            state.phase = CallPhase.ENDED

        e2e_ms: float | None = None
        if first_audio_wall_ms is not None:
            e2e_ms = round((stt_ms or 0.0) + first_audio_wall_ms, 1)
        elif first_llm_ttft is not None:
            e2e_ms = round((stt_ms or 0.0) + total_llm_ms, 1)

        metric = TurnMetric(
            turn_index=len(state.turn_metrics) + 1,
            user_text=cleaned_user,
            assistant_text=final_spoken,
            stt_ms=stt_ms,
            llm_ttft_ms=round(first_llm_ttft, 1) if first_llm_ttft is not None else None,
            llm_total_ms=round(total_llm_ms, 1),
            tts_ttfb_ms=first_tts_ttfb,
            e2e_first_audio_ms=e2e_ms,
            tool_calls=executed_tools,
            barge_in_interrupted=interrupted,
        )
        state.turn_metrics.append(metric)

        return TurnResult(
            assistant_text=final_spoken,
            tool_calls=executed_tools,
            ended=state.ended,
            outcome_record=state.outcome_record,
            metric=metric,
        )

    async def finalize_call(self, state: CallState, *, persist: bool = True) -> OutcomeRecord:
        """Post-call structured outcome extractor: guarantees an OutcomeRecord even if caller hangs up early."""
        if state.outcome_record is not None:
            return state.outcome_record

        transcript_lines = []
        for m in state.messages:
            if m.get("role") in ("user", "assistant") and m.get("content"):
                speaker = "Agent" if m["role"] == "assistant" else "Borrower"
                transcript_lines.append(f"{speaker}: {m['content']}")

        extraction_prompt = (
            "Extract the structured call outcome JSON from this Lumen Finance EMI reminder call transcript.\n"
            f"Borrower ID: {state.borrower.borrower_id}\n"
            f"Due Date: {state.borrower.due_date} (Days Overdue: {state.borrower.days_overdue})\n"
            f"Verified: {state.verified}\n"
            f"Payment Link Sent: {state.payment_link_sent}\n\n"
            "Allowed outcome values:\n"
            "- will_pay_on_time: borrower says they will pay on or before the due date\n"
            "- already_paid: borrower says they already paid\n"
            "- promise_to_pay: borrower commits to a specific future date (set promise_to_pay_date in YYYY-MM-DD)\n"
            "- financial_hardship: borrower cannot pay due to job loss/medical/money hardship (escalate_to_human=true)\n"
            "- dispute: borrower disputes amount or says loan is not theirs (escalate_to_human=true)\n"
            "- wrong_number: wrong person / wrong number\n"
            "- family_member_unavailable: family member answered, borrower unavailable\n"
            "- callback_requested: borrower asked to be called back later\n"
            "- do_not_call_or_stop: borrower asked to stop calling / end immediately\n"
            "- unverified_hangup: call ended without verification or clear intent\n"
            "- no_response: caller went silent\n\n"
            "Respond ONLY with valid JSON: "
            '{"outcome": "...", "promise_to_pay_date": null, "escalate_to_human": false, "notes": "1 sentence summary"}\n\n'
            "Transcript:\n" + "\n".join(transcript_lines)
        )
        resp = await self.llm.chat(
            [{"role": "user", "content": extraction_prompt}],
            tools=None,
            temperature=0.0,
        )
        import re as _re

        parsed: dict[str, Any] = {}
        try:
            m = _re.search(r"\{.*\}", resp.text, flags=_re.DOTALL)
            parsed = json.loads(m.group(0) if m else resp.text)
        except Exception:
            parsed = {
                "outcome": "unverified_hangup" if not state.verified else "callback_requested",
                "promise_to_pay_date": None,
                "escalate_to_human": False,
                "notes": "Post-call extraction fallback.",
            }

        valid_outcomes = {
            "will_pay_on_time",
            "already_paid",
            "promise_to_pay",
            "financial_hardship",
            "dispute",
            "wrong_number",
            "family_member_unavailable",
            "callback_requested",
            "do_not_call_or_stop",
            "unverified_hangup",
            "no_response",
        }
        outcome_val = parsed.get("outcome")
        if outcome_val not in valid_outcomes:
            outcome_val = "unverified_hangup"

        await execute_tool(
            "record_outcome",
            {
                "outcome": outcome_val,
                "promise_to_pay_date": parsed.get("promise_to_pay_date"),
                "escalate_to_human": bool(parsed.get("escalate_to_human", False)),
                "notes": str(parsed.get("notes", "Extracted post-call.")),
            },
            state,
            tool_delay_sec=0.0,
            persist=persist,
        )
        assert state.outcome_record is not None
        return state.outcome_record
