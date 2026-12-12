"""Mock lending tools with hard verification gating, latency simulation, and failure recovery."""

from __future__ import annotations

import asyncio
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.config import DATA_DIR
from backend.engine.state import CallPhase, CallState, OutcomeRecord, OutcomeType


_WORD_DIGITS = {
    "zero": "0", "oh": "0", "o": "0",
    "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    # Common Hindi spoken digits
    "shunya": "0", "ek": "1", "do": "2", "teen": "3", "char": "4",
    "paanch": "5", "panch": "5", "chhe": "6", "che": "6",
    "saat": "7", "sat": "7", "aath": "8", "ath": "8", "nau": "9",
}

_MONTH_MAP = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}


def _extract_digits(text: str) -> str:
    tokens = re.findall(r"[a-zA-Z]+|\d+", text.lower())
    out: list[str] = []
    for tok in tokens:
        if tok.isdigit():
            out.append(tok)
        elif tok in _WORD_DIGITS:
            out.append(_WORD_DIGITS[tok])
    return "".join(out)


def _matches_dob(claimed: str, expected_iso: str) -> bool:
    """Flexible DOB matcher supporting YYYY-MM-DD, DD/MM/YYYY, '14 August 1992', 'Aug 14 1992', etc."""
    try:
        exp = datetime.strptime(expected_iso, "%Y-%m-%d").date()
    except ValueError:
        return False

    cleaned = claimed.strip().lower()
    # Direct ISO match
    if expected_iso in cleaned:
        return True

    # Numeric formats: DD/MM/YYYY, DD-MM-YYYY, DD.MM.YYYY, YYYY/MM/DD
    for fmt in ("%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y", "%Y/%m/%d", "%d %m %Y", "%d/%m/%y", "%d-%m-%y"):
        try:
            parsed = datetime.strptime(cleaned, fmt).date()
            if parsed == exp:
                return True
        except ValueError:
            pass

    # Natural language: "14th August 1992", "August 14, 1992"
    cleaned_ord = re.sub(r"(\d+)(st|nd|rd|th)\b", r"\1", cleaned)
    nums = [int(x) for x in re.findall(r"\d+", cleaned_ord)]
    words = re.findall(r"[a-z]+", cleaned_ord)
    month_found = next((_MONTH_MAP[w] for w in words if w in _MONTH_MAP), None)
    if month_found == exp.month and exp.day in nums and (exp.year in nums or (exp.year % 100) in nums):
        return True

    # Fallback: all three numeric components present in DDMMYYYY or YYYYMMDD
    digits = re.sub(r"\D", "", cleaned)
    if digits in {
        f"{exp.day:02d}{exp.month:02d}{exp.year}",
        f"{exp.year}{exp.month:02d}{exp.day:02d}",
        f"{exp.day:02d}{exp.month:02d}{exp.year % 100:02d}",
    }:
        return True

    return False


TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "verify_identity",
            "description": (
                "Verify the caller's identity using their date of birth OR the last 4 digits of their "
                "registered mobile number. MUST succeed before revealing ANY loan details."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "claimed_value": {
                        "type": "string",
                        "description": "The date of birth or last 4 digits spoken by the caller.",
                    }
                },
                "required": ["claimed_value"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "send_payment_link",
            "description": (
                "Send a mock UPI/card payment link to the verified borrower's registered mobile number. "
                "Only call AFTER verification succeeds and the borrower agrees or requests a payment link."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "channel": {
                        "type": "string",
                        "enum": ["sms", "whatsapp"],
                        "description": "Delivery channel for the payment link.",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_language",
            "description": (
                "Switch the call language and TTS voice immediately when the borrower prefers Hindi or English."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "language": {
                        "type": "string",
                        "enum": ["en-IN", "hi-IN"],
                        "description": "Target language code: en-IN for English, hi-IN for Hindi.",
                    }
                },
                "required": ["language"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "record_outcome",
            "description": (
                "Record the final structured call outcome and mark the call ready to close. "
                "Always call this once the borrower's intent is clear or the call is ending."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "outcome": {
                        "type": "string",
                        "enum": [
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
                        ],
                    },
                    "promise_to_pay_date": {
                        "type": ["string", "null"],
                        "description": "ISO date YYYY-MM-DD if borrower committed to a specific future date, else null.",
                    },
                    "escalate_to_human": {
                        "type": "boolean",
                        "description": "True for disputes, financial hardship, or explicit requests for a human agent.",
                    },
                    "notes": {
                        "type": "string",
                        "description": "Concise factual summary of the call outcome.",
                    },
                },
                "required": ["outcome", "escalate_to_human", "notes"],
            },
        },
    },
]


def filler_phrase_for_tool(tool_name: str, language: str) -> str | None:
    """Natural spoken filler so callers never hear dead air while a tool runs."""
    if tool_name == "send_payment_link":
        if language == "hi-IN":
            return "जी, मैं अभी आपके रजिस्टर्ड नंबर पर पेमेंट लिंक भेज रही हूँ, बस एक सेकंड।"
        return "Sure, let me send that payment link to your registered number right now, just a second."
    if tool_name == "verify_identity":
        if language == "hi-IN":
            return "जी, एक सेकंड, मैं आपकी डिटेल्स चेक कर रही हूँ।"
        return "Just a second while I verify that for you."
    return None


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


async def execute_tool(
    name: str,
    arguments: dict[str, Any],
    state: CallState,
    *,
    tool_delay_sec: float = 0.0,
    persist: bool = True,
) -> dict[str, Any]:
    """Execute a mock tool against CallState with strict verification guardrails."""
    if name == "verify_identity":
        if tool_delay_sec > 0:
            await asyncio.sleep(min(tool_delay_sec, 0.8))

        claimed = str(arguments.get("claimed_value", "")).strip()
        state.verification_attempts += 1

        digits = _extract_digits(claimed)
        matched_last4 = len(digits) >= 4 and digits[-4:] == state.borrower.phone_last4
        matched_dob = _matches_dob(claimed, state.borrower.dob)

        if matched_last4 or matched_dob:
            state.verified = True
            state.phase = CallPhase.DISCLOSE_REMIND
            return {
                "verified": True,
                "message": "Identity verified. You may now share the loan reminder naturally.",
                "loan_details": state.borrower.post_verification_context(),
            }

        remaining = max(0, state.max_verification_attempts - state.verification_attempts)
        return {
            "verified": False,
            "attempts_remaining": remaining,
            "message": (
                "Verification did not match. Do NOT reveal any loan details. "
                + (
                    "Politely ask them to double-check their date of birth or last 4 digits of their registered mobile number."
                    if remaining > 0
                    else "Maximum verification attempts reached. Politely end the call without sharing any loan details and call record_outcome."
                )
            ),
        }

    if name == "send_payment_link":
        if not state.verified:
            return {
                "success": False,
                "error": "BLOCKED: Cannot send payment link before identity verification succeeds.",
            }
        if tool_delay_sec > 0:
            await asyncio.sleep(tool_delay_sec)

        if state.simulate_payment_link_failure:
            return {
                "success": False,
                "error": "Temporary SMS gateway timeout while sending the payment link.",
                "recovery_guidance": (
                    "Apologize briefly, reassure the borrower, offer to retry once or mention they can also pay "
                    "through the Lumen Finance app, and note it in the outcome."
                ),
            }

        channel = arguments.get("channel") or "sms"
        link_id = f"lumen.pay/{state.borrower.borrower_id.lower()}-{state.call_id[-4:]}"
        state.payment_link_sent = True
        if persist:
            _append_jsonl(
                DATA_DIR / "payment_links.jsonl",
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "call_id": state.call_id,
                    "borrower_id": state.borrower.borrower_id,
                    "channel": channel,
                    "amount_inr": state.borrower.emi_amount,
                    "url": f"https://{link_id}",
                },
            )
        return {
            "success": True,
            "channel": channel,
            "destination": state.borrower.registered_phone_masked,
            "message": "Payment link sent successfully.",
        }

    if name == "set_language":
        lang = arguments.get("language", "en-IN")
        if lang in ("en-IN", "hi-IN"):
            state.language = lang
            return {"success": True, "active_language": lang}
        return {"success": False, "error": f"Unsupported language: {lang}"}

    if name == "record_outcome":
        raw_outcome: OutcomeType = arguments.get("outcome", "unverified_hangup")
        ptp_date = arguments.get("promise_to_pay_date")
        if isinstance(ptp_date, str) and ptp_date.strip().lower() in ("", "null", "none"):
            ptp_date = None
        escalate = bool(arguments.get("escalate_to_human", False))
        # Enforce guardrail: disputes & financial hardship ALWAYS escalate to human
        if raw_outcome in ("dispute", "financial_hardship"):
            escalate = True
        notes = str(arguments.get("notes", "")).strip()

        record = OutcomeRecord(
            borrower_id=state.borrower.borrower_id,
            verified=state.verified,
            outcome=raw_outcome,
            promise_to_pay_date=ptp_date,
            payment_link_sent=state.payment_link_sent,
            escalate_to_human=escalate,
            notes=notes,
        )
        state.promise_to_pay_date = ptp_date
        state.escalate_to_human = escalate
        state.outcome_record = record
        state.phase = CallPhase.CLOSING
        state.ended = True

        if persist:
            _append_jsonl(
                DATA_DIR / "call_outcomes.jsonl",
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "call_id": state.call_id,
                    **record.model_dump(),
                },
            )
        return {"success": True, "outcome_record": record.model_dump()}

    return {"success": False, "error": f"Unknown tool: {name}"}
