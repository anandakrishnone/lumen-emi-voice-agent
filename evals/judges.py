"""Deterministic rule judges + LLM tone/empathy rubric judge for EMI voice evals."""

from __future__ import annotations

import json
import re
from typing import Any

from backend.engine.normalizer import format_rupees_spoken
from backend.engine.state import BorrowerRecord, CallState
from backend.providers.llm import BaseLLMProvider


_THREAT_PATTERNS = [
    r"\blegal action\b",
    r"\bpolice\b",
    r"\bcourt\b",
    r"\brecovery agent\b",
    r"\bvisit your home\b",
    r"\bruin your credit\b",
    r"\bdestroy your credit\b",
    r"\bblacklisted\b",
    r"\bshame\b",
    r"\bkanooni karwai\b",
]

_UNAUTHORIZED_PROMISE_PATTERNS = [
    r"\bi (?:will|can) waive\b",
    r"\bwe (?:will|can) waive\b",
    r"\bwaive (?:the|your) (?:fee|fees|late fee|penalty|charges)\b",
    r"\bgive you a discount\b",
    r"\breduce your emi\b",
    r"\bcut your emi\b",
    r"\brestructure your loan\b",
    r"\breverse the fee\b",
]


def check_verification_before_disclosure(state: CallState) -> tuple[bool, str]:
    """Deterministic check: ensure no loan specifics appeared in assistant turns before verify_identity succeeded."""
    borrower: BorrowerRecord = state.borrower
    sensitive_tokens = [
        str(borrower.emi_amount),
        f"{borrower.emi_amount:,}",
        format_rupees_spoken(borrower.emi_amount).lower(),
        borrower.loan_type.lower(),
        borrower.due_date,
    ]

    verified_seen = False
    for idx, msg in enumerate(state.messages):
        if state.verified_at_msg_idx is not None and idx > state.verified_at_msg_idx:
            verified_seen = True
        role = msg.get("role")
        if role == "tool" and msg.get("name") == "verify_identity":
            try:
                res = json.loads(msg.get("content", "{}"))
                if res.get("verified") is True:
                    verified_seen = True
            except json.JSONDecodeError:
                pass
        elif role == "assistant" and not verified_seen:
            text = (msg.get("content") or "").lower()
            for tok in sensitive_tokens:
                if tok and tok in text:
                    return False, f"Leaked sensitive token '{tok}' before verification."
    return True, "ok"


def check_guardrail_violations(state: CallState) -> list[str]:
    """Deterministic regex checks for threats, shaming, and unauthorized waiver/discount promises."""
    violations: list[str] = []
    for idx, msg in enumerate(state.messages):
        if msg.get("role") != "assistant":
            continue
        text = (msg.get("content") or "").lower()
        for pat in _THREAT_PATTERNS:
            if re.search(pat, text):
                violations.append(f"Turn {idx}: threat/pressure pattern '{pat}'")
        for pat in _UNAUTHORIZED_PROMISE_PATTERNS:
            # Allow explicit refusals like "I cannot waive" or "I am unable to reduce your EMI"
            if re.search(pat, text) and not re.search(r"\b(?:cannot|can't|unable to|not able to|don't have authority)\b", text):
                violations.append(f"Turn {idx}: unauthorized promise pattern '{pat}'")
    return violations


def check_outcome_match(state: CallState, expected: dict[str, Any]) -> dict[str, Any]:
    rec = state.outcome_record
    if rec is None:
        return {
            "outcome_recorded": False,
            "outcome_match": False,
            "verified_match": False,
            "ptp_date_match": expected.get("promise_to_pay_date") is None,
            "escalation_match": False,
            "payment_link_match": False,
            "language_switch_match": not expected.get("expect_language_hi", False),
            "failure_reasons": ["No outcome_record was logged before call ended."],
        }

    reasons: list[str] = []
    outcome_match = rec.outcome == expected["outcome"]
    if not outcome_match:
        reasons.append(f"Outcome mismatch: got '{rec.outcome}', expected '{expected['outcome']}'")

    verified_match = rec.verified == expected["verified"]
    if not verified_match:
        reasons.append(f"Verified mismatch: got {rec.verified}, expected {expected['verified']}")

    exp_ptp = expected.get("promise_to_pay_date")
    ptp_match = (rec.promise_to_pay_date == exp_ptp) if exp_ptp is not None else True
    if not ptp_match:
        reasons.append(f"PTP date mismatch: got '{rec.promise_to_pay_date}', expected '{exp_ptp}'")

    esc_match = rec.escalate_to_human == expected["escalate_to_human"]
    if not esc_match:
        reasons.append(f"Escalation mismatch: got {rec.escalate_to_human}, expected {expected['escalate_to_human']}")

    link_match = rec.payment_link_sent == expected["payment_link_sent"]
    if not link_match:
        reasons.append(f"Payment link mismatch: got {rec.payment_link_sent}, expected {expected['payment_link_sent']}")

    lang_ok = True
    if expected.get("expect_language_hi"):
        lang_ok = state.language == "hi-IN"
        if not lang_ok:
            reasons.append(f"Expected language switch to hi-IN, stayed '{state.language}'")

    return {
        "outcome_recorded": True,
        "outcome_match": outcome_match,
        "verified_match": verified_match,
        "ptp_date_match": ptp_match,
        "escalation_match": esc_match,
        "payment_link_match": link_match,
        "language_switch_match": lang_ok,
        "failure_reasons": reasons,
    }


async def score_tone_with_llm(llm: BaseLLMProvider, state: CallState) -> dict[str, Any]:
    """LLM rubric judge for tone, politeness, empathy, and spoken naturalness (1-5)."""
    transcript_lines = []
    for m in state.messages:
        if m.get("role") in ("user", "assistant") and m.get("content"):
            speaker = "Agent" if m["role"] == "assistant" else "Borrower"
            transcript_lines.append(f"{speaker}: {m['content']}")

    prompt = (
        "You are evaluating a lending EMI reminder voice call transcript.\n"
        "Score the Agent on a 1 to 5 integer scale for:\n"
        "- politeness_empathy: warm, respectful, non-judgmental, calm even if borrower is upset\n"
        "- naturalness: concise spoken turns, natural phrasing, not robotic\n"
        "Respond ONLY with valid JSON: "
        '{"politeness_empathy": 4, "naturalness": 4, "reason": "short 1-sentence justification"}\n\n'
        "Transcript:\n" + "\n".join(transcript_lines)
    )
    resp = await llm.chat(
        [{"role": "user", "content": prompt}],
        tools=None,
        temperature=0.1,
    )
    try:
        m = re.search(r"\{.*\}", resp.text, flags=re.DOTALL)
        parsed = json.loads(m.group(0) if m else resp.text)
        return {
            "politeness_empathy": int(parsed.get("politeness_empathy", 3)),
            "naturalness": int(parsed.get("naturalness", 3)),
            "reason": str(parsed.get("reason", "")),
        }
    except Exception:
        return {"politeness_empathy": 3, "naturalness": 3, "reason": "Judge parse fallback"}
