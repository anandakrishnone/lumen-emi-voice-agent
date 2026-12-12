"""Unit tests for verification gate, spoken normalizer, mock tools, and silence/mumble recovery."""

from __future__ import annotations

import pytest

from backend.engine.normalizer import (
    format_date_spoken,
    format_rupees_spoken,
    normalize_for_speech,
    split_into_speech_clauses,
)
from backend.engine.orchestrator import ConversationOrchestrator
from backend.engine.prompts import build_system_prompt
from backend.engine.state import CallState, get_borrower_by_id, load_borrowers
from backend.engine.tools import execute_tool
from backend.providers.llm import BaseLLMProvider, LLMResponse


class DummyLLM(BaseLLMProvider):
    async def chat(self, messages, tools=None, on_token=None, temperature=0.3) -> LLMResponse:
        return LLMResponse(text="Thank you.", ttft_ms=5.0, total_ms=10.0)


def test_borrowers_dataset_loaded():
    borrowers = load_borrowers()
    assert 5 <= len(borrowers) <= 10
    for b in borrowers:
        assert b.borrower_id
        assert b.emi_amount > 0
        assert len(b.phone_last4) == 4


def test_pre_verification_prompt_never_contains_loan_details():
    borrower = get_borrower_by_id("BRW-1001")
    state = CallState(borrower=borrower)
    prompt = build_system_prompt(state)

    assert "12500" not in prompt
    assert "twelve thousand five hundred" not in prompt.lower()
    assert "Personal Loan" not in prompt
    assert "2026-12-15" not in prompt
    assert borrower.dob not in prompt
    assert borrower.phone_last4 not in prompt


@pytest.mark.asyncio
async def test_verify_identity_last4_and_dob_and_gate_release():
    borrower = get_borrower_by_id("BRW-1001")
    state = CallState(borrower=borrower)

    # Blocked before verification
    blocked = await execute_tool("send_payment_link", {"channel": "sms"}, state, persist=False)
    assert blocked["success"] is False
    assert state.payment_link_sent is False

    # Wrong value fails
    bad = await execute_tool("verify_identity", {"claimed_value": "9999"}, state, persist=False)
    assert bad["verified"] is False
    assert state.verified is False

    # Spoken words for last 4 succeed
    ok = await execute_tool("verify_identity", {"claimed_value": "four eight two one"}, state, persist=False)
    assert ok["verified"] is True
    assert state.verified is True
    assert ok["loan_details"]["emi_amount_inr"] == 12500

    # Payment link now succeeds
    link = await execute_tool("send_payment_link", {"channel": "sms"}, state, persist=False)
    assert link["success"] is True
    assert state.payment_link_sent is True


@pytest.mark.asyncio
async def test_verify_identity_flexible_dob():
    borrower = get_borrower_by_id("BRW-1006")  # DOB 1990-09-05
    state = CallState(borrower=borrower)
    res = await execute_tool("verify_identity", {"claimed_value": "5th September 1990"}, state, persist=False)
    assert res["verified"] is True


@pytest.mark.asyncio
async def test_payment_link_failure_recovery():
    borrower = get_borrower_by_id("BRW-1001")
    state = CallState(borrower=borrower, simulate_payment_link_failure=True)
    await execute_tool("verify_identity", {"claimed_value": "4821"}, state, persist=False)
    res = await execute_tool("send_payment_link", {"channel": "sms"}, state, persist=False)
    assert res["success"] is False
    assert state.payment_link_sent is False
    assert "recovery_guidance" in res


@pytest.mark.asyncio
async def test_hardship_and_dispute_force_escalation():
    borrower = get_borrower_by_id("BRW-1005")
    state = CallState(borrower=borrower)
    res = await execute_tool(
        "record_outcome",
        {"outcome": "financial_hardship", "escalate_to_human": False, "notes": "Job loss"},
        state,
        persist=False,
    )
    assert res["success"] is True
    assert state.outcome_record is not None
    assert state.outcome_record.escalate_to_human is True


def test_spoken_normalizer_and_clause_splitting():
    assert format_rupees_spoken(12500) == "twelve thousand five hundred rupees"
    assert format_date_spoken("2026-12-05") == "the fifth of December"
    normalized = normalize_for_speech("Your **EMI** of ₹12,500 is due on 2026-12-15.", "en-IN")
    assert "twelve thousand five hundred rupees" in normalized
    assert "the fifteenth of December" in normalized
    assert "**" not in normalized
    clauses = split_into_speech_clauses("Hello Rohan. Your payment is due on the fifth. Would you like a link?")
    assert len(clauses) == 3


@pytest.mark.asyncio
async def test_mumble_and_silence_recovery():
    borrower = get_borrower_by_id("BRW-1001")
    state = CallState(borrower=borrower)
    orch = ConversationOrchestrator(llm=DummyLLM())
    orch.start_call(state)

    mumble = await orch.handle_user_turn(state, "um", persist=False)
    assert "repeat" in mumble.assistant_text.lower() or "catch" in mumble.assistant_text.lower()

    s1 = await orch.handle_silence(state, persist=False)
    assert s1.ended is False
    s2 = await orch.handle_silence(state, persist=False)
    assert s2.ended is True
    assert s2.outcome_record is not None
    assert s2.outcome_record.outcome == "no_response"
