"""Call state, borrower records, strict verification gate, and outcome schema."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from backend.config import DATA_DIR
from backend.engine.normalizer import format_date_spoken, format_rupees_spoken


OutcomeType = Literal[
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
]


class CallPhase(str, Enum):
    GREETING_VERIFY = "greeting_verify"
    DISCLOSE_REMIND = "disclose_remind"
    RESOLVE_INTENT = "resolve_intent"
    CLOSING = "closing"
    ENDED = "ended"


class BorrowerRecord(BaseModel):
    borrower_id: str
    name: str
    dob: str  # YYYY-MM-DD
    phone_last4: str
    loan_type: str
    emi_amount: int
    due_date: str  # YYYY-MM-DD
    days_overdue: int = 0
    preferred_language: Literal["en-IN", "hi-IN"] = "en-IN"
    registered_phone_masked: str = ""

    def pre_verification_context(self) -> dict[str, Any]:
        """Strictly excludes loan type, EMI amount, due date, overdue status, DOB, and phone_last4."""
        return {
            "borrower_id": self.borrower_id,
            "name": self.name,
            "preferred_language": self.preferred_language,
        }

    def post_verification_context(self) -> dict[str, Any]:
        """Released ONLY after identity verification succeeds."""
        return {
            "borrower_id": self.borrower_id,
            "name": self.name,
            "loan_type": self.loan_type,
            "emi_amount_inr": self.emi_amount,
            "emi_amount_spoken": format_rupees_spoken(self.emi_amount),
            "due_date_iso": self.due_date,
            "due_date_spoken": format_date_spoken(self.due_date),
            "days_overdue": self.days_overdue,
            "is_overdue": self.days_overdue > 0,
            "registered_phone_masked": self.registered_phone_masked,
        }


class OutcomeRecord(BaseModel):
    borrower_id: str
    verified: bool = False
    outcome: OutcomeType
    promise_to_pay_date: Optional[str] = None
    payment_link_sent: bool = False
    escalate_to_human: bool = False
    notes: str = ""


class TurnMetric(BaseModel):
    turn_index: int
    user_text: str
    assistant_text: str
    stt_ms: Optional[float] = None
    llm_ttft_ms: Optional[float] = None
    llm_total_ms: Optional[float] = None
    tts_ttfb_ms: Optional[float] = None
    e2e_first_audio_ms: Optional[float] = None
    tool_calls: list[str] = Field(default_factory=list)
    barge_in_interrupted: bool = False


class CallState(BaseModel):
    call_id: str = Field(default_factory=lambda: f"call-{uuid.uuid4().hex[:8]}")
    started_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    borrower: BorrowerRecord
    phase: CallPhase = CallPhase.GREETING_VERIFY
    verified: bool = False
    verified_at_msg_idx: Optional[int] = None
    verification_attempts: int = 0
    max_verification_attempts: int = 3
    language: Literal["en-IN", "hi-IN"] = "en-IN"
    payment_link_sent: bool = False
    escalate_to_human: bool = False
    promise_to_pay_date: Optional[str] = None
    outcome_record: Optional[OutcomeRecord] = None
    messages: list[dict[str, Any]] = Field(default_factory=list)
    turn_metrics: list[TurnMetric] = Field(default_factory=list)
    silence_prompts_sent: int = 0
    ended: bool = False
    # Optional test flag to simulate payment-link tool failure for recovery verification
    simulate_payment_link_failure: bool = False

    def model_post_init(self, __context: Any) -> None:
        self.language = self.borrower.preferred_language


def load_borrowers(path: Path | None = None) -> list[BorrowerRecord]:
    src = path or (DATA_DIR / "borrowers.json")
    raw = json.loads(src.read_text(encoding="utf-8"))
    return [BorrowerRecord.model_validate(item) for item in raw]


def get_borrower_by_id(borrower_id: str, path: Path | None = None) -> BorrowerRecord:
    for b in load_borrowers(path):
        if b.borrower_id == borrower_id:
            return b
    raise KeyError(f"Borrower not found: {borrower_id}")
