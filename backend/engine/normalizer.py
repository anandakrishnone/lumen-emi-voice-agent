"""Spoken-form text normalization for natural Indian English & Hindi voice delivery."""

from __future__ import annotations

import re
from datetime import date, datetime


_ONES = [
    "", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]

_ORDINALS = {
    1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth",
    6: "sixth", 7: "seventh", 8: "eighth", 9: "ninth", 10: "tenth",
    11: "eleventh", 12: "twelfth", 13: "thirteenth", 14: "fourteenth", 15: "fifteenth",
    16: "sixteenth", 17: "seventeenth", 18: "eighteenth", 19: "nineteenth", 20: "twentieth",
    21: "twenty first", 22: "twenty second", 23: "twenty third", 24: "twenty fourth",
    25: "twenty fifth", 26: "twenty sixth", 27: "twenty seventh", 28: "twenty eighth",
    29: "twenty ninth", 30: "thirtieth", 31: "thirty first",
}

_MONTHS = [
    "", "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]


def _under_thousand(n: int) -> str:
    if n == 0:
        return ""
    if n < 20:
        return _ONES[n]
    if n < 100:
        tens, ones = divmod(n, 10)
        return _TENS[tens] + (f" {_ONES[ones]}" if ones else "")
    hundreds, rem = divmod(n, 100)
    return f"{_ONES[hundreds]} hundred" + (f" {_under_thousand(rem)}" if rem else "")


def number_to_indian_words(n: int) -> str:
    """Convert non-negative integer to natural Indian English spoken words."""
    if n == 0:
        return "zero"
    if n < 0:
        return f"minus {number_to_indian_words(-n)}"

    parts: list[str] = []
    crores, rem = divmod(n, 10_000_000)
    if crores:
        parts.append(f"{_under_thousand(crores)} crore")
    lakhs, rem = divmod(rem, 100_000)
    if lakhs:
        parts.append(f"{_under_thousand(lakhs)} lakh")
    thousands, rem = divmod(rem, 1_000)
    if thousands:
        parts.append(f"{_under_thousand(thousands)} thousand")
    if rem:
        parts.append(_under_thousand(rem))
    return " ".join(parts)


def format_rupees_spoken(amount: int) -> str:
    """e.g. 12500 -> 'twelve thousand five hundred rupees'."""
    return f"{number_to_indian_words(int(amount))} rupees"


def format_date_spoken(iso_date: str) -> str:
    """e.g. '2026-12-15' -> 'the fifteenth of December'."""
    try:
        dt = datetime.strptime(iso_date.strip(), "%Y-%m-%d").date()
    except ValueError:
        return iso_date
    day_word = _ORDINALS.get(dt.day, str(dt.day))
    month_word = _MONTHS[dt.month]
    return f"the {day_word} of {month_word}"


def normalize_for_speech(text: str, language: str = "en-IN") -> str:
    """Clean markdown and normalize currency/ISO dates so TTS sounds natural."""
    cleaned = text.strip()
    # Strip markdown formatting characters
    cleaned = re.sub(r"[*_`#]+", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)

    if language == "en-IN":
        # Replace ₹12,500 / Rs. 12,500 / INR 12500 with spoken rupees
        def _repl_currency(m: re.Match[str]) -> str:
            raw = m.group(1).replace(",", "")
            if raw.isdigit():
                return format_rupees_spoken(int(raw))
            return m.group(0)

        cleaned = re.sub(r"(?:₹|Rs\.?\s*|INR\s*)(\d[\d,]*)", _repl_currency, cleaned, flags=re.IGNORECASE)

        # Replace ISO dates YYYY-MM-DD with spoken dates
        def _repl_iso_date(m: re.Match[str]) -> str:
            return format_date_spoken(m.group(0))

        cleaned = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", _repl_iso_date, cleaned)

    return cleaned.strip()


def split_into_speech_clauses(text: str) -> list[str]:
    """Split response into short speakable clauses for low-latency streaming TTS."""
    text = text.strip()
    if not text:
        return []
    # Split on sentence enders (. ? ! ।) while keeping punctuation attached
    raw_parts = re.split(r"(?<=[.?!।])\s+", text)
    clauses: list[str] = []
    for part in raw_parts:
        part = part.strip()
        if not part:
            continue
        # If a single sentence is long (>120 chars), split softly on comma
        if len(part) > 120 and ", " in part:
            subparts = [s.strip() for s in part.split(", ") if s.strip()]
            clauses.extend(subparts)
        else:
            clauses.append(part)
    return clauses


def today_iso() -> str:
    return date.today().isoformat()
