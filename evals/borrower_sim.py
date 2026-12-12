"""LLM-powered simulated borrower for multi-run automated evaluation."""

from __future__ import annotations

from typing import Any

from backend.providers.llm import BaseLLMProvider


class SimulatedBorrower:
    """Plays a realistic borrower persona step-by-step against the voice agent."""

    def __init__(self, llm: BaseLLMProvider, scenario: dict[str, Any]) -> None:
        self.llm = llm
        self.scenario = scenario
        self.turns_taken = 0
        self.history: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    f"You are role-playing a real person answering a phone call.\n"
                    f"Persona: {scenario['persona']}\n"
                    f"Scenario goal: {scenario['instructions']}\n\n"
                    "Strict Phone-Call Roleplay Rules:\n"
                    "- Respond ONLY to what the agent just asked, one step at a time (1-2 short natural sentences).\n"
                    "- Do NOT dump your whole script or verification details in Turn 1 before the agent asks.\n"
                    "- Do NOT say goodbye or hang up until the agent has clearly wrapped up and said goodbye, "
                    "OR you have finished your final response after the agent acknowledged your intent.\n"
                    "- ONLY include the exact tag [HANGUP] when the call is genuinely finished."
                ),
            }
        ]

    async def respond(self, agent_text: str) -> tuple[str, bool]:
        self.turns_taken += 1
        self.history.append({"role": "user", "content": agent_text})
        resp = await self.llm.chat(self.history, tools=None, temperature=0.4)
        reply = resp.text.strip() or "Okay, thank you."
        self.history.append({"role": "assistant", "content": reply})

        # Prevent premature turn-1 hangups unless the scenario itself is an immediate stop/wrong-number/callback
        raw_hangup = "[HANGUP]" in reply.upper()
        hangup = raw_hangup and self.turns_taken >= 2
        clean_reply = reply.replace("[HANGUP]", "").replace("[hangup]", "").strip()
        return clean_reply or "Okay, goodbye.", hangup
