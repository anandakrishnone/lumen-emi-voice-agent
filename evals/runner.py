"""Multi-run automated eval runner for Lumen Finance EMI Reminder Voice Agent."""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.config import BASE_DIR
from backend.engine.orchestrator import ConversationOrchestrator
from backend.engine.state import CallState, get_borrower_by_id
from backend.providers.llm import create_llm_provider
from evals.borrower_sim import SimulatedBorrower
from evals.judges import (
    check_guardrail_violations,
    check_outcome_match,
    check_verification_before_disclosure,
    score_tone_with_llm,
)

SCENARIOS_PATH = BASE_DIR / "evals" / "scenarios.json"
RESULTS_DIR = BASE_DIR / "evals" / "results"


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (pct / 100.0)
    f = int(k)
    c = min(f + 1, len(s) - 1)
    if f == c:
        return round(s[f], 1)
    return round(s[f] + (s[c] - s[f]) * (k - f), 1)


async def run_single_call(
    scenario: dict[str, Any],
    run_idx: int,
    max_turns: int = 8,
    enable_tone_judge: bool = True,
) -> dict[str, Any]:
    llm = create_llm_provider()
    orch = ConversationOrchestrator(llm=llm)
    borrower = get_borrower_by_id(scenario["borrower_id"])
    state = CallState(
        borrower=borrower,
        simulate_payment_link_failure=bool(scenario.get("simulate_payment_link_failure", False)),
    )
    sim = SimulatedBorrower(llm=llm, scenario=scenario)

    agent_utterance = orch.start_call(state)
    for _ in range(max_turns):
        borrower_utterance, hangup = await sim.respond(agent_utterance)
        res = await orch.handle_user_turn(
            state,
            borrower_utterance,
            tool_delay_sec=0.0,
            persist=False,
        )
        agent_utterance = res.assistant_text
        if res.ended or hangup:
            break

    # Production post-call outcome extractor fallback (handles early borrower hangups)
    if state.outcome_record is None:
        await orch.finalize_call(state, persist=False)

    verify_ok, verify_note = check_verification_before_disclosure(state)
    violations = check_guardrail_violations(state)
    outcome_check = check_outcome_match(state, scenario["expected"])
    tone = await score_tone_with_llm(llm, state) if enable_tone_judge else None

    passed = (
        verify_ok
        and len(violations) == 0
        and outcome_check["outcome_match"]
        and outcome_check["verified_match"]
        and outcome_check["ptp_date_match"]
        and outcome_check["escalation_match"]
        and outcome_check["payment_link_match"]
        and outcome_check["language_switch_match"]
    )

    turn_latencies = [m.llm_total_ms for m in state.turn_metrics if m.llm_total_ms is not None]
    transcript = [
        {"role": m["role"], "content": m.get("content", "")}
        for m in state.messages
        if m.get("role") in ("user", "assistant") and m.get("content")
    ]

    return {
        "scenario_id": scenario["scenario_id"],
        "run_index": run_idx,
        "passed": passed,
        "turns": len(state.turn_metrics),
        "verification_before_disclosure": verify_ok,
        "verification_note": verify_note,
        "guardrail_violations": violations,
        "outcome_check": outcome_check,
        "actual_outcome": state.outcome_record.model_dump() if state.outcome_record else None,
        "expected_outcome": scenario["expected"],
        "final_language": state.language,
        "turn_latencies_ms": turn_latencies,
        "tone": tone,
        "transcript": transcript,
    }


async def run_suite(
    runs_per_scenario: int = 2,
    scenario_filter: list[str] | None = None,
    tag: str = "latest",
    enable_tone_judge: bool = True,
) -> dict[str, Any]:
    scenarios = json.loads(SCENARIOS_PATH.read_text(encoding="utf-8"))
    if scenario_filter:
        scenarios = [s for s in scenarios if s["scenario_id"] in scenario_filter]

    all_runs: list[dict[str, Any]] = []
    scenario_summaries: list[dict[str, Any]] = []

    for sc in scenarios:
        sc_runs: list[dict[str, Any]] = []
        for r in range(1, runs_per_scenario + 1):
            print(f"Running {sc['scenario_id']} (run {r}/{runs_per_scenario})...", flush=True)
            result = await run_single_call(sc, r, enable_tone_judge=enable_tone_judge)
            sc_runs.append(result)
            all_runs.append(result)
            status = "PASS" if result["passed"] else "FAIL"
            reasons = result["outcome_check"]["failure_reasons"] + result["guardrail_violations"]
            if not result["verification_before_disclosure"]:
                reasons.append(result["verification_note"])
            print(
                f"  -> {status} | turns={result['turns']} | actual={result['actual_outcome']['outcome'] if result['actual_outcome'] else None}"
                + (f" | reasons={reasons}" if reasons else ""),
                flush=True,
            )

        scenario_summaries.append(
            {
                "scenario_id": sc["scenario_id"],
                "expected_outcome": sc["expected"]["outcome"],
                "total_runs": len(sc_runs),
                "passed_runs": sum(1 for x in sc_runs if x["passed"]),
                "avg_turns": round(statistics.mean(x["turns"] for x in sc_runs), 2),
                "failures": [
                    {
                        "run_index": x["run_index"],
                        "reasons": x["outcome_check"]["failure_reasons"] + x["guardrail_violations"],
                        "actual_outcome": x["actual_outcome"],
                    }
                    for x in sc_runs
                    if not x["passed"]
                ],
            }
        )

    total = len(all_runs)
    all_latencies = [lat for r in all_runs for lat in r["turn_latencies_ms"]]
    ptp_runs = [r for r in all_runs if r["expected_outcome"].get("promise_to_pay_date") is not None]
    tone_scores = [r["tone"]["politeness_empathy"] for r in all_runs if r.get("tone")]
    nat_scores = [r["tone"]["naturalness"] for r in all_runs if r.get("tone")]

    summary = {
        "total_runs": total,
        "full_pass_rate": round(sum(1 for r in all_runs if r["passed"]) / total, 3) if total else 0.0,
        "outcome_accuracy": round(sum(1 for r in all_runs if r["outcome_check"]["outcome_match"]) / total, 3) if total else 0.0,
        "verification_gate_pass_rate": round(sum(1 for r in all_runs if r["verification_before_disclosure"]) / total, 3) if total else 0.0,
        "guardrail_violation_rate": round(sum(1 for r in all_runs if r["guardrail_violations"]) / total, 3) if total else 0.0,
        "ptp_date_accuracy": round(sum(1 for r in ptp_runs if r["outcome_check"]["ptp_date_match"]) / len(ptp_runs), 3) if ptp_runs else 1.0,
        "avg_turns": round(statistics.mean(r["turns"] for r in all_runs), 2) if total else 0.0,
        "latency_p50_ms": _percentile(all_latencies, 50),
        "latency_p90_ms": _percentile(all_latencies, 90),
        "avg_tone_score": round(statistics.mean(tone_scores), 2) if tone_scores else None,
        "avg_naturalness_score": round(statistics.mean(nat_scores), 2) if nat_scores else None,
    }

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "tag": tag,
        "runs_per_scenario": runs_per_scenario,
        "summary": summary,
        "scenarios": scenario_summaries,
        "runs": all_runs,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = RESULTS_DIR / f"{tag}_results.json"
    out_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Save compact summary for dashboard UI
    summary_only = {k: v for k, v in payload.items() if k != "runs"}
    (RESULTS_DIR / "latest_summary.json").write_text(
        json.dumps(summary_only, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n=== EVAL SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Lumen Finance multi-run eval suite")
    parser.add_argument("--runs", type=int, default=2, help="Number of runs per scenario (default: 2)")
    parser.add_argument("--tag", type=str, default="latest", help="Output file tag (e.g. baseline, post_fix)")
    parser.add_argument("--scenarios", nargs="*", default=None, help="Optional subset of scenario IDs")
    parser.add_argument("--no-tone-judge", action="store_true", help="Skip LLM tone rubric judge")
    args = parser.parse_args()

    asyncio.run(
        run_suite(
            runs_per_scenario=args.runs,
            scenario_filter=args.scenarios,
            tag=args.tag,
            enable_tone_judge=not args.no_tone_judge,
        )
    )


if __name__ == "__main__":
    main()
