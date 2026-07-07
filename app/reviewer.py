"""Reviewer agent - fourth node in the pipeline.

Checks the Writer's draft brief for grounding before it can be published.
Two layers, deliberately not just one:

1. Deterministic checks (regex + set membership) - every NCT ID cited in the
   brief must be one the Analyst actually surfaced, and every sponsor that
   had findings must actually appear in the brief. These are reliable and
   don't depend on an LLM judge's own accuracy.
2. An LLM fact-check pass (soft signal) - flags invented specifics (dates,
   numbers) that aren't present in the finding being cited. Reported
   honestly as a secondary signal, not the gate itself: this project has
   repeatedly found LLM-as-judge scoring unreliable at this precision -
   first an 8B local Ollama judge (the sibling policy-Q&A and
   contract-search projects), and here even a 120B model on Groq's cloud
   still occasionally conflates near-miss distinctions (see
   the signal_type vs change_status note below). The unreliability isn't
   just a small-model problem, so the deterministic checks are the real
   gate and the LLM pass stays informational only.
"""

import re

from langfuse import observe
from pydantic import BaseModel

from app.llm_client import REVIEWER_MODEL, call_structured
from app.models import PipelineState
from app.state_store import save_snapshot

NCT_PATTERN = re.compile(r"NCT\d+")

FACT_CHECK_SYSTEM_PROMPT = """You are fact-checking a competitive-intelligence brief \
against the analyst findings it was supposed to be based on. For each bullet point in \
the brief, check whether it states any specific fact (a date, a number, a phase, an \
outcome) that is NOT present in the corresponding finding. Ignore stylistic rewording \
of facts that ARE present.

Note: findings have two unrelated fields that both involve the word "new" - signal_type \
(e.g. "program_launch", meaning the trial itself is newly started, an absolute fact about \
the trial) and change_status (NEW/UPDATED/UNCHANGED, meaning whether this trial is new to \
THIS RUN of the pipeline compared to the last run). A brief correctly reporting "0 NEW \
findings since last review" (referring to change_status) is NOT contradicted by a finding \
with signal_type="program_launch" - these are different concepts. Only flag a real \
contradiction, not this naming similarity.

Respond with JSON:
{"issues": ["<bullet text> appears to state <fact> which isn't in the source finding", ...], \
"verdict": "PASS" or "FAIL"}
If there are no invented facts, return {"issues": [], "verdict": "PASS"}.
"""


class FactCheckResult(BaseModel):
    issues: list[str]
    verdict: str


def _deterministic_checks(state: PipelineState) -> list[str]:
    problems = []
    valid_ids = {f.nct_id for f in state.analyst_findings}
    cited_ids = set(NCT_PATTERN.findall(state.draft_brief))

    invalid_citations = cited_ids - valid_ids
    if invalid_citations:
        problems.append(f"Brief cites NCT IDs not present in analyst findings: {sorted(invalid_citations)}")

    sponsors_with_findings = {f.sponsor for f in state.analyst_findings}
    for sponsor in sponsors_with_findings:
        sponsor_finding_ids = {f.nct_id for f in state.analyst_findings if f.sponsor == sponsor}
        if not (sponsor_finding_ids & cited_ids):
            problems.append(f"Sponsor '{sponsor}' had findings but none are cited in the brief")

    return problems


@observe(name="reviewer")
def reviewer_node(state: PipelineState) -> dict:
    deterministic_issues = _deterministic_checks(state)

    fact_check_prompt = (
        f"Analyst findings:\n"
        + "\n".join(f"- nct_id={f.nct_id} observation={f.observation!r}" for f in state.analyst_findings)
        + f"\n\nDraft brief:\n{state.draft_brief}"
    )
    fact_check: FactCheckResult = call_structured(
        model=REVIEWER_MODEL,
        system_prompt=FACT_CHECK_SYSTEM_PROMPT,
        user_prompt=fact_check_prompt,
        schema=FactCheckResult,
    )

    grounding_ok = len(deterministic_issues) == 0

    notes_parts = []
    if deterministic_issues:
        notes_parts.append("DETERMINISTIC CHECK FAILURES (hard gate):")
        notes_parts.extend(f"  - {p}" for p in deterministic_issues)
    else:
        notes_parts.append("Deterministic checks passed (all cited NCT IDs valid, all sponsors represented).")

    notes_parts.append(f"\nLLM fact-check pass (informational, not gating - {fact_check.verdict}):")
    if fact_check.issues:
        notes_parts.extend(f"  - {issue}" for issue in fact_check.issues)
    else:
        notes_parts.append("  - No issues flagged.")

    if grounding_ok:
        # Only commit this run's trial data as the new baseline once it's
        # actually being published - a crash or rejection earlier in the
        # pipeline must not silently consume next run's NEW/UPDATED status.
        save_snapshot(state.therapeutic_area, state.trial_signals)

    return {
        "grounding_ok": grounding_ok,
        "review_notes": "\n".join(notes_parts),
        "final_brief": state.draft_brief if grounding_ok else "",
    }
