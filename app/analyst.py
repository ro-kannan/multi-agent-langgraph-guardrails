"""Analyst agent - second node in the pipeline.

Reasons over the Researcher's real trial signals to surface what's actually
competitively relevant to a commercial/market-access stakeholder (phase
progression, recent completions that suggest an imminent readout, newly
launched trials). Uses the cheap/fast Groq model - this is the "route by
task complexity" decision: filtering signal from noise doesn't need the
stronger model that the Writer stage uses for synthesis.
"""

from langfuse import observe
from pydantic import BaseModel

from app.llm_client import ANALYST_MODEL, call_structured
from app.models import AnalystFinding, PipelineState, TrialSignal

SYSTEM_PROMPT = """You are a pharma competitive-intelligence analyst. You are given a list \
of real clinical trial records (from ClinicalTrials.gov) for competitor drugs in one \
therapeutic area. Identify the trials that are most competitively relevant to a \
commercial/market-access team tracking these competitors, and classify each into one \
signal_type:
- "phase_progression": a trial in PHASE3 or later that is RECRUITING or ACTIVE_NOT_RECRUITING \
(suggests a readout is approaching)
- "recent_completion": a trial with status COMPLETED and a recent last_update_posted date \
(suggests the sponsor may soon report results or move to the next phase)
- "program_launch": a trial with status NOT_YET_RECRUITING or a very recent start_date \
(suggests a new competitive program just started)

Each trial ALSO has a separate change_status field: NEW (not seen in a previous run), \
UPDATED (seen before but something changed), or UNCHANGED (identical to the previous \
run). This is unrelated to signal_type - a trial can be a "program_launch" that is also \
UNCHANGED (we already reported this launch last run), or a "phase_progression" trial that \
is NEW (we're seeing it for the first time this run). Do not conflate the two. Prefer \
surfacing NEW and UPDATED trials over UNCHANGED ones when choosing which are most \
competitively significant - a trial nothing has changed about since last time is lower \
priority for a stakeholder who already saw last run's brief.

Only use facts present in the given data. Every finding's nct_id MUST be one of the \
nct_id values given to you - never invent an NCT ID. Return the 2-4 most competitively \
significant findings for this sponsor, not all of them. Respond with JSON matching this \
schema exactly:
{"findings": [{"nct_id": "...", "sponsor": "...", "signal_type": "...", "observation": "..."}]}
"""


class AnalystFindingsBatch(BaseModel):
    findings: list[AnalystFinding]


def _format_signals(signals) -> str:
    lines = []
    for s in signals:
        lines.append(
            f"- nct_id={s.nct_id} sponsor={s.sponsor!r} phase={s.phase} "
            f"status={s.status} start_date={s.start_date} "
            f"completion_date={s.completion_date} last_update_posted={s.last_update_posted} "
            f"change_status={s.change_status} title={s.brief_title!r}"
        )
    return "\n".join(lines)


def filter_grounded(findings: list[AnalystFinding], valid_nct_ids: set[str]) -> list[AnalystFinding]:
    """Drops any finding whose nct_id wasn't actually in the source data -
    a hallucinated NCT ID never reaches the rest of the pipeline. Pulled out
    as its own function so this guardrail is unit-testable without an LLM call."""
    return [f for f in findings if f.nct_id in valid_nct_ids]


def reconcile_with_source(findings: list[AnalystFinding], signals_by_id: dict[str, TrialSignal]) -> list[AnalystFinding]:
    """Overwrites sponsor and change_status on each finding from the source
    TrialSignal rather than trusting whatever the LLM echoed back for either
    field. Both are deterministically knowable from nct_id alone, so neither
    is left to the model - sponsor in particular matters because a garbled
    sponsor name for a valid nct_id would otherwise silently misfile that
    finding under the wrong section of the brief, undetected by the
    Reviewer's checks (which only verify nct_id membership, not sponsor
    correctness)."""
    updated = []
    for f in findings:
        source = signals_by_id.get(f.nct_id)
        if source is None:
            continue
        updated.append(f.model_copy(update={"sponsor": source.sponsor, "change_status": source.change_status}))
    return updated


@observe(name="analyst")
def analyst_node(state: PipelineState) -> dict:
    """Calls the Analyst LLM once per sponsor rather than once over the pooled
    dataset. Found during testing that pooling all sponsors' signals into one
    call to the cheap/fast model caused it to silently drop entire sponsors
    (Pfizer and Amgen got zero findings despite clear Phase 3 signals) -
    per-sponsor batching guarantees every tracked competitor gets analyzed."""
    valid_nct_ids = {s.nct_id for s in state.trial_signals}
    signals_by_id = {s.nct_id: s for s in state.trial_signals}
    all_findings: list[AnalystFinding] = []

    for sponsor in state.sponsors:
        sponsor_signals = [s for s in state.trial_signals if s.sponsor.lower().startswith(sponsor.lower())]
        if not sponsor_signals:
            continue

        user_prompt = (
            f"Therapeutic area: {state.therapeutic_area}\n"
            f"Sponsor: {sponsor}\n"
            f"Trials:\n{_format_signals(sponsor_signals)}"
        )
        result: AnalystFindingsBatch = call_structured(
            model=ANALYST_MODEL,
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            schema=AnalystFindingsBatch,
        )
        grounded = filter_grounded(result.findings, valid_nct_ids)
        all_findings.extend(reconcile_with_source(grounded, signals_by_id))

    return {"analyst_findings": all_findings}
