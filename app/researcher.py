"""Researcher agent - first node in the LangGraph pipeline.

Gathers real, recent clinical trial signals for each tracked competitor in
the given therapeutic area. Deliberately does no LLM reasoning here: this
node is pure retrieval, so the Analyst agent downstream reasons over real
data rather than an LLM's summary-of-a-summary of it.
"""

from langfuse import observe

from app.clinicaltrials_client import fetch_trial_signals
from app.models import PipelineState
from app.state_store import load_previous_snapshot, tag_change_status


@observe(name="researcher")
def researcher_node(state: PipelineState) -> dict:
    all_signals = []
    for sponsor in state.sponsors:
        signals = fetch_trial_signals(state.therapeutic_area, sponsor)
        all_signals.extend(signals)

    # Tags NEW/UPDATED/UNCHANGED against the last successfully published
    # run - but does NOT save a new snapshot here. That happens only after
    # a successful publish (reviewer_node / human_escalation_node), so a
    # crashed or rejected run doesn't silently consume this data's
    # NEW/UPDATED status for the next run.
    previous = load_previous_snapshot(state.therapeutic_area)
    tagged_signals = tag_change_status(all_signals, previous)

    return {"trial_signals": tagged_signals}
