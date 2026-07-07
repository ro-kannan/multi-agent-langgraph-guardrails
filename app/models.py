from typing import Optional

from pydantic import BaseModel


class TrialSignal(BaseModel):
    """One real clinical trial record pulled from ClinicalTrials.gov, normalized
    into the shape the rest of the agent pipeline reasons over."""

    nct_id: str
    brief_title: str
    sponsor: str
    phase: Optional[str] = None
    status: str
    start_date: Optional[str] = None
    completion_date: Optional[str] = None
    last_update_posted: Optional[str] = None
    change_status: str = "UNCHANGED"  # NEW | UPDATED | UNCHANGED - set deterministically, never by an LLM


class AnalystFinding(BaseModel):
    """One competitively-relevant observation the Analyst agent derived from a
    TrialSignal - e.g. a phase progression or a status change worth flagging
    to a commercial/market-access stakeholder."""

    nct_id: str
    sponsor: str
    signal_type: str  # e.g. "phase_progression", "recent_completion", "program_launch"
    observation: str
    change_status: str = "UNCHANGED"  # copied over deterministically from the source TrialSignal


class PipelineState(BaseModel):
    """Shared state passed between LangGraph nodes."""

    therapeutic_area: str
    sponsors: list[str]
    trial_signals: list[TrialSignal] = []
    analyst_findings: list[AnalystFinding] = []
    draft_brief: str = ""
    review_notes: str = ""
    grounding_ok: bool = False
    final_brief: str = ""
