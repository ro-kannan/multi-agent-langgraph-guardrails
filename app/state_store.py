"""Tracks what the pipeline has seen before, so each run can flag what's
actually NEW or UPDATED rather than re-surveying the same 40 trials from
scratch every time. A real competitive-intel tool's value is the delta,
not a fresh full report on every run - this is what makes that possible.

Deliberately deterministic (no LLM involved): change_status is computed
from raw dates before the Analyst/Writer ever see the data, so an LLM can
never mislabel or invent a NEW/UPDATED tag.

save_snapshot is deliberately NOT called from the Researcher - it's only
called once a brief actually publishes (reviewer_node on a passing
grounding check, or human_escalation_node on human approval). A run that
crashes mid-pipeline or gets rejected must not silently consume this data's
NEW/UPDATED status for the next run.
"""

import json
from pathlib import Path

from app.models import TrialSignal

SNAPSHOT_DIR = Path(__file__).resolve().parent.parent / "data" / "snapshots"


def _snapshot_path(therapeutic_area: str) -> Path:
    safe_name = therapeutic_area.replace(" ", "_").lower()
    return SNAPSHOT_DIR / f"{safe_name}.json"


def load_previous_snapshot(therapeutic_area: str) -> dict[str, str]:
    """Returns {nct_id: last_update_posted} as of the previous run, or {} if
    this is the first run for this therapeutic area."""
    path = _snapshot_path(therapeutic_area)
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def save_snapshot(therapeutic_area: str, signals: list[TrialSignal]) -> None:
    """Persists this run's {nct_id: last_update_posted} as the new baseline
    for the next run."""
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    snapshot = {s.nct_id: s.last_update_posted for s in signals}
    _snapshot_path(therapeutic_area).write_text(json.dumps(snapshot, indent=2))


def tag_change_status(signals: list[TrialSignal], previous: dict[str, str]) -> list[TrialSignal]:
    """NEW: nct_id wasn't in the previous snapshot at all.
    UPDATED: nct_id was seen before but last_update_posted has changed.
    UNCHANGED: nct_id was seen before with the same last_update_posted."""
    tagged = []
    for s in signals:
        if s.nct_id not in previous:
            status = "NEW"
        elif previous[s.nct_id] != s.last_update_posted:
            status = "UPDATED"
        else:
            status = "UNCHANGED"
        tagged.append(s.model_copy(update={"change_status": status}))
    return tagged
