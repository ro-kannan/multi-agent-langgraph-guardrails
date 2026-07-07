"""Manual smoke test for the Researcher agent against the real ClinicalTrials.gov API."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import SPONSORS, THERAPEUTIC_AREA
from app.models import PipelineState
from app.researcher import researcher_node

if __name__ == "__main__":
    state = PipelineState(therapeutic_area=THERAPEUTIC_AREA, sponsors=SPONSORS)
    result = researcher_node(state)
    signals = result["trial_signals"]
    print(f"Fetched {len(signals)} trial signals\n")
    for s in signals:
        print(f"[{s.sponsor:20s}] {s.nct_id}  {s.status:22s}  phase={s.phase}  updated={s.last_update_posted}")
        print(f"    {s.brief_title}")
