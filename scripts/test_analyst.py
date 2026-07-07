import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv

load_dotenv()

from app.analyst import analyst_node
from app.config import SPONSORS, THERAPEUTIC_AREA
from app.models import PipelineState
from app.researcher import researcher_node

if __name__ == "__main__":
    state = PipelineState(therapeutic_area=THERAPEUTIC_AREA, sponsors=SPONSORS)
    state = state.model_copy(update=researcher_node(state))
    print(f"Researcher fetched {len(state.trial_signals)} signals\n")

    result = analyst_node(state)
    findings = result["analyst_findings"]
    print(f"Analyst surfaced {len(findings)} findings\n")
    for f in findings:
        print(f"[{f.signal_type:18s}] {f.sponsor:20s} {f.nct_id}")
        print(f"    {f.observation}")
