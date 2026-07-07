import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv

load_dotenv()

from app.analyst import analyst_node
from app.config import SPONSORS, THERAPEUTIC_AREA
from app.models import PipelineState
from app.researcher import researcher_node
from app.reviewer import reviewer_node
from app.writer import writer_node

if __name__ == "__main__":
    state = PipelineState(therapeutic_area=THERAPEUTIC_AREA, sponsors=SPONSORS)
    state = state.model_copy(update=researcher_node(state))
    print(f"Researcher: {len(state.trial_signals)} signals")

    state = state.model_copy(update=analyst_node(state))
    print(f"Analyst: {len(state.analyst_findings)} findings")

    state = state.model_copy(update=writer_node(state))
    print("Writer: draft brief produced\n")

    result = reviewer_node(state)
    print(f"grounding_ok = {result['grounding_ok']}\n")
    print("--- REVIEW NOTES ---")
    print(result["review_notes"])
