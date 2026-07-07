import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv

load_dotenv()

from app.analyst import analyst_node
from app.config import SPONSORS, THERAPEUTIC_AREA
from app.models import PipelineState
from app.researcher import researcher_node
from app.writer import _format_findings, writer_node

if __name__ == "__main__":
    state = PipelineState(therapeutic_area=THERAPEUTIC_AREA, sponsors=SPONSORS)
    state = state.model_copy(update=researcher_node(state))
    print(f"Researcher fetched {len(state.trial_signals)} signals")

    state = state.model_copy(update=analyst_node(state))
    print(f"Analyst surfaced {len(state.analyst_findings)} findings\n")
    print(_format_findings(state.analyst_findings))

    result = writer_node(state)
    print("\n--- DRAFT BRIEF ---\n")
    print(result["draft_brief"])
