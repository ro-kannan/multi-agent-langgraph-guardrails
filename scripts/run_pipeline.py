"""Entrypoint for a full pipeline run: Researcher -> Analyst -> Writer -> Reviewer,
with a real terminal-based human-in-the-loop checkpoint if grounding fails.

Usage: python3 scripts/run_pipeline.py
"""

import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv

load_dotenv()

from langfuse import get_client, observe
from langgraph.types import Command

from app.config import SPONSORS, THERAPEUTIC_AREA
from app.graph import build_graph
from app.models import PipelineState

_langfuse = get_client()

BRIEFS_DIR = Path(__file__).resolve().parent.parent / "briefs"


def prompt_human_decision(interrupt_payload: dict) -> dict:
    print("\n" + "=" * 70)
    print("HUMAN REVIEW REQUIRED - grounding check failed")
    print("=" * 70)
    print(interrupt_payload["review_notes"])
    print("\n--- DRAFT BRIEF (unpublished) ---\n")
    print(interrupt_payload["draft_brief"])
    print("=" * 70)

    while True:
        choice = input("Approve this brief for publishing anyway? [y/n]: ").strip().lower()
        if choice in ("y", "yes"):
            return {"action": "approve"}
        if choice in ("n", "no"):
            return {"action": "reject"}
        print("Please answer y or n.")


@observe(name="pharma-intel-pipeline")
def run(thread_id: str) -> dict:
    graph = build_graph()
    config = {"configurable": {"thread_id": thread_id}}

    initial_state = PipelineState(therapeutic_area=THERAPEUTIC_AREA, sponsors=SPONSORS)
    result = graph.invoke(initial_state, config=config)

    if "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        decision = prompt_human_decision(payload)
        result = graph.invoke(Command(resume=decision), config=config)

    # Must read the trace URL while still inside this @observe-wrapped call -
    # the current-trace context is gone once this function returns.
    result["_trace_url"] = _langfuse.get_trace_url()
    return result


def main():
    thread_id = str(uuid.uuid4())
    result = run(thread_id)

    print("\n" + "=" * 70)
    print("REVIEW NOTES")
    print("=" * 70)
    print(result["review_notes"])

    if result["final_brief"]:
        BRIEFS_DIR.mkdir(exist_ok=True)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        out_path = BRIEFS_DIR / f"{THERAPEUTIC_AREA}_{timestamp}.md"
        out_path.write_text(result["final_brief"])
        print(f"\nBrief published: {out_path}")
    else:
        print("\nBrief NOT published.")

    print(f"\nLangfuse trace: {result.get('_trace_url')}")
    _langfuse.flush()  # short-lived script - must flush before exit or the trace may not send


if __name__ == "__main__":
    main()
