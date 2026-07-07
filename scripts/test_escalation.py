"""Forces a grounding failure to prove the human-in-the-loop interrupt
actually pauses and resumes, rather than just existing in code unexercised.
Monkeypatches writer_node to return a brief with a fabricated NCT ID.
"""

import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv

load_dotenv()

from langgraph.types import Command

import app.graph as graph_module
from app.models import PipelineState


def broken_writer_node(state):
    return {"draft_brief": "## Fabricated\n- Made up finding (NCT00000000)\n"}


graph_module.writer_node = broken_writer_node

if __name__ == "__main__":
    graph = graph_module.build_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    state = PipelineState(therapeutic_area="obesity", sponsors=["Novo Nordisk", "Eli Lilly"])
    result = graph.invoke(state, config=config)

    assert "__interrupt__" in result, "Expected the graph to pause for human review, but it didn't"
    payload = result["__interrupt__"][0].value
    print("Graph paused as expected. Interrupt payload:")
    print(f"  reason: {payload['reason']}")
    print(f"  review_notes: {payload['review_notes'][:200]}...")

    print("\nResuming with a REJECT decision...")
    final = graph.invoke(Command(resume={"action": "reject"}), config=config)
    print(f"final_brief after reject: {final['final_brief']!r}")
    assert final["final_brief"] == ""
    print("PASSED: rejected brief was not published")
