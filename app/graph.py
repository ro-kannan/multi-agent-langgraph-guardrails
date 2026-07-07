"""Wires the four agents into a LangGraph state machine:

    researcher -> analyst -> writer -> reviewer -> [publish | escalate]

When the Reviewer's deterministic grounding checks fail, the graph doesn't
just log a warning and move on - it genuinely pauses via LangGraph's
interrupt(), persists state via a checkpointer, and waits for a human
decision before either publishing or discarding the brief. This is a real
pause-and-resume checkpoint, not a placeholder for where HITL "would" go.
"""

from langfuse import observe
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from app.analyst import analyst_node
from app.models import PipelineState
from app.researcher import researcher_node
from app.reviewer import reviewer_node
from app.state_store import save_snapshot
from app.writer import writer_node


@observe(name="human_escalation")
def human_escalation_node(state: PipelineState) -> dict:
    decision = interrupt(
        {
            "reason": "Grounding check failed - human review required before publishing.",
            "draft_brief": state.draft_brief,
            "review_notes": state.review_notes,
        }
    )
    action = decision.get("action") if isinstance(decision, dict) else None

    if action == "approve":
        # Only now does this run's data become the new baseline - same rule
        # as the reviewer's own publish path: no snapshot commit without an
        # actual publish.
        save_snapshot(state.therapeutic_area, state.trial_signals)
        return {
            "final_brief": state.draft_brief,
            "review_notes": state.review_notes + "\n\n[Human reviewer approved despite failed grounding check]",
        }
    return {
        "final_brief": "",
        "review_notes": state.review_notes + "\n\n[Human reviewer rejected - brief not published]",
    }


def route_after_review(state: PipelineState) -> str:
    return "publish" if state.grounding_ok else "escalate"


def build_graph():
    graph = StateGraph(PipelineState)
    graph.add_node("researcher", researcher_node)
    graph.add_node("analyst", analyst_node)
    graph.add_node("writer", writer_node)
    graph.add_node("reviewer", reviewer_node)
    graph.add_node("human_escalation", human_escalation_node)

    graph.add_edge(START, "researcher")
    graph.add_edge("researcher", "analyst")
    graph.add_edge("analyst", "writer")
    graph.add_edge("writer", "reviewer")
    graph.add_conditional_edges(
        "reviewer", route_after_review, {"publish": END, "escalate": "human_escalation"}
    )
    graph.add_edge("human_escalation", END)

    # Explicitly allowlists our own Pydantic models for msgpack checkpoint
    # serialization - LangGraph warns on unregistered custom types and says
    # this will be a hard error in a future version, so this is registered
    # up front rather than shipping a POC with a deprecation warning baked in.
    serde = JsonPlusSerializer(
        allowed_msgpack_modules=[("app.models", "TrialSignal"), ("app.models", "AnalystFinding")]
    )

    # InMemorySaver is a demo-scale checkpointer - a scheduled production run
    # would need a persistent one (e.g. Postgres) so a pause survives a
    # process restart, not just a pause within one run.
    return graph.compile(checkpointer=InMemorySaver(serde=serde))
