from app.models import PipelineState
from app.writer import writer_node


def test_zero_findings_short_circuits_without_llm_call():
    """No analyst findings (API outage, or a therapeutic area/sponsor combo
    with no real trials) must not depend on the LLM behaving safely with
    nothing to write about - this path returns deterministically."""
    state = PipelineState(
        therapeutic_area="obesity",
        sponsors=["Novo Nordisk"],
        analyst_findings=[],
        trial_signals=[],
    )

    result = writer_node(state)

    assert "No competitively significant findings" in result["draft_brief"]
    assert "obesity" in result["draft_brief"]
