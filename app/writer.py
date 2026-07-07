"""Writer agent - third node in the pipeline.

Synthesizes the Analyst's grounded findings into a commercial-brief-style
narrative for a market-access/commercial stakeholder. Uses the stronger
Groq model - synthesis into a coherent, readable brief is the harder task
in this pipeline, which is why it gets the better model while filtering
(Analyst) used the cheap one.
"""

from langfuse import observe

from app.llm_client import WRITER_MODEL, call_text
from app.models import PipelineState

SYSTEM_PROMPT = """You are writing a competitive-intelligence brief for a pharma \
commercial/market-access team. You are given a list of analyst findings about \
competitor clinical trials - each finding already cites a real NCT ID and is grounded \
in real ClinicalTrials.gov data. Each finding also has a change_status: NEW (not seen \
in a previous run), UPDATED (seen before, something changed), or UNCHANGED.

Write a concise markdown brief with:
1. A 2-3 sentence executive summary of the overall competitive picture, calling out how \
many findings are NEW or UPDATED since the last run
2. A "What's New Since Last Review" section listing only NEW and UPDATED findings first, \
if there are any
3. A section per sponsor, each with bullet points summarizing that sponsor's findings

Hard rules:
- Every bullet point MUST cite its NCT ID in parentheses, e.g. "(NCT07220642)"
- Every bullet point for a NEW or UPDATED finding MUST start with a "**[NEW]**" or \
"**[UPDATED]**" tag - UNCHANGED findings get no tag
- Do NOT state any fact, date, phase, or detail that is not present in the findings given \
to you - do not infer timelines, outcomes, or FDA submission dates that weren't stated
- Do NOT invent findings for a sponsor that has none in the input
"""


def _format_findings(findings) -> str:
    lines = []
    for f in findings:
        lines.append(
            f"- nct_id={f.nct_id} sponsor={f.sponsor!r} signal_type={f.signal_type} "
            f"change_status={f.change_status} observation={f.observation!r}"
        )
    return "\n".join(lines)


@observe(name="writer")
def writer_node(state: PipelineState) -> dict:
    if not state.analyst_findings:
        # Deterministic short-circuit rather than relying on the LLM to
        # behave safely with nothing to write about. Tested this case with
        # the current model and it did write an honest "no data" brief
        # unprompted - but that's model behavior, not a guarantee, and the
        # Reviewer's grounding checks pass vacuously with zero findings to
        # check against, so this path shouldn't depend on an LLM call at all.
        draft = (
            f"## Executive Summary\n\nNo competitively significant findings for "
            f"{state.therapeutic_area} in this cycle "
            f"({len(state.trial_signals)} trial(s) reviewed, none surfaced by the Analyst)."
        )
        return {"draft_brief": draft}

    user_prompt = (
        f"Therapeutic area: {state.therapeutic_area}\n"
        f"Findings:\n{_format_findings(state.analyst_findings)}"
    )
    draft = call_text(model=WRITER_MODEL, system_prompt=SYSTEM_PROMPT, user_prompt=user_prompt)
    return {"draft_brief": draft}
