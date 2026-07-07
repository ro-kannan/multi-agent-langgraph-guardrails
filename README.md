# Pharma Competitive Intelligence: Multi-Agent Trial Monitoring

**Stack:** Python - LangGraph - Groq (cloud LLM, free tier) - ClinicalTrials.gov API - Langfuse - pytest

A four-agent LangGraph pipeline that monitors real competitor clinical trials for a pharma commercial/market-access team and turns them into a trustworthy, cited intelligence brief - built to test whether a multi-agent architecture can reliably filter, synthesize, and self-check real-world data without a human re-verifying every claim by hand.

**The business problem:** Pharma commercial and market-access teams track competitor drug pipelines to anticipate launch timing, price positioning, and where their own program stands relative to rivals. Today that tracking is largely manual - someone periodically checks trial registries and industry news, and stitches together what changed since the last check. It doesn't scale across a therapeutic area with several active competitors, each running multiple overlapping trials, and it's easy to miss a quiet but meaningful signal (a trial quietly moving to Phase 3, a program that just stopped recruiting) buried in routine noise.

**The technical solution:** Four agents, each with a distinct job - Researcher pulls real, current trial data for a set of tracked competitors from ClinicalTrials.gov's public API; Analyst filters that data down to what's actually competitively significant; Writer synthesizes the significant findings into a stakeholder-readable brief; Reviewer checks the brief against the source data before it can publish, and pauses for a real human decision if it can't verify a claim. Every run also tracks what changed since the last one, so the output is a delta ("what's new"), not a fresh full survey every time.

---

## Architecture

```mermaid
flowchart TD
    API["ClinicalTrials.gov API\n(free, public, real trial data)"]
    SNAP["Snapshot store\n(NEW / UPDATED / UNCHANGED\nvs. last published run)"]

    subgraph pipeline["LangGraph Pipeline"]
        RESEARCHER["Researcher\nfetches + tags delta"]
        ANALYST["Analyst\n(cheap/fast model, per-sponsor)\nfilters to significant signals"]
        WRITER["Writer\n(stronger model)\ndrafts cited brief"]
        REVIEWER["Reviewer\ndeterministic grounding check\n+ informational LLM fact-check"]
    end

    ESCALATE["Human escalation\n(real LangGraph interrupt/resume)"]
    PUBLISH["Brief published (.md)\n+ snapshot committed"]
    REJECT["Brief withheld\nno snapshot commit"]

    API --> RESEARCHER
    SNAP -.tag delta.-> RESEARCHER
    RESEARCHER --> ANALYST --> WRITER --> REVIEWER
    REVIEWER -- "grounding passed" --> PUBLISH
    REVIEWER -- "grounding failed" --> ESCALATE
    ESCALATE -- "human approves" --> PUBLISH
    ESCALATE -- "human rejects" --> REJECT
    PUBLISH -.commit new baseline.-> SNAP

    TRACE["Langfuse traces\n(every LLM call: model + tokens)"]
    ANALYST -.-> TRACE
    WRITER -.-> TRACE
    REVIEWER -.-> TRACE
```

**Sample output** (real run, GLP-1/obesity therapeutic area, 4 tracked sponsors):

```
## Executive Summary
The obesity pipeline remains active across the major sponsors, with multiple Phase 3
programs recruiting and several readouts expected in the coming years. Since the prior
review, no findings are NEW or UPDATED (0 NEW, 0 UPDATED), indicating a stable
competitive picture.

### Novo Nordisk A/S
- Phase 3 trial of Cagrilintide for weight loss, currently ACTIVE_NOT_RECRUITING, with
  completion date 2027-06-29, indicating readout approaching. (NCT07220642)
- Phase 3 program launch of Zenagamtide vs Semaglutide, status NOT_YET_RECRUITING,
  start date 2026-09-22, indicating a new competitive program. (NCT07668414)
```

Full examples: [`briefs/`](briefs/).

---

## Design Decisions

**1. Real public trial data, not a synthetic corpus**

Other projects in this portfolio use synthetic documents deliberately, since real bank or fintech records don't exist to pull from. A competitive-intelligence story is different: ClinicalTrials.gov publishes real, current trial data for real companies with no API key required, so this project tracks four real GLP-1/obesity sponsors (Novo Nordisk, Eli Lilly, Pfizer, Amgen) against genuinely live data rather than fabricated news. The trade-off: real data means the pipeline has to handle real messiness (a sponsor-name search that returns unrelated collaborator matches, missing fields), rather than data shaped to be convenient.

**2. Per-sponsor Analyst calls, not one pooled call**

The first version called the Analyst once with all four sponsors' trial data pooled together. Testing surfaced a real problem: the cheap/fast model silently dropped two of four sponsors (Pfizer and Amgen got zero findings despite clear Phase 3 signals) when given everything at once. Batching per sponsor - four smaller, focused calls instead of one large one - fixed it completely and guarantees every tracked competitor gets analyzed, not just whichever ones the model attended to first. This is also the "route by task complexity" decision point: the Analyst uses a smaller/cheaper model for filtering, the Writer a stronger one for synthesis - and per-sponsor batching is what makes the cheaper model reliable enough to use at all.

**3. Two-layer guardrail: a deterministic gate, plus an informational LLM pass - not either alone**

Every NCT ID the Writer cites is checked against a hard set membership rule (was it actually surfaced by the Analyst?), and every sponsor with findings is checked for actual representation in the brief - reliable, deterministic, no model involved. On top of that, an LLM fact-check pass flags invented specifics (a date, a number) that aren't in the source finding. This project's sibling RAG projects both found local/small LLM judges unreliable for precise scoring; this project re-tested that with a much larger cloud-hosted model as the judge, and found the same class of unreliability recurs - it isn't just a small-model problem. The deterministic checks are treated as the real gate; the LLM pass is reported honestly as a secondary signal, not hidden when it's wrong.

**4. A real human-in-the-loop checkpoint, not a placeholder for where one "would" go**

When the deterministic gate fails, the pipeline doesn't log a warning and continue - it genuinely pauses via LangGraph's `interrupt()`, persists state through a checkpointer, and waits for an actual human decision (approve or reject) before resuming. Verified with a forced failure case: the graph paused, a reject decision correctly withheld the brief, and an approve decision correctly published it with the override recorded in the review notes.

**5. Delta tracking: NEW/UPDATED/UNCHANGED, not a fresh survey every run**

A real competitive-intel tool's value is in what changed, not a repeated full report. Every trial is tagged against a snapshot of what was last successfully published, computed deterministically before any LLM sees the data (never left to a model to judge what's "new"). The snapshot is only committed once a brief actually publishes - not the moment data is fetched - so a run that crashes partway through, or gets rejected by a human reviewer, doesn't silently consume that data's NEW/UPDATED status for the next run.

**6. Sponsor and delta-status are reconciled from source, never trusted from the model's echo**

Both fields are deterministically knowable from the trial's ID alone, so neither is left to the LLM to relay correctly - after every Analyst call, both are overwritten from the original trial record. Caught a real case in testing where this mattered: a naming collision between two similarly-named-but-unrelated concepts (a trial being a "new" program launch vs. a trial being "new" to this pipeline run) confused even the reviewer's cloud-hosted judge model into flagging a false contradiction - fixed with clearer prompt language, though the informational judge still occasionally conflates the two even after the fix, consistent with finding #3 above.

**7. Groq free tier with model-name verification at build time, not from memory**

Generation runs entirely on Groq's free tier: a smaller model for the Analyst, a larger one for the Writer and Reviewer. A model this project planned to use (`llama-3.1-8b-instant`) turned out to be recently deprecated with a firm shutdown date - caught by checking Groq's current documentation rather than assuming a model name would still be valid, and switched to Groq's own recommended replacement before shipping. This is the second time in this portfolio a Groq model deprecation was caught this way; verifying current model availability at build time, not planning time, is now a standing habit.

---

## Who Else Has This Problem

| Industry | Same Pattern |
|----------|---------------|
| **Equity research / finance** | Monitoring competitor earnings releases and SEC filings for a sector coverage team |
| **Legal** | Tracking opposing counsel's docket activity or case-law developments for litigation strategy |
| **Retail / CPG** | Monitoring competitor pricing and catalog changes across a tracked SKU set |
| **Technology** | Tracking competitor product releases and patent filings for a competitive-intelligence function |

---

## Production Gaps

| Gap | This project | Production alternative |
|-----|---------------|-------------------------|
| Checkpointer | In-memory (a pause doesn't survive a process restart) | Persistent checkpointer (e.g. Postgres-backed) so a paused escalation survives a restart |
| Scheduling | Manually triggered script run | Cron or Airflow-triggered scheduled run |
| Cost visibility | Token counts captured per call; dollar cost not computed (Langfuse's built-in pricing table doesn't know Groq's models) | Custom per-model cost calculation wired into the same tracing call, or a provider Langfuse prices natively |
| LLM-judge reliability | Documented as unreliable at this precision, not solved (see Design Decisions #3) | A stronger/larger judge model, or a human-reviewed sample-based audit instead of per-run automated scoring |
| Data source breadth | ClinicalTrials.gov only | Add press releases, conference abstracts (ASCO/ADA), and SEC filings as additional Researcher tools |
| Delivery channel | Writes a local markdown file | Post to Slack or email, matching the delivery pattern already used elsewhere in this portfolio |

---

## How to Run

### 1. Prerequisites

Requires Python 3.13, a free [Groq](https://console.groq.com) API key, and a free [Langfuse Cloud](https://cloud.langfuse.com) account.

### 2. Set up the project

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Create `.env` with:
```
GROQ_API_KEY=...
LANGFUSE_PUBLIC_KEY=...
LANGFUSE_SECRET_KEY=...
LANGFUSE_BASE_URL=https://cloud.langfuse.com
```

### 3. Run the test suite

```bash
pytest tests/ -v
```

17 tests, all pure/mocked - no live API or LLM calls, so this runs in well under a second.

### 4. Run the full pipeline

```bash
python3 scripts/run_pipeline.py
```

Fetches real, current trial data; runs all four agents; writes a published brief to `briefs/` if the grounding check passes, or prompts for a human approve/reject decision in the terminal if it doesn't. Prints a Langfuse trace URL at the end - open it to see the full agent-by-agent breakdown of model calls, tokens, and latency.

### 5. See the human-in-the-loop checkpoint fire for real

```bash
python3 scripts/test_escalation.py
```

Forces a grounding failure and proves the graph genuinely pauses and resumes, rather than just existing in code unexercised.

---

## Stats

- 4 real competitor sponsors tracked (Novo Nordisk, Eli Lilly, Pfizer, Amgen) against live ClinicalTrials.gov data
- 4-agent LangGraph pipeline + 1 human-escalation node, with a genuine pause/resume checkpoint
- 2-layer guardrail: deterministic grounding gate + informational LLM fact-check
- 17 pytest tests, 0 requiring a live API or LLM call
- Delta tracking across runs (NEW/UPDATED/UNCHANGED), committed only on a successful publish
- $0 cost: Groq free tier for generation, Langfuse free tier for tracing
