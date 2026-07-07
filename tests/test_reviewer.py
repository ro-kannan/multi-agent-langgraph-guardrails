from app.models import AnalystFinding, PipelineState
from app.reviewer import _deterministic_checks

FINDINGS = [
    AnalystFinding(nct_id="NCT07567001", sponsor="Novo Nordisk A/S", signal_type="phase_progression", observation="a"),
    AnalystFinding(nct_id="NCT06075667", sponsor="Eli Lilly and Company", signal_type="phase_progression", observation="b"),
]


def test_clean_brief_passes_deterministic_checks():
    state = PipelineState(
        therapeutic_area="obesity",
        sponsors=["Novo Nordisk", "Eli Lilly"],
        analyst_findings=FINDINGS,
        draft_brief="## Novo Nordisk\n- Phase 3 (NCT07567001)\n## Eli Lilly\n- Phase 3 (NCT06075667)\n",
    )

    assert _deterministic_checks(state) == []


def test_fabricated_nct_id_is_caught():
    state = PipelineState(
        therapeutic_area="obesity",
        sponsors=["Novo Nordisk", "Eli Lilly"],
        analyst_findings=FINDINGS,
        draft_brief="## Novo Nordisk\n- Phase 3 (NCT07567001)\n## Eli Lilly\n- Phase 3 (NCT06075667)\n- Fabricated (NCT99999999)\n",
    )

    issues = _deterministic_checks(state)

    assert any("NCT99999999" in issue for issue in issues)


def test_dropped_sponsor_is_caught():
    state = PipelineState(
        therapeutic_area="obesity",
        sponsors=["Novo Nordisk", "Eli Lilly"],
        analyst_findings=FINDINGS,
        draft_brief="## Novo Nordisk\n- Phase 3 (NCT07567001)\n",  # Eli Lilly finding never cited
    )

    issues = _deterministic_checks(state)

    assert any("Eli Lilly" in issue for issue in issues)
