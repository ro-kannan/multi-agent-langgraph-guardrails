from app.analyst import filter_grounded, reconcile_with_source
from app.models import AnalystFinding, TrialSignal


def _finding(nct_id, sponsor="Novo Nordisk A/S", change_status="UNCHANGED"):
    return AnalystFinding(
        nct_id=nct_id,
        sponsor=sponsor,
        signal_type="phase_progression",
        observation="test",
        change_status=change_status,
    )


def _signal(nct_id, sponsor="Novo Nordisk A/S", change_status="UNCHANGED"):
    return TrialSignal(
        nct_id=nct_id,
        brief_title="test",
        sponsor=sponsor,
        status="RECRUITING",
        change_status=change_status,
    )


def test_filter_grounded_drops_hallucinated_nct_id():
    findings = [_finding("NCT001"), _finding("NCT999")]  # NCT999 doesn't exist in source data
    valid_ids = {"NCT001"}

    result = filter_grounded(findings, valid_ids)

    assert len(result) == 1
    assert result[0].nct_id == "NCT001"


def test_filter_grounded_keeps_all_when_all_valid():
    findings = [_finding("NCT001"), _finding("NCT002")]
    valid_ids = {"NCT001", "NCT002"}

    result = filter_grounded(findings, valid_ids)

    assert len(result) == 2


def test_reconcile_overrides_change_status_from_source():
    findings = [_finding("NCT001", change_status="UNCHANGED")]
    signals_by_id = {"NCT001": _signal("NCT001", change_status="NEW")}

    result = reconcile_with_source(findings, signals_by_id)

    assert result[0].change_status == "NEW"


def test_reconcile_overrides_hallucinated_sponsor_from_source():
    """The LLM echoed the wrong sponsor for a real nct_id - reconciliation
    must correct it from the source TrialSignal, not trust the model's echo,
    otherwise this finding would silently misfile under the wrong sponsor
    section in the brief."""
    findings = [_finding("NCT001", sponsor="Wrong Sponsor Inc.")]
    signals_by_id = {"NCT001": _signal("NCT001", sponsor="Novo Nordisk A/S")}

    result = reconcile_with_source(findings, signals_by_id)

    assert result[0].sponsor == "Novo Nordisk A/S"


def test_reconcile_drops_findings_not_in_source():
    findings = [_finding("NCT999")]  # not in signals_by_id at all
    signals_by_id = {"NCT001": _signal("NCT001")}

    result = reconcile_with_source(findings, signals_by_id)

    assert result == []
