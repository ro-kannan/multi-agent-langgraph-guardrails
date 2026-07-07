from unittest.mock import patch

from app.clinicaltrials_client import _parse_study, fetch_trial_signals

SAMPLE_STUDY = {
    "protocolSection": {
        "identificationModule": {"nctId": "NCT07220642", "briefTitle": "Test Trial"},
        "statusModule": {
            "overallStatus": "RECRUITING",
            "startDateStruct": {"date": "2025-01-01"},
            "completionDateStruct": {"date": "2026-01-01"},
            "lastUpdatePostDateStruct": {"date": "2026-06-30"},
        },
        "designModule": {"phases": ["PHASE3"]},
        "sponsorCollaboratorsModule": {"leadSponsor": {"name": "Novo Nordisk A/S"}},
    }
}

STUDY_MISSING_SPONSOR = {
    "protocolSection": {
        "identificationModule": {"nctId": "NCT00000000", "briefTitle": "No Sponsor Trial"},
        "statusModule": {"overallStatus": "COMPLETED"},
        "designModule": {},
        "sponsorCollaboratorsModule": {},
    }
}


def test_parse_study_extracts_expected_fields():
    signal = _parse_study(SAMPLE_STUDY)
    assert signal.nct_id == "NCT07220642"
    assert signal.sponsor == "Novo Nordisk A/S"
    assert signal.phase == "PHASE3"
    assert signal.status == "RECRUITING"
    assert signal.last_update_posted == "2026-06-30"


def test_parse_study_returns_none_when_no_lead_sponsor():
    assert _parse_study(STUDY_MISSING_SPONSOR) is None


def test_fetch_trial_signals_drops_mismatched_sponsor_matches():
    """ClinicalTrials.gov's query.spons match is fuzzy and can return a study
    whose actual lead sponsor is unrelated (e.g. a hospital collaborator) -
    fetch_trial_signals must defensively filter these out."""
    noise_study = {
        "protocolSection": {
            "identificationModule": {"nctId": "NCT01111111", "briefTitle": "Unrelated Trial"},
            "statusModule": {"overallStatus": "TERMINATED"},
            "designModule": {"phases": ["PHASE4"]},
            "sponsorCollaboratorsModule": {"leadSponsor": {"name": "Vancouver General Hospital"}},
        }
    }
    with patch("app.clinicaltrials_client._fetch_page") as mock_fetch:
        mock_fetch.return_value = {"studies": [SAMPLE_STUDY, noise_study]}
        signals = fetch_trial_signals("obesity", "Novo Nordisk")

    assert len(signals) == 1
    assert signals[0].nct_id == "NCT07220642"
