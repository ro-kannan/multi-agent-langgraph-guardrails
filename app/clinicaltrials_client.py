"""Thin client for the free, public ClinicalTrials.gov v2 API.

No API key required. Used as the Researcher agent's real-world data source -
deliberately real trial data rather than synthetic/fabricated competitor news,
since a pharma competitive-intelligence story only holds up on real signals.
"""

import requests
from tenacity import retry, stop_after_attempt, wait_exponential

from app.models import TrialSignal

BASE_URL = "https://clinicaltrials.gov/api/v2/studies"
FIELDS = "NCTId,BriefTitle,OverallStatus,Phase,LeadSponsorName,StartDate,CompletionDate,LastUpdatePostDate"


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
def _fetch_page(condition: str, sponsor: str, page_size: int) -> dict:
    params = {
        "query.cond": condition,
        "query.spons": sponsor,
        "fields": FIELDS,
        "sort": "LastUpdatePostDate:desc",
        "pageSize": page_size,
    }
    resp = requests.get(BASE_URL, params=params, timeout=15)
    resp.raise_for_status()
    return resp.json()


def _parse_study(study: dict) -> TrialSignal | None:
    protocol = study.get("protocolSection", {})
    ident = protocol.get("identificationModule", {})
    status = protocol.get("statusModule", {})
    design = protocol.get("designModule", {})
    sponsor_mod = protocol.get("sponsorCollaboratorsModule", {})

    lead_sponsor = sponsor_mod.get("leadSponsor", {}).get("name")
    if not lead_sponsor:
        return None

    return TrialSignal(
        nct_id=ident.get("nctId", ""),
        brief_title=ident.get("briefTitle", ""),
        sponsor=lead_sponsor,
        phase=",".join(design.get("phases", [])) or None,
        status=status.get("overallStatus", "UNKNOWN"),
        start_date=status.get("startDateStruct", {}).get("date"),
        completion_date=status.get("completionDateStruct", {}).get("date"),
        last_update_posted=status.get("lastUpdatePostDateStruct", {}).get("date"),
    )


def fetch_trial_signals(
    condition: str, sponsor: str, page_size: int = 10
) -> list[TrialSignal]:
    """Real, recent trials for one sponsor in one therapeutic area, most
    recently updated first. Defensively drops any record whose lead sponsor
    doesn't actually contain the target sponsor name - ClinicalTrials.gov's
    query.spons match is fuzzy and can surface collaborator-only matches
    (e.g. a hospital that just collaborated on a sponsor's trial)."""
    data = _fetch_page(condition, sponsor, page_size)
    signals = []
    for study in data.get("studies", []):
        parsed = _parse_study(study)
        if parsed and sponsor.lower() in parsed.sponsor.lower():
            signals.append(parsed)
    return signals
