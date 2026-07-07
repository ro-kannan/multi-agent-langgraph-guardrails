import app.state_store as state_store
from app.models import TrialSignal


def _signal(nct_id, last_update_posted):
    return TrialSignal(
        nct_id=nct_id,
        brief_title="test",
        sponsor="Novo Nordisk A/S",
        status="RECRUITING",
        last_update_posted=last_update_posted,
    )


def test_first_run_tags_everything_new():
    signals = [_signal("NCT001", "2026-06-01")]

    tagged = state_store.tag_change_status(signals, previous={})

    assert tagged[0].change_status == "NEW"


def test_unchanged_last_update_posted_tags_unchanged():
    signals = [_signal("NCT001", "2026-06-01")]

    tagged = state_store.tag_change_status(signals, previous={"NCT001": "2026-06-01"})

    assert tagged[0].change_status == "UNCHANGED"


def test_changed_last_update_posted_tags_updated():
    signals = [_signal("NCT001", "2026-07-01")]

    tagged = state_store.tag_change_status(signals, previous={"NCT001": "2026-06-01"})

    assert tagged[0].change_status == "UPDATED"


def test_save_and_load_snapshot_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(state_store, "SNAPSHOT_DIR", tmp_path)
    signals = [_signal("NCT001", "2026-06-01")]

    state_store.save_snapshot("obesity", signals)
    loaded = state_store.load_previous_snapshot("obesity")

    assert loaded == {"NCT001": "2026-06-01"}


def test_load_previous_snapshot_returns_empty_when_no_file(tmp_path, monkeypatch):
    monkeypatch.setattr(state_store, "SNAPSHOT_DIR", tmp_path)

    assert state_store.load_previous_snapshot("never_seen_area") == {}
