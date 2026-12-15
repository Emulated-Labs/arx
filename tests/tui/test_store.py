"""The store: every good read is written through to the cache, a failed read returns the cached
value with the reason, and the health table says which part was out of reach until it answers
again."""

from arx import cache
from arx.tui.store import Store
from tests.tui.fakes import TRANSCRIPT, FakeSource

RUN = "fast-tokenizer-0926-0900-a1f3"


def test_a_listing_is_cached_and_served_when_aws_is_out_of_reach() -> None:
    source = FakeSource()
    store = Store(source)

    fresh = store.listing()
    source.aws_down = True
    offline = store.listing()
    aws = store.health.contact("cloud", "us-west-2")

    assert fresh.fresh and fresh.error == ""
    assert not offline.fresh
    assert [run.run for run in offline.value.runs] == [run.run for run in fresh.value.runs]
    assert offline.read_at == store.cached_listing().read_at
    assert "AWS us-west-2 unreachable" in offline.error
    assert aws is not None and aws.failing

    source.aws_down = False
    store.listing()
    assert not store.health.contact("cloud", "us-west-2").failing
    assert store.health.problems() == []


def test_an_unreachable_box_in_the_listing_is_marked() -> None:
    source = FakeSource(box_down=True)
    store = Store(source)

    store.listing()

    [(part, name, contact)] = store.health.problems()
    assert (part, name) == ("box", "box-c86e")
    assert "timed out" in contact.error


def test_a_status_falls_back_to_the_cache_and_names_the_part() -> None:
    source = FakeSource()
    store = Store(source)
    store.listing()
    fresh = store.status(RUN)

    source.box_down = True
    box_out = store.status(RUN)
    source.box_down = False
    source.judge_down = True
    judge_out = store.status(RUN)

    assert fresh.fresh and fresh.value.final_id == "s0004"
    assert not box_out.fresh and box_out.value.final_id == "s0004"
    assert box_out.read_at == fresh.read_at
    assert "box-c86e unreachable" in box_out.error
    assert "judge arx-judge-fast-tokenizer-3be0c1d2 unreachable" in judge_out.error
    parts = {(part, name) for part, name, _ in store.health.problems()}
    assert ("judge", "arx-judge-fast-tokenizer-3be0c1d2") in parts


def test_a_status_never_read_and_out_of_reach_is_empty_with_the_reason() -> None:
    store = Store(FakeSource(box_down=True))
    store.listing()

    snapshot = store.status(RUN)

    assert snapshot.value is None and snapshot.read_at is None
    assert "unreachable" in snapshot.error


def test_logs_are_cached_as_they_are_read_and_a_failed_read_says_why() -> None:
    source = FakeSource()
    store = Store(source)
    store.listing()

    first = store.read_log(RUN, "agent", 0)
    source.box_down = True
    try:
        store.read_log(RUN, "agent", len(first))
        raised = ""
    except RuntimeError as error:
        raised = str(error)

    assert first == TRANSCRIPT
    assert store.cached_log(RUN, "agent") == TRANSCRIPT
    assert cache.log_size(RUN, "agent") == len(TRANSCRIPT)
    assert "box-c86e unreachable" in raised
    assert store.health.contact("box", "box-c86e").failing


def test_the_background_score_sweep_raises_no_alarms() -> None:
    """Every run's best score is read in the background; a finished run whose judge app was
    stopped long ago must not put a warning in the header."""
    store = Store(FakeSource(judge_down=True))
    store.listing()

    statuses = store.statuses([RUN])

    assert statuses == {RUN: None}
    assert store.health.problems() == []
