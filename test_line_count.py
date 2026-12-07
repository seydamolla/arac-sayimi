"""Regression tests for counting repeated, close and ambiguous observations."""

import pytest

from line_count import Crossing, LineCounter


@pytest.fixture
def counter() -> LineCounter:
    """Build a horizontal line with a two-pixel tolerance."""
    return LineCounter((10, 50), (100, 50), margin=2, max_gap=5)


def test_two_identical_cars_and_reverse(counter: LineCounter) -> None:
    for track_id in (7, 8):
        assert counter.observe(track_id, "otomobil", (35, 43), 1) is None
        assert counter.observe(track_id, "otomobil", (35, 57), 3) == Crossing(
            track_id, "otomobil", "eksi_artı"
        )
        assert counter.observe(track_id, "otomobil", (35, 43), 4) is None
    assert counter.observe(9, "bisiklet", (18, 60), 4) is None
    assert counter.observe(9, "bisiklet", (18, 40), 5) == Crossing(
        9, "bisiklet", "artı_eksi"
    )


def test_endpoint_and_tolerance(counter: LineCounter) -> None:
    assert counter.observe(2, "otomobil", (101, 44), 1) is None
    assert counter.observe(2, "otomobil", (101, 56), 2) is None
    assert counter.observe(3, "e-scooter", (20, 48), 1) is None
    assert counter.observe(3, "e-scooter", (20, 51), 2) is None
    assert counter.observe(3, "e-scooter", (20, 54), 3) is None


def test_expired_track_and_majority_class(counter: LineCounter) -> None:
    assert counter.observe(1, "bisiklet", (35, 42), 1) is None
    assert counter.observe(1, "bisiklet", (35, 59), 10) is None
    assert counter.observe(1, "bisiklet", (35, 55), 11) is None
    assert counter.observe(1, "e-scooter", (35, 40), 12) == Crossing(
        1, "bisiklet", "artı_eksi"
    )
    assert counter.observe(4, "otobüs", (40, 57), 13) is None
    counter.prune(20)
    assert counter.tracks == {}


def test_degenerate_line() -> None:
    with pytest.raises(ValueError):
        LineCounter((0, 0), (0, 0), margin=0, max_gap=1)
