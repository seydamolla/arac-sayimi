"""Count tracked objects crossing a finite line in either direction."""

from collections import Counter
from dataclasses import dataclass, field
from math import hypot

Point = tuple[float, float]


@dataclass(frozen=True)
class Crossing:
    """A counted crossing of one tracked vehicle."""

    track_id: int
    category: str
    direction: str


@dataclass
class Track:
    """The last stable side and observed classes for a track."""

    stable_side: int = 0
    last_seen: int = 0
    point: Point | None = None
    votes: Counter[str] = field(default_factory=Counter)


@dataclass
class LineCounter:
    """Count each track once when it crosses between the line endpoints."""

    start: Point
    end: Point
    margin: float
    max_gap: int
    tracks: dict[int, Track] = field(default_factory=dict, init=False)
    counted: set[int] = field(default_factory=set, init=False)

    def __post_init__(self) -> None:
        if self.start == self.end or self.margin < 0 or self.max_gap < 1:
            raise ValueError(
                "Çizgi uçları farklı, tolerans >= 0 ve boşluk >= 1 olmalı."
            )

    def signed_distance(self, point: Point) -> float:
        """Return signed perpendicular distance from the infinite line."""
        dx = self.end[0] - self.start[0]
        dy = self.end[1] - self.start[1]
        return (
            dx * (point[1] - self.start[1]) - dy * (point[0] - self.start[0])
        ) / hypot(dx, dy)

    def intersects(self, before: Point, after: Point) -> bool:
        """Check whether a side change occurred inside the finite line."""
        a = self.signed_distance(before)
        b = self.signed_distance(after)
        fraction = a / (a - b)
        x = before[0] + fraction * (after[0] - before[0])
        y = before[1] + fraction * (after[1] - before[1])
        dx = self.end[0] - self.start[0]
        dy = self.end[1] - self.start[1]
        projection = ((x - self.start[0]) * dx + (y - self.start[1]) * dy) / (
            dx * dx + dy * dy
        )
        return 0 <= projection <= 1

    def observe(
        self, track_id: int, category: str, point: Point, frame: int
    ) -> Crossing | None:
        """Update a track and return a crossing event when it qualifies."""
        if track_id in self.counted:
            return None
        track = self.tracks.setdefault(track_id, Track(last_seen=frame))
        if frame - track.last_seen > self.max_gap:
            track = self.tracks[track_id] = Track(last_seen=frame)
        track.last_seen = frame
        track.votes[category] += 1
        distance = self.signed_distance(point)
        if abs(distance) <= self.margin:
            return None
        side = 1 if distance > 0 else -1
        before = track.point
        previous_side = track.stable_side
        track.point = point
        track.stable_side = side
        if (
            before is None
            or previous_side == side
            or not self.intersects(before, point)
        ):
            return None
        self.counted.add(track_id)
        del self.tracks[track_id]
        direction = "eksi_artı" if side > 0 else "artı_eksi"
        return Crossing(track_id, track.votes.most_common(1)[0][0], direction)

    def prune(self, frame: int) -> None:
        """Drop old tracks which can no longer contribute a crossing."""
        for track_id, track in list(self.tracks.items()):
            if frame - track.last_seen > self.max_gap:
                del self.tracks[track_id]
