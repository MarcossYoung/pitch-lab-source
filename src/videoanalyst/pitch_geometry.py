"""Canonical rugby pitch reference lines and derived intersections."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

from . import calibration as _calibration


Axis = Literal["x", "y"]


@dataclass(frozen=True)
class PitchLine:
    """A standard pitch marking represented as a constant-coordinate line."""

    name: str
    axis: Axis
    coordinate: float
    label: str

    def segment(self) -> tuple[tuple[float, float], tuple[float, float]]:
        if self.axis == "x":
            return (self.coordinate, 0.0), (self.coordinate, _calibration.PITCH_WIDTH_M)
        return (0.0, self.coordinate), (_calibration.PITCH_LENGTH_M, self.coordinate)


@dataclass(frozen=True)
class PitchIntersection:
    """An intersection between one length-wise and one width-wise pitch line."""

    name: str
    pitch_x: float
    pitch_y: float
    x_line: str
    y_line: str


@dataclass(frozen=True)
class PitchPoint:
    """A named calibration landmark that is not a pitch-line intersection."""

    name: str
    pitch_x: float
    pitch_y: float
    label: str


X_LINES: dict[str, PitchLine] = {
    "goal_line_a": PitchLine("goal_line_a", "x", 0.0, "Goal line A"),
    "five_m_a": PitchLine("five_m_a", "x", 5.0, "5m line A"),
    "twenty_two_a": PitchLine("twenty_two_a", "x", 22.0, "22m line A"),
    "ten_m_a": PitchLine("ten_m_a", "x", 40.0, "10m line A"),
    "halfway": PitchLine("halfway", "x", 50.0, "Halfway line"),
    "ten_m_b": PitchLine("ten_m_b", "x", 60.0, "10m line B"),
    "twenty_two_b": PitchLine("twenty_two_b", "x", 78.0, "22m line B"),
    "five_m_b": PitchLine("five_m_b", "x", 95.0, "5m line B"),
    "goal_line_b": PitchLine("goal_line_b", "x", 100.0, "Goal line B"),
}

Y_LINES: dict[str, PitchLine] = {
    "touchline_a": PitchLine("touchline_a", "y", 0.0, "Touchline A"),
    "five_m_touch_a": PitchLine("five_m_touch_a", "y", 5.0, "5m from touch A"),
    "fifteen_m_touch_a": PitchLine("fifteen_m_touch_a", "y", 15.0, "15m from touch A"),
    "fifteen_m_touch_b": PitchLine("fifteen_m_touch_b", "y", 55.0, "15m from touch B"),
    "five_m_touch_b": PitchLine("five_m_touch_b", "y", 65.0, "5m from touch B"),
    "touchline_b": PitchLine("touchline_b", "y", 70.0, "Touchline B"),
}

LINE_CATALOG: dict[str, PitchLine] = {**X_LINES, **Y_LINES}
INTERSECTION_SEPARATOR = "_x_"
DEAD_BALL_LINE_A = "dead_ball_line_a"
DEAD_BALL_LINE_B = "dead_ball_line_b"
DEAD_BALL_X_LINE_NAMES = (DEAD_BALL_LINE_A, DEAD_BALL_LINE_B)
GOAL_POST_SEPARATION_M = 5.6
PITCH_CENTRE_Y_M = _calibration.PITCH_WIDTH_M / 2.0
GOAL_POST_TOUCHLINE_A_Y_M = PITCH_CENTRE_Y_M - GOAL_POST_SEPARATION_M / 2.0
GOAL_POST_TOUCHLINE_B_Y_M = PITCH_CENTRE_Y_M + GOAL_POST_SEPARATION_M / 2.0

POINT_LANDMARKS: dict[str, PitchPoint] = {
    "goal_post_a": PitchPoint(
        "goal_post_a",
        0.0,
        GOAL_POST_TOUCHLINE_A_Y_M,
        "Goal post A base",
    ),
    "goal_post_b": PitchPoint(
        "goal_post_b",
        0.0,
        GOAL_POST_TOUCHLINE_B_Y_M,
        "Goal post B base",
    ),
    "goal_post_c": PitchPoint(
        "goal_post_c",
        _calibration.PITCH_LENGTH_M,
        GOAL_POST_TOUCHLINE_A_Y_M,
        "Goal post C base",
    ),
    "goal_post_d": PitchPoint(
        "goal_post_d",
        _calibration.PITCH_LENGTH_M,
        GOAL_POST_TOUCHLINE_B_Y_M,
        "Goal post D base",
    ),
}


def available_line_names(axis: Axis | None = None) -> tuple[str, ...]:
    if axis == "x":
        return (DEAD_BALL_LINE_A, *X_LINES, DEAD_BALL_LINE_B)
    if axis == "y":
        return tuple(Y_LINES)
    return (*available_line_names("x"), *Y_LINES)


def available_point_landmark_names() -> tuple[str, ...]:
    return tuple(POINT_LANDMARKS)


def intersection_points(
    x_line_names: list[str] | tuple[str, ...],
    y_line_names: list[str] | tuple[str, ...],
    *,
    in_goal_depth_a_m: float | None = None,
    in_goal_depth_b_m: float | None = None,
) -> tuple[PitchIntersection, ...]:
    """Return all pairwise intersections for the selected visible pitch lines."""

    known_x_names = {*X_LINES, *DEAD_BALL_X_LINE_NAMES}
    unknown_x = [name for name in x_line_names if name not in known_x_names]
    unknown_y = [name for name in y_line_names if name not in Y_LINES]
    if unknown_x or unknown_y:
        parts = []
        if unknown_x:
            parts.append(f"unknown x-line(s): {', '.join(unknown_x)}")
        if unknown_y:
            parts.append(f"unknown y-line(s): {', '.join(unknown_y)}")
        raise ValueError("; ".join(parts))

    points: list[PitchIntersection] = []
    for x_name in x_line_names:
        x_line = _resolve_x_line(
            x_name,
            in_goal_depth_a_m=in_goal_depth_a_m,
            in_goal_depth_b_m=in_goal_depth_b_m,
        )
        for y_name in y_line_names:
            y_line = Y_LINES[y_name]
            points.append(
                PitchIntersection(
                    name=f"{x_name}_x_{y_name}",
                    pitch_x=x_line.coordinate,
                    pitch_y=y_line.coordinate,
                    x_line=x_name,
                    y_line=y_name,
                )
            )
    return tuple(points)


def explicit_intersection_points(
    names: Sequence[str],
    *,
    in_goal_depth_a_m: float | None = None,
    in_goal_depth_b_m: float | None = None,
) -> tuple[PitchIntersection, ...]:
    """Return named pitch intersections in ``<x_line>_x_<y_line>`` format."""

    parsed = parse_explicit_intersection_names(names)

    points: list[PitchIntersection] = []
    for name, x_name, y_name in parsed:
        x_line = _resolve_x_line(
            x_name,
            in_goal_depth_a_m=in_goal_depth_a_m,
            in_goal_depth_b_m=in_goal_depth_b_m,
        )
        y_line = Y_LINES[y_name]
        points.append(
            PitchIntersection(
                name=name,
                pitch_x=x_line.coordinate,
                pitch_y=y_line.coordinate,
                x_line=x_name,
                y_line=y_name,
            )
        )
    return tuple(points)


def parse_explicit_intersection_names(names: Sequence[str]) -> list[tuple[str, str, str]]:
    _ensure_unambiguous_intersection_names()
    invalid_format: list[str] = []
    unknown_x: list[str] = []
    unknown_y: list[str] = []
    parsed: list[tuple[str, str, str]] = []
    known_x_names = {*X_LINES, *DEAD_BALL_X_LINE_NAMES}

    for name in names:
        if INTERSECTION_SEPARATOR not in name:
            invalid_format.append(name)
            continue
        x_name, y_name = name.split(INTERSECTION_SEPARATOR, maxsplit=1)
        if not x_name or not y_name:
            invalid_format.append(name)
            continue
        parsed.append((name, x_name, y_name))
        if x_name not in known_x_names:
            unknown_x.append(name)
        if y_name not in Y_LINES:
            unknown_y.append(name)

    if invalid_format or unknown_x or unknown_y:
        parts = []
        if invalid_format:
            parts.append(
                "malformed intersection name(s), expected <x_line>_x_<y_line>: "
                + ", ".join(invalid_format)
            )
        if unknown_x:
            parts.append("unknown x-line in intersection name(s): " + ", ".join(unknown_x))
        if unknown_y:
            parts.append("unknown y-line in intersection name(s): " + ", ".join(unknown_y))
        raise ValueError("; ".join(parts))

    return parsed


def explicit_landmark_points(
    names: Sequence[str],
    *,
    in_goal_depth_a_m: float | None = None,
    in_goal_depth_b_m: float | None = None,
) -> tuple[PitchIntersection | PitchPoint, ...]:
    """Resolve explicit intersection names and standalone point landmarks in order."""

    points: list[PitchIntersection | PitchPoint] = []
    for name in names:
        point = POINT_LANDMARKS.get(name)
        if point is not None:
            points.append(point)
            continue
        points.extend(
            explicit_intersection_points(
                (name,),
                in_goal_depth_a_m=in_goal_depth_a_m,
                in_goal_depth_b_m=in_goal_depth_b_m,
            )
        )
    return tuple(points)


def validate_explicit_landmark_names(names: Sequence[str]) -> None:
    intersection_names = [name for name in names if name not in POINT_LANDMARKS]
    parse_explicit_intersection_names(intersection_names)


def _resolve_x_line(
    name: str,
    *,
    in_goal_depth_a_m: float | None,
    in_goal_depth_b_m: float | None,
) -> PitchLine:
    line = X_LINES.get(name)
    if line is not None:
        return line

    if name == DEAD_BALL_LINE_A:
        depth = _validated_in_goal_depth(in_goal_depth_a_m, "A")
        return PitchLine(name, "x", -depth, "Dead-ball line A")
    if name == DEAD_BALL_LINE_B:
        depth = _validated_in_goal_depth(in_goal_depth_b_m, "B")
        return PitchLine(
            name,
            "x",
            _calibration.PITCH_LENGTH_M + depth,
            "Dead-ball line B",
        )
    raise ValueError(f"unknown x-line: {name}")


def _validated_in_goal_depth(value: float | None, side: str) -> float:
    if value is None:
        raise ValueError(
            f"dead_ball_line_{side.lower()} requires in_goal_depth_{side.lower()}_m"
        )
    depth = float(value)
    if depth <= 0:
        raise ValueError(f"in_goal_depth_{side.lower()}_m must be positive")
    return depth


def _ensure_unambiguous_intersection_names() -> None:
    ambiguous_names = [name for name in LINE_CATALOG if INTERSECTION_SEPARATOR in name]
    if ambiguous_names:
        raise RuntimeError(
            "Pitch line names cannot contain "
            f"{INTERSECTION_SEPARATOR!r}: {', '.join(ambiguous_names)}"
        )
