"""Jersey-color clustering for tracked players."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable


TEAM_A = "team_a"
TEAM_B = "team_b"
REFEREE = "referee_or_outlier"
UNKNOWN = "unknown"


@dataclass(frozen=True)
class TeamAssignment:
    track_id: int
    team: str
    color_bgr: tuple[float, float, float]
    cluster_id: int | None
    distance: float | None
    observation_count: int
    motion_pixels: float | None = None
    clustering_candidate: bool = False


def _np():
    try:
        import numpy as np  # type: ignore
    except ImportError as exc:
        raise RuntimeError("numpy is required for team color clustering.") from exc
    return np


def _require_cv2():
    try:
        import cv2  # type: ignore
    except ImportError as exc:
        raise RuntimeError("OpenCV is required for jersey crop extraction.") from exc
    return cv2


def jersey_color_bgr(frame, bbox_xyxy: Iterable[float]) -> tuple[float, float, float] | None:
    """Estimate the dominant saturated jersey color from a player box."""

    np = _np()
    cv2 = _require_cv2()
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = (float(value) for value in bbox_xyxy)
    box_width = max(1.0, x2 - x1)
    box_height = max(1.0, y2 - y1)

    crop_x1 = int(round(max(0.0, x1 + 0.12 * box_width)))
    crop_x2 = int(round(min(float(width), x2 - 0.12 * box_width)))
    crop_y1 = int(round(max(0.0, y1 + 0.10 * box_height)))
    crop_y2 = int(round(min(float(height), y1 + 0.68 * box_height)))
    if crop_x2 <= crop_x1 or crop_y2 <= crop_y1:
        return None

    crop = frame[crop_y1:crop_y2, crop_x1:crop_x2]
    if crop.size == 0:
        return None

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    green_pitch = (hue >= 35) & (hue <= 90) & (saturation >= 45) & (value >= 35)
    # Bare skin (arms/legs/face inside the torso-biased crop) falls in this hue band at
    # moderate saturation. Left in, it out-competes low-saturation kits (white, pale
    # blue) for the "most saturated cluster" pick below, since skin doesn't vary by
    # team, that merges players from different teams into one cluster. Range is tuned
    # to this clip's lighting, not a universal skin-tone constant.
    skin_tone = (hue <= 25) & (saturation >= 15) & (saturation <= 170) & (value >= 50)
    useful = (~green_pitch) & (~skin_tone) & (value >= 25)
    saturated = useful & (saturation >= 35)
    if int(saturated.sum()) >= 8:
        useful = saturated
    pixels = crop[useful]
    if len(pixels) < 8:
        pixels = crop.reshape(-1, 3)
    color = _dominant_crop_color_bgr(pixels)
    return (float(color[0]), float(color[1]), float(color[2]))


def _dominant_crop_color_bgr(pixels) -> tuple[float, float, float]:
    """Return a representative color without averaging hooped kits into grey."""

    np = _np()
    cv2 = _require_cv2()
    pixel_array = pixels.reshape(-1, 3).astype(float)
    if len(pixel_array) <= 16:
        color = np.median(pixel_array, axis=0)
        return (float(color[0]), float(color[1]), float(color[2]))

    if len(pixel_array) > 1200:
        indices = np.linspace(0, len(pixel_array) - 1, 1200, dtype=int)
        pixel_array = pixel_array[indices]

    cluster_count = min(3, len(pixel_array))
    labels, _centroids = _kmeans(pixel_array / 255.0, cluster_count)
    best_cluster = 0
    best_score = -1.0
    for cluster_id in range(cluster_count):
        members = pixel_array[labels == cluster_id]
        if len(members) == 0:
            continue
        median_bgr = np.median(members, axis=0).astype("uint8").reshape(1, 1, 3)
        hsv = cv2.cvtColor(median_bgr, cv2.COLOR_BGR2HSV)[0, 0]
        saturation = float(hsv[1]) / 255.0
        value = float(hsv[2]) / 255.0
        size_ratio = float(len(members)) / float(len(pixel_array))
        # HSV saturation is numerically unstable at low value (a dark shadow fold can
        # read as "highly saturated" from a tiny channel spread relative to a small max),
        # so a large dark-shadow cluster can out-score a smaller, genuinely-colored one
        # under a merely additive value term. Raising value to a power makes near-black
        # clusters contribute almost nothing regardless of size or apparent saturation.
        score = size_ratio * (0.35 + saturation) * (value ** 1.5)
        if score > best_score:
            best_score = score
            best_cluster = cluster_id

    color = np.median(pixel_array[labels == best_cluster], axis=0)
    return (float(color[0]), float(color[1]), float(color[2]))


def track_color_features(
    frames_by_index: dict[int, Any],
    tracks: Iterable[dict[str, Any]],
    max_observations_per_track: int = 20,
) -> dict[int, tuple[tuple[float, float, float], int, float]]:
    np = _np()
    samples: dict[int, list[tuple[float, float, float]]] = {}
    centers: dict[int, list[tuple[int, float, float]]] = {}
    for track in tracks:
        track_id = int(track["track_id"])
        if track_id < 0:
            continue
        x1, y1, x2, y2 = (float(value) for value in track["bbox_xyxy"])
        centers.setdefault(track_id, []).append((int(track["frame_index"]), (x1 + x2) / 2.0, (y1 + y2) / 2.0))
        bucket = samples.setdefault(track_id, [])
        if len(bucket) >= max_observations_per_track:
            continue
        frame = frames_by_index.get(int(track["frame_index"]))
        if frame is None:
            continue
        color = jersey_color_bgr(frame, track["bbox_xyxy"])
        if color is not None:
            bucket.append(color)

    features: dict[int, tuple[tuple[float, float, float], int, float]] = {}
    for track_id, colors in samples.items():
        if not colors:
            continue
        median = np.median(np.array(colors, dtype=float), axis=0)
        motion = track_motion_pixels(centers.get(track_id, []))
        features[track_id] = (
            (float(median[0]), float(median[1]), float(median[2])),
            len(colors),
            motion,
        )
    return features


def _value_channel(colors_bgr) -> Any:
    """Return the HSV Value (0-255) for each BGR color, vectorized."""

    np = _np()
    cv2 = _require_cv2()
    colors = np.asarray(colors_bgr, dtype=float)
    hsv = cv2.cvtColor(np.clip(colors, 0, 255).astype("uint8").reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    return hsv[:, 2].astype(float)


def cluster_team_colors(
    track_features: dict[int, Any],
    outlier_distance_factor: float = 1.85,
    min_candidate_observations: int = 4,
    min_candidate_motion_pixels: float = 20.0,
    achromatic_value_threshold: float = 60.0,
) -> dict[int, TeamAssignment]:
    """Split track-level color features into two teams plus likely outliers.

    ``achromatic_value_threshold`` routes very dark tracks (HSV Value below
    this) straight to ``referee_or_outlier`` instead of through the jersey
    k-means: near-black clothing (referees, staff) carries no reliable hue,
    so letting it into the 2-cluster fit just makes the two team clusters
    split by incidental brightness noise instead of real jersey color. 60
    is a starting point tuned to this clip (real jersey samples here never
    dropped below ~75), not a universal constant.
    """

    np = _np()
    if not track_features:
        return {}

    track_ids = sorted(track_features)
    colors_bgr = np.array([_feature_parts(track_features[track_id])[0] for track_id in track_ids], dtype=float)
    embeddings = color_embeddings(colors_bgr)
    if len(track_ids) == 1:
        color, observation_count, motion = _feature_parts(track_features[track_ids[0]])
        return {
            track_ids[0]: TeamAssignment(
                track_id=track_ids[0],
                team=UNKNOWN,
                color_bgr=color,
                cluster_id=None,
                distance=None,
                observation_count=observation_count,
                motion_pixels=motion,
                clustering_candidate=False,
            )
        }

    achromatic_mask = _value_channel(colors_bgr) < achromatic_value_threshold

    candidate_mask = np.array(
        [
            _is_cluster_candidate(
                track_features[track_id],
                min_candidate_observations=min_candidate_observations,
                min_candidate_motion_pixels=min_candidate_motion_pixels,
            )
            for track_id in track_ids
        ],
        dtype=bool,
    )
    candidate_mask = candidate_mask & ~achromatic_mask
    if int(candidate_mask.sum()) < 4:
        non_achromatic_mask = ~achromatic_mask
        candidate_mask = non_achromatic_mask if int(non_achromatic_mask.sum()) >= 4 else np.ones(len(track_ids), dtype=bool)

    cluster_count = 2
    candidate_embeddings = embeddings[candidate_mask]
    candidate_labels, centroids = _kmeans(candidate_embeddings, cluster_count)
    labels = np.argmin(np.linalg.norm(embeddings[:, None, :] - centroids[None, :, :], axis=2), axis=1)
    labels[candidate_mask] = candidate_labels

    counts = np.bincount(labels, minlength=cluster_count)
    largest = sorted(range(cluster_count), key=lambda idx: (-counts[idx], idx))
    team_clusters = largest[:2]

    team_names = {team_clusters[0]: TEAM_A, team_clusters[1]: TEAM_B}
    team_distances = [
        float(np.linalg.norm(embeddings[index] - centroids[labels[index]]))
        for index in range(len(track_ids))
        if labels[index] in team_names and candidate_mask[index]
    ]
    distance_threshold = None
    if team_distances:
        distance_threshold = float(np.median(team_distances) * outlier_distance_factor + 0.08)

    assignments: dict[int, TeamAssignment] = {}
    for index, track_id in enumerate(track_ids):
        cluster_id = int(labels[index])
        color, observation_count, motion = _feature_parts(track_features[track_id])
        distance = float(np.linalg.norm(embeddings[index] - centroids[cluster_id]))
        team = team_names.get(cluster_id, UNKNOWN)
        if team in (TEAM_A, TEAM_B) and distance_threshold is not None and distance > distance_threshold:
            team = REFEREE
        if (
            team in (TEAM_A, TEAM_B)
            and distance_threshold is not None
            and not bool(candidate_mask[index])
            and distance > distance_threshold * 0.85
        ):
            team = REFEREE
        if achromatic_mask[index]:
            team = REFEREE
        assignments[track_id] = TeamAssignment(
            track_id=track_id,
            team=team,
            color_bgr=color,
            cluster_id=cluster_id,
            distance=distance,
            observation_count=observation_count,
            motion_pixels=motion,
            clustering_candidate=bool(candidate_mask[index]),
        )
    return assignments


def _feature_parts(feature: Any) -> tuple[tuple[float, float, float], int, float | None]:
    color = tuple(float(value) for value in feature[0])
    observation_count = int(feature[1])
    motion = float(feature[2]) if len(feature) >= 3 and feature[2] is not None else None
    return color, observation_count, motion


def _is_cluster_candidate(
    feature: Any,
    min_candidate_observations: int,
    min_candidate_motion_pixels: float,
) -> bool:
    _color, observation_count, motion = _feature_parts(feature)
    if observation_count < min_candidate_observations:
        return False
    return motion is None or motion >= min_candidate_motion_pixels


def track_motion_pixels(centers: Iterable[tuple[int, float, float]]) -> float:
    np = _np()
    ordered = sorted(centers)
    if len(ordered) < 2:
        return 0.0
    points = np.array([(x, y) for _frame_index, x, y in ordered], dtype=float)
    deltas = points[1:] - points[:-1]
    return float(np.linalg.norm(deltas, axis=1).sum())


def color_embeddings(colors_bgr):
    np = _np()
    cv2 = _require_cv2()
    colors = np.asarray(colors_bgr, dtype=float)
    hsv = cv2.cvtColor(np.clip(colors, 0, 255).astype("uint8").reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    hue = hsv[:, 0].astype(float) / 180.0 * 2.0 * np.pi
    saturation = hsv[:, 1].astype(float) / 255.0
    value = hsv[:, 2].astype(float) / 255.0
    bgr = colors / 255.0
    return np.column_stack(
        [
            np.cos(hue) * saturation,
            np.sin(hue) * saturation,
            saturation * 0.6,
            value * 0.35,
            bgr * 0.25,
        ]
    )


def _kmeans(points, cluster_count: int, max_iterations: int = 50):
    np = _np()
    if len(points) < cluster_count:
        cluster_count = len(points)
    first = int(np.argmax(np.linalg.norm(points - points.mean(axis=0), axis=1)))
    centroid_indices = [first]
    while len(centroid_indices) < cluster_count:
        distances = np.min(
            np.stack([np.linalg.norm(points - points[index], axis=1) for index in centroid_indices]),
            axis=0,
        )
        next_index = int(np.argmax(distances))
        if next_index in centroid_indices:
            next_index = next(index for index in range(len(points)) if index not in centroid_indices)
        centroid_indices.append(next_index)

    centroids = points[centroid_indices].copy()
    labels = np.zeros(len(points), dtype=int)
    for _ in range(max_iterations):
        distances = np.linalg.norm(points[:, None, :] - centroids[None, :, :], axis=2)
        new_labels = np.argmin(distances, axis=1)
        if np.array_equal(labels, new_labels):
            break
        labels = new_labels
        for cluster_id in range(cluster_count):
            members = points[labels == cluster_id]
            if len(members):
                centroids[cluster_id] = members.mean(axis=0)
    return labels, centroids


def apply_team_assignments(
    tracks: Iterable[dict[str, Any]],
    assignments: dict[int, TeamAssignment],
) -> list[dict[str, Any]]:
    enriched: list[dict[str, Any]] = []
    for track in tracks:
        item = dict(track)
        assignment = assignments.get(int(item["track_id"]))
        item["team"] = assignment.team if assignment else UNKNOWN
        if assignment:
            item["team_color_bgr"] = list(assignment.color_bgr)
            item["team_cluster_id"] = assignment.cluster_id
            item["team_color_distance"] = assignment.distance
            item["team_color_motion_pixels"] = assignment.motion_pixels
            item["team_clustering_candidate"] = assignment.clustering_candidate
        enriched.append(item)
    return enriched


def summarize_assignments(assignments: dict[int, TeamAssignment]) -> dict[str, int]:
    summary = {TEAM_A: 0, TEAM_B: 0, REFEREE: 0, UNKNOWN: 0}
    for assignment in assignments.values():
        summary[assignment.team] = summary.get(assignment.team, 0) + 1
    return summary


def assignment_color_centroids(assignments: dict[int, TeamAssignment]) -> dict[str, dict[str, Any]]:
    np = _np()
    centroids: dict[str, dict[str, Any]] = {}
    for team in (TEAM_A, TEAM_B):
        colors = np.array(
            [
                assignment.color_bgr
                for assignment in assignments.values()
                if assignment.team == team and assignment.clustering_candidate
            ],
            dtype=float,
        )
        if len(colors) == 0:
            colors = np.array(
                [assignment.color_bgr for assignment in assignments.values() if assignment.team == team],
                dtype=float,
            )
        if len(colors) == 0:
            continue
        color = np.mean(colors, axis=0)
        bgr = [float(color[0]), float(color[1]), float(color[2])]
        centroids[team] = {"bgr": bgr, "hex": bgr_to_hex(bgr)}
    return centroids


def bgr_to_hex(color_bgr: Iterable[float]) -> str:
    b, g, r = (max(0, min(255, int(round(value)))) for value in color_bgr)
    return f"#{r:02x}{g:02x}{b:02x}"


def load_tracks(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_team_assignments(
    assignments: dict[int, TeamAssignment],
    output_json: str | Path,
    tracks: Iterable[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "assignments": [asdict(assignments[track_id]) for track_id in sorted(assignments)],
        "summary": summarize_assignments(assignments),
        "centroids": assignment_color_centroids(assignments),
    }
    if tracks is not None:
        result["tracks"] = apply_team_assignments(tracks, assignments)
    path = Path(output_json)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Cluster tracked players into jersey-color teams.")
    parser.add_argument("tracks_json", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output-json", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    cv2 = _require_cv2()
    tracks_result = load_tracks(args.tracks_json)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    frames_by_index = {
        int(frame_info["sample_index"]): cv2.imread(frame_info["path"])
        for frame_info in manifest.get("frames", [])
    }
    features = track_color_features(frames_by_index, tracks_result.get("tracks", []))
    assignments = cluster_team_colors(features)
    result = save_team_assignments(assignments, args.output_json, tracks=tracks_result.get("tracks", []))
    print(f"Wrote {len(result['assignments'])} team assignment(s) to {args.output_json}")
    print("Team color centroids:")
    print(json.dumps(result["centroids"], indent=2))
    print(json.dumps(result["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
