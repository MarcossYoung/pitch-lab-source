from videoanalyst.formation_gate import episodes, frame_groups, score_against_labels


def box(fi, x, y, team=0, role="pitch_participant", xm=10.0, ym=10.0):
    return {"frame_index": fi, "timestamp_seconds": fi * 0.2, "bbox_xyxy": [x, y, x + 30, y + 90], "team": team,
            "role_hint": role, "x_m": xm, "y_m": ym}


def frame(fi, shift=0.0):
    return [box(fi, 100, 100, 0, xm=10 + shift, ym=10), box(fi, 125, 100, 1, "contact_group", xm=10.5 + shift, ym=10),
            box(fi, 150, 105, 1, xm=11 + shift, ym=10.2), box(fi, 900, 100, 0, xm=40, ym=30)]


def test_group_needs_close_boxes():
    g = frame_groups(frame(0))
    assert len(g) == 1 and g[0]["boxes"] == 3 and g[0]["teams"] == [0, 1]


def test_stationary_group_becomes_episode_moving_one_does_not():
    still = [r for i in range(15) for r in frame(i)]
    assert len(episodes(still)) == 1
    moving = [r for i in range(15) for r in frame(i, shift=i * 2.0)]
    assert episodes(moving) == []


def test_short_gap_is_bridged_and_score_counts():
    rows = [r for i in range(15) if i not in (6, 7) for r in frame(i)]
    eps = episodes(rows)
    assert len(eps) == 1 and eps[0]["first_frame"] == 0 and eps[0]["last_frame"] == 14
    labels = {"frames": [{"reviewed": True, "boxes": [1]}, {"reviewed": True, "boxes": []}]}
    assert score_against_labels(eps, labels, stride=5) == {"tp": 1, "fn": 0, "fp": 1, "tn": 0}
