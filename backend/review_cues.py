"""Conservative replay cues. A short visual reversal never certifies a score."""
import numpy as np


def near_wrist(sess, p):
    _, w, h, _ = sess["ball_scan"]
    frames = sess["landmarks"]["frames"]
    i = p["frame"]
    if not 0 <= i < len(frames) or w <= 0 or h <= 0:
        return False
    img = frames[i].get("img")
    if img is None or len(img) < 25:
        return False
    arm = [16] if sess["real_hand"] == "R" else [15]
    a = np.asarray(img, dtype=float)[[11, 12, 23, 24] + arm, :]
    if not np.isfinite(a).all() or (a[:, 3] < .60).any() or ((a[:, :2] < 0) | (a[:, :2] > 1)).any():
        return False
    xy = a[:, :2] * [w, h]
    scale = np.linalg.norm(xy[:2].mean(0) - xy[2:4].mean(0))
    ball = [p['x'], p['y']]
    if not (0 <= ball[0] < w and 0 <= ball[1] < h):
        return False
    return bool(scale >= 10 and np.linalg.norm(xy[-1] - ball) <= 1.2 * scale)


def raw(p):
    return p.get('source') == 'auto_frozen_color_motion' or (p.get('large') and 'green_gain' in p)


def check_support(sess, points, c, lo, hi):
    """Extra independent vetoes. Keep the original fit, turn, distance and agreement checks."""
    if not lo <= c <= hi:
        return "outside_segment"
    if any(c-5 < cut <= c+5 for cut in sess["ball_scan"][3]):
        return "scene_boundary"
    if not all(any(raw(p) and 1 <= direction * (p["frame"] - c) <= 5 for p in points)
               for direction in (-1, 1)):
        return "no_direct_color_pair"
    if not any(abs(p["frame"] - c) <= 1 and p.get("source") != "roi_temporal_difference_only"
               and near_wrist(sess, p) for p in points):
        return "no_visible_same_frame_pair"
    return None


def short_turn(sess, s, points):
    """Five consecutive observed points straddling one reversal near the forward motion peak."""
    peak = s.get("peak")
    if peak is None or sess.get("hand_conflict") or s.get("evidence_state") != "visible_candidate":
        return None
    rows = {p["frame"]:p for p in points if p.get("source") != "roi_temporal_difference_only"}
    hits = []
    radius = max(2, round(.12 * sess["landmarks"]["fps"]))
    for c, center in rows.items():
        if abs(c-peak) > radius or not s["swing_start"] < c < s["end"]:
            continue
        q = [rows.get(i) for i in range(c-2, c+3)]
        if not all(q) or not (any(map(raw, q[:2])) and any(map(raw, q[3:]))):
            continue
        if any(c-2 < cut <= c+2 for cut in sess["ball_scan"][3]):
            continue
        xy = np.array([[p["x"], p["y"]] for p in q], float)
        dx = np.diff(xy[:,0])
        if not ((np.all(dx[:2] > 5) and np.all(dx[2:] < -5)) or
                (np.all(dx[:2] < -5) and np.all(dx[2:] > 5))):
            continue
        u, v = xy[2]-xy[0], xy[4]-xy[2]
        if 1 - u@v/(np.linalg.norm(u)*np.linalg.norm(v)) >= 1.3 and near_wrist(sess, center):
            hits.append(c)
    return hits[0] if len(hits) == 1 else None

