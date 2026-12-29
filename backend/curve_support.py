"""Display policy for the two existing phase plots. Never changes a pose or grade."""
import math

import numpy as np

import kinetic_chain as kc
from diagnose import TIMING_MIN_LOADING
from evidence13 import requested
from short_gap import _observed


def _off(code, reason, **stats):
    return dict(available=False, estimated=False, code=code, reason=reason,
                kinetic_available=False, kinetic_reason=reason, **stats)


TRUNK = (kc.L_SH, kc.R_SH, kc.L_HIP, kc.R_HIP)
KINETIC_AXIS = (-1.6, .9)  # shadow.render_kinetic_chart
PNG = "data:image/png;base64,iVBORw0KGgo"


def _group(fs, joints, fps):
    """Discard hidden coordinates, allowing only short interior interpolations."""
    mask = np.array([[_observed(f, j) for j in joints] for f in fs])
    seen = mask.all(axis=1)
    gap = int(np.diff(np.r_[-1, np.flatnonzero(seen), len(seen)]).max() - 1)
    if not (seen.mean() >= .8 and gap <= 2 and gap/fps <= .067 and seen[0] and seen[-1]):
        return None, seen, gap
    coords = np.empty((len(fs), len(joints), 3))
    for k, j in enumerate(joints):
        idx = np.flatnonzero(mask[:, k])
        points = np.array([fs[i]["world"][j][:3] for i in idx], float)
        for axis in range(3):
            coords[:, k, axis] = np.interp(np.arange(len(fs)), idx, points[:, axis])
    return coords, seen, gap


def _plot(lm, result, axis, full):
    fps = float(lm["fps"])
    clock = lm.get("presentation_clock") or {}
    if clock.get("state") != "uniform" or not math.isfinite(fps) or fps <= 0:
        return _off("clock", "视频时间戳不均匀或无法核验，请用原始匀帧率视频。"), None
    hand = result["hand"]
    start, c = int(result["motion_start"]), int(result["contact"])
    left, right = map(int, result["observation_bounds"])
    load = c-start
    fs = lm["frames"]
    if not (hand in ("L", "R") and 0 <= left <= start < c < right < len(fs)
            and load >= kc.MIN_LOADING_FRAMES and right-c >= 3):
        return _off("short", "前挥或随挥帧数不足，请保留准备动作和击球后的连续画面。"), None

    # Keep only samples on this plot. Do not normalize against off-screen peaks.
    # Never extend the original crop or user-selected observation limits.
    a, b = requested(c, start, fps)
    a = max(left, a, c + math.ceil(axis[0]*load - 1e-9))
    b = min(right, b, c + math.floor(axis[1]*load + 1e-9))
    wrist = kc.R_WR if hand == "R" else kc.L_WR
    distal = (wrist-2, wrist) if full else (wrist,)
    # Trunk speed uses smooth + gradient + smooth (5 neighbours). Wrist
    # and arm use gradient + smooth (3). Clip unsupported plot edges only,
    # preserving at least the forward swing through three frames after contact.
    def edge(i, sign):
        return all(_observed(fs[min(right, max(left, i+sign*r))], j)
                   for r, joints in ((5, TRUNK), (3, distal)) for j in joints)
    while a <= start and not edge(a, -1):
        a += 1
    while b >= c+3 and not edge(b, 1):
        b -= 1
    if a > start or b < c+3:
        return _off("edge", "前挥或随挥边缘缺少连续关节观测，请检查选段和遮挡。"), None
    lo, hi = max(left, a-5), min(right, b+5)
    u, v = max(left, a-3), min(right, b+3)
    pts = clock.get("times")
    if pts is not None:
        dt = np.diff(np.asarray(pts[lo:hi+1], float))
        if (len(dt) != hi-lo or not np.isfinite(dt).all() or np.min(dt) <= 0
                or np.max(np.abs(dt - 1/fps)) > max(.0015, .08/fps)):
            return _off("clock", "本拍时间戳有缺失或跳变，暂无法对照运动趋势。"), None
    trunk, ts, tg = _group(fs[lo:hi+1], TRUNK, fps)
    arm, ws, wg = _group(fs[u:v+1], distal, fps)
    observed = ts[u-lo:v-lo+1] & ws
    stats = dict(window=[a, b], support=[lo, hi], arm_support=[u, v],
                 observed_frames=int(observed.sum()), max_gap_frames=max(tg, wg))
    if trunk is None or arm is None:
        return _off("visibility", "肩、髋或持拍手臂缺少连续观测，请检查遮挡或选段。", **stats), None

    # Check relative motion in the actual images on both sides of the anchor.
    radius = max(3, round(.15*fps))
    ids = np.flatnonzero(observed) + u
    ids = ids[(ids >= a) & (ids <= b) & (np.abs(ids-c) <= radius)]
    if np.sum(ids < c) < 2 or np.sum(ids > c) < 2:
        return _off("anchor", "所选位置前后可见帧不足，请核对选帧。", **stats), None
    im = np.asarray([fs[i]["img"] for i in ids], float)[:, [*TRUNK, wrist], :2]
    hip = im[:, 2:4].mean(1)
    size = np.median(np.linalg.norm(im[:, :2].mean(1)-hip, axis=1))
    travel = np.linalg.norm(np.diff(np.percentile(im[:, 4]-hip, [10, 90], axis=0), axis=0))
    if size < .045 or travel < .15*size:
        return _off("motion", "所选位置附近未看清手腕相对身体的挥动，请核对选帧或取景。", **stats), None
    axes = trunk[:, [1, 3]] - trunk[:, [0, 2]]
    torso = np.linalg.norm(trunk[:, :2].mean(1) - trunk[:, 2:4].mean(1), axis=1)
    if (np.any((torso < .15) | (torso > 1.))
            or np.any(np.linalg.norm(axes[:, :, [0, 2]], axis=2) < .03)):
        return _off("geometry", "肩髋骨架方向不可靠，请检查跟踪画面。", **stats), None

    # Unused channels and off-support positions remain NaN. All plotted raw
    # samples must be finite, with peaks recomputed over this exact interval.
    xyz = np.full((hi-lo+1, 33, 3), np.nan)
    xyz[:, TRUNK] = trunk
    xyz[u-lo:v-lo+1, distal] = arm
    if full:
        sh = kc.R_SH if hand == "R" else kc.L_SH
        links = arm - xyz[u-lo:v-lo+1, [sh, wrist-2]]
        if not np.all(np.linalg.norm(links, axis=2) > .03):
            return _off("geometry", "肘腕骨架位置不可靠，请检查跟踪画面。", **stats), None
    signals = kc.compute_signals(xyz, fps, hand)
    if not full:
        for k in ("upper_arm", "forearm"):
            del signals["raw"][k]
    sig = kc._crop_signals(signals, a-lo, b-lo+1)
    sig["t"] = np.arange(a, b+1)/fps
    sig["window"] = [a, b+1]
    raw = sig["raw"]
    if (not np.isfinite([*raw.values(), sig["xfactor"]]).all()
            or np.ptp(raw["wrist"]) < 1e-6 or (raw["hip"] + raw["shoulder"]).max() < 1e-6):
        return _off("signal", "躯干或手腕的运动信号不足，暂无法比较曲线。", **stats), None
    return stats, sig


def _plots(lm, result, seq_axis):
    try:
        base, seq = _plot(lm, result, (seq_axis["xmin"], seq_axis["xmax"]), False)
        if seq is None:
            return base, None, None
        advanced, kin = _plot(lm, result, KINETIC_AXIS, True)
        stats = dict(base, contact=int(result["contact"]),
                     loading_frames=int(result["contact"]-result["motion_start"]))
        for k in ("window", "support", "arm_support", "observed_frames", "max_gap_frames"):
            if k in advanced:
                stats["kinetic_"+k] = advanced[k]
        gap = base["max_gap_frames"] or (kin is not None and advanced["max_gap_frames"])
        return (dict(available=True, estimated=True, code="trend", kinetic_available=kin is not None,
                     kinetic_reason=advanced.get("reason", ""),
                     reason="按所选帧对齐，仅比较相对运动趋势。" + ("短时缺口处为估计。" if gap else ""),
                     **stats), seq, kin)
    except (KeyError, IndexError, AttributeError, TypeError, ValueError, OverflowError, FloatingPointError):
        return _off("invalid", "本拍关节或时间数据不完整，暂无法对照运动趋势。"), None, None


def render(landmarks, res, ideal_curve):
    """Return chart, seq_chart for app._build_result. Never modify scoring data."""
    import shadow
    query = dict(hand=res["signals"]["hand"], motion_start=res["swing_start"],
                 contact=res["contact"], observation_bounds=res["observation_bounds"])
    info, seq, kin = _plots(landmarks, query, shadow.SEQ_AXIS)
    if seq is None:
        return None, None
    t, load = res["metrics"]["contact_t"], res["loading_s"]
    chart = shadow.render_kinetic_chart(kin, t, ideal_curve, user_loading_s=load) if kin is not None else None
    seq_chart = shadow.render_power_transfer(seq, t, load, ideal_curve,
                                             locked=info["loading_frames"] < TIMING_MIN_LOADING)
    return chart, seq_chart


def assess(sess, result):
    """Apply the same plot support and the final hand check after shot selection."""
    if (sess.get("hand_conflict") or (result.get("score_evidence") or {}).get("hand_conflict")
            or result.get("hand") not in ("L", "R")):
        return _off("hand", "持拍手判断不一致，请指定左右手后重新分析。")
    info, _, _ = _plots(sess["landmarks"], result, result.get("seq_axis") or {"xmin": -1.65, "xmax": .72})
    if info["available"] and not str(result.get("sequence_chart", "")).startswith(PNG):
        return _off("chart", "本拍趋势图未生成，请重新分析。")
    if info["kinetic_available"] and not str(result.get("kinetic_chart", "")).startswith(PNG):
        info.update(kinetic_available=False, kinetic_reason="进阶图未生成，仍可查看身体和手腕趋势。")
    return info
