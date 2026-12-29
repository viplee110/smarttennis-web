"""General practice prompts, independent of reference scores. No file or network I/O.

Frame indices are absolute, zero-based and inclusive. The .6/.4 second extents
follow score_gate.window_issues only to select footage, not to grade timing.
Use the existing 0.6 landmark and 4-of-5 coverage rules locally. No interpolation,
world coordinates, angle reconstruction, similarity scores or technique cutoffs.
"""
from math import isfinite
from operator import index
from statistics import median

_USTA = "https://www.usta.com/en/home/improve/tips-and-instruction/national/"
_LTA = "https://www.lta.org.uk/play/tennis-tips-and-techniques/"
_SOURCES = {
    "turn": ("USTA · Get Your Forehand Flowing", _USTA + "improve-your-tennis-game--get-your-forehand-flowing.html"),
    "contact": ("USTA · Tennis 101: The Forehand", _USTA + "learning-the-basics--forehand.html"),
    "feet": ("LTA · Tennis footwork", _LTA + "improve-your-tennis-footwork-on-court-with-these-simple-tips/"),
    "finish": ("LTA · How to play a tennis forehand", _LTA + "how-to-play-a-tennis-forehand/"),
}
_TITLES = {"preparation": "准备时的肩和髋", "spacing": "击球空间",
           "recovery": "随挥与回位", "capture": "先核对画面"}
_CORE = (11, 12, 23, 24)


def _xy(frame, joints):
    try:
        pts = {}
        for j in joints:
            x, y, z, vis = map(float, frame["img"][j][:4])
            if not (all(map(isfinite, (x, y, z, vis))) and
                    0 <= x <= 1 and 0 <= y <= 1 and .6 <= vis <= 1):
                return None
            pts[j] = (x, y)
        return pts
    except (KeyError, IndexError, TypeError, ValueError, OverflowError):
        return None


def _window(frames, bounds, a, b, joints, minimum=5):
    if a < bounds[0] or b > bounds[1] or b-a+1 < minimum:
        return None
    pts = [_xy(frames[i], joints) for i in range(a, b+1)]
    valid = [p is not None for p in pts]
    if sum(valid) * 5 < len(pts) * 4 or any(
            sum(valid[i:i+5]) < 4 for i in range(len(pts)-4)):
        return None
    return pts


def _pair(value):
    try:
        a, b = value
        return isfinite(a) and isfinite(b) and a <= b
    except (TypeError, ValueError, OverflowError):
        return False


def _percent(pts, fn):
    return median(fn(p) * 100 for p in pts if p is not None)


def _span(pts, i, j):
    return _percent(pts, lambda p: abs(p[i][0] - p[j][0]))


def describe(observations, gate, bounds, contact, fps, hand, frames, view):
    """Return display-ready Chinese text, supporting frame spans and source links."""
    items = []
    result = dict(title="正手训练观察", items=items, sources=[],
                  note="画面比例受机位和拍摄距离影响。练习提示独立于德约参考分，不能据此判断动作好坏。")

    def add(key, observation, advice, span=None, refs=()):
        items.append(dict(key=key, title=_TITLES[key], observation=observation,
                          advice=advice, frames=span, source_ids=list(refs),
                          state="observed_2d" if span else "needs_review"))
        return result

    gate = gate if isinstance(gate, dict) else {}
    expected = {"side_hitting_arm": "side", "front_oblique_45": "front45"}.get(view)
    if not expected or gate.get("view", expected) != expected:
        return add("capture", "机位未知或与当前片段不一致。",
                   "请核对机位，尽量从持拍侧正侧面或前斜 45° 固定拍摄，全身和球拍都要入镜。")
    if hand not in ("R", "L") or gate.get("hand_conflict"):
        return add("capture", "持拍侧尚未核实。", "检查视频是否镜像，再核对左右手和当前选手。")
    if gate.get("contact_supported") is not True:
        return add("capture", "所选触球帧缺少一致的独立图像证据。",
                   "逐帧核对来球、拍面和出球。若球被挡住，请从持拍侧补拍。")
    try:
        lo, hi = map(index, bounds)
        c = index(contact)
        if not 0 <= lo <= c <= hi < len(frames):
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        return add("capture", "无法定位本拍的观察范围。", "重新选定这一拍的起止帧和触球帧，避开相邻动作。")

    bounds = lo, hi
    rows = {r.get("key"): r for r in observations or () if isinstance(r, dict)}
    wrist = rows.get("projected_wrist_height", {})
    side, wr = ("右", 16) if hand == "R" else ("左", 15)
    try:
        fps = float(fps)
        clock_ok = isfinite(fps) and fps > 0 and not any(
            "presentation_timing_unreliable" in (m.get("reason") or ())
            for m in gate.get("metrics") or () if isinstance(m, dict))
    except (TypeError, ValueError, OverflowError):
        clock_ok = False

    # Compare disjoint five-frame medians, outside the three contact windows.
    a, b = c-round(.6*fps) if clock_ok else c, c-4
    pre = _window(frames, bounds, a, b, _CORE, minimum=10)
    if not clock_ok:
        add("preparation", "帧间隔无法核实，暂不划分准备片段。", "请使用保留原始帧率和时间戳的视频。")
    elif not pre:
        add("preparation", "触球前的片段过短，或双肩、双髋未能持续看清。",
            "将本拍起点前移到准备姿势，补拍时让两肩和髋部都入镜。")
    else:
        first, last = pre[:5], pre[-5:]
        add("preparation",
            f"比较本段开头和末尾各 5 帧的中位数，肩宽投影占画宽 {_span(first,11,12):.1f}% 和 {_span(last,11,12):.1f}%，"
            f"双髋横距占 {_span(first,23,24):.1f}% 和 {_span(last,23,24):.1f}%。这不能确定转体角度。",
            "回看肩和髋是否一起转入准备。请同伴轻抛球，先用非持拍手接球，再换正手轻击。", [a, b], ("turn",))

    # Whole-shot visibility and local visibility are independent. Require the
    # actual selected frame as well as all three supported five-frame windows.
    near = _window(frames, bounds, c-3, c+3, _CORE + (wr,))
    if not near or near[3] is None or not _pair(wrist.get("contact_range")):
        add("spacing", f"触球附近的{side}腕和躯干缺少连续可用的定位。",
            f"逐帧核对球拍和球。补拍时避免身体遮住{side}腕，保留触球前后的画面。")
    else:
        def distance(p):
            return abs(p[wr][0] - (p[23][0] + p[24][0])/2)
        values = [_percent(near[i:i+5], distance) for i in range(3)]
        low, high = f"{min(values):.1f}", f"{max(values):.1f}"
        width = low+"%" if low == high else low+"%–"+high+"%"
        add("spacing",
            f"触球候选帧附近，{side}腕到髋中点的横距约占画宽 {width}。手腕位置不能确定球拍触球点。",
            f"用小步调整站位，试着在身体{side}侧略靠前的舒适位置击球。逐帧核对球和拍面。", [c-3, c+3], ("contact", "feet"))

    a, b = c+4, c+round(.4*fps) if clock_ok else c
    post = _window(frames, bounds, a, b, _CORE + (wr, 27, 28))
    if not clock_ok:
        add("recovery", "帧间隔无法核实，暂不划分随挥片段。", "逐帧查看触球后的动作，保留原始视频。")
    elif not post:
        add("recovery", f"触球后片段过短，或{side}腕、躯干和双脚未能持续看清。",
            "保留随挥直到重新准备的画面，补拍时双脚不要出框。")
    else:
        height = _percent(post, lambda p: (p[23][1] + p[24][1])/2 - p[wr][1])
        level = "与髋中点近乎等高" if round(height, 1) == 0 else (
            f"比髋中点{'高' if height > 0 else '低'}约画高的 {abs(height):.1f}%")
        add("recovery",
            f"触球后这一段按中位数看，{side}腕{level}，双踝横距占画宽 {_span(post,27,28):.1f}%。无法确认是否已回位。",
            "让球拍顺势挥到舒服的位置，随后移动回位，把拍子带回身前准备下一球。", [a, b], ("finish", "feet"))

    used = {k for item in items for k in item["source_ids"]}
    result["sources"] = [dict(id=k, title=t, url=u) for k, (t, u) in _SOURCES.items() if k in used]
    return result

