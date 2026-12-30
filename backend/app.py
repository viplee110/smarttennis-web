"""
app.py — SmartTennis MVP 后端 (FastAPI)
========================================
POST /api/analyze  上传 10 秒正手视频 → 返回:
    - 动力链时序图 (PNG, base64)
    - 影子骨架叠加图 (PNG, base64)
    - 对照德约 IQR band 的诊断报告 (JSON)
GET  /            手机友好的前端页面
GET  /api/health  健康检查
"""
from __future__ import annotations
import base64, collections, json, os, tempfile, uuid, time

import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles

import sys
from fastapi import Header
from motion_api import Library

import pose
import kinetic_chain as kc
import diagnose
import shadow
import shot_evidence
from review_cues import short_turn
import flight
import pose_roi
from experimental import local_candidates
import score_gate
import motion_estimate
import curve_support
import evidence13
import selective_review
import training_principles

BASE = os.path.dirname(__file__)
FRONTEND = os.path.abspath(os.path.join(BASE, "..", "frontend"))
REFERENCE_PATH = os.path.join(BASE, "reference", "djokovic_forehand.json")
MAX_UPLOAD = int(os.environ.get("MAX_UPLOAD_MB", "60")) * 1024 * 1024
MAX_SWINGS = int(os.environ.get("MAX_SWINGS", "40"))
MAX_DURATION_S = int(os.environ.get("MAX_DURATION_S", "90"))   # 上传视频时长上限(秒)

app = FastAPI(title="SmartTennis MVP")

with open(REFERENCE_PATH, encoding="utf-8") as fh:
    REFERENCE = json.load(fh)


@app.on_event("startup")
def _warmup() -> None:
    """部署/重启后, 在第一个真实用户到来前先热好慢路径: matplotlib 字体缓存 +
    MediaPipe 模型加载。否则冷容器上的第一次分析会明显变慢(手机端可能等到超时),
    重试(已热)才正常——正是'重启撞上用户'那次报错的成因。启动失败不影响服务。"""
    import sys
    try:
        shadow.render_sequence_timeline({}, {}, 1.0, 1.0)   # 触发字体缓存 + CJK 选择
    except Exception as e:                                    # noqa: BLE001
        print(f"[warmup] matplotlib 预热跳过: {e}", file=sys.stderr)
    try:
        pose.warmup()                                        # 预加载姿态模型
    except Exception as e:                                    # noqa: BLE001
        print(f"[warmup] 模型预热跳过: {e}", file=sys.stderr)
    print("[warmup] 完成: matplotlib + 姿态模型已预热", file=sys.stderr)


def _inject_rot_pre_band(ref: dict) -> None:
    """从已有 ideal_curve 现导德约'击球前旋转完成度'参考值, 注入 metrics_band(无需重建参考)。
    band 宽度为启发式(只有单条代表曲线、非208条IQR); 日后重建参考可换成真IQR。"""
    try:
        ic = ref["reference"]["ideal_curve"]; t = ic["t"]; hip = ic["hip"]; sho = ic["shoulder"]
        pre = sum(abs(hip[i]) + abs(sho[i]) for i in range(len(t)) if t[i] < 0)
        tot = sum(abs(hip[i]) + abs(sho[i]) for i in range(len(t))) + 1e-9
        med = round(pre / tot, 3)
    except Exception:                                # noqa: BLE001
        med = 0.6
    bands = ref.setdefault("metrics_band", {})
    if "rot_pre_frac" not in bands:                  # 新参考带自带真分布, 仅旧带才用启发式
        bands["rot_pre_frac"] = {
            "lo": round(med * 0.6, 3), "hi": 1.0, "p10": round(med * 0.45, 3), "p90": 1.0,
            "median": med, "min": 0.0, "max": 1.0, "n": 1}


_inject_rot_pre_band(REFERENCE)

# 德约参考的面朝方向 (用于跨机位镜像对齐)
_ref_cp = REFERENCE["reference"].get("contact_pose_img")
REF_FACING = kc.detect_facing([{"img": _ref_cp}]) if _ref_cp else 1.0


def _asset_ver() -> str:
    """德约静态图内容哈希, 作为资源URL版本号 → 图一变就强制浏览器重新下载,
    根治'重新生成了同名图但手机Safari仍显示旧缓存'的问题。"""
    import hashlib
    try:
        with open(os.path.join(FRONTEND, "assets", "djokovic_contact.jpg"), "rb") as fh:
            return hashlib.md5(fh.read()).hexdigest()[:8]
    except OSError:
        return "1"


ASSET_VER = _asset_ver()


# ── 会话缓存: 保存已提取的 landmarks 与视频, 供滑杆校正 contact 后快速重算 ──
SESSIONS: "collections.OrderedDict[str, dict]" = collections.OrderedDict()
MAX_SESSIONS = 12


def _store_session(token: str, landmarks: dict, video_path: str, hand: str) -> None:
    SESSIONS[token] = {"landmarks": landmarks, "video": video_path, "hand": hand}
    while len(SESSIONS) > MAX_SESSIONS:           # 淘汰最旧会话并删其临时视频
        _, old = SESSIONS.popitem(last=False)
        try:
            os.unlink(old["video"])
        except OSError:
            pass


def _analyze_segment(data,hand,contact,seg,bounds):
    if seg is not None and bounds is None and contact is not None and contact>seg[0]:
        # Manual start/end bound the available evidence. Locate the backswing
        # bottom inside this interval instead of treating the first frame as a peak.
        a,b=seg
        fps=float(data["fps"])
        frames=data["frames"][a:b+1]
        resolved=hand
        if resolved=="auto":
            resolved=kc.detect_handedness(kc.load_world(data)[0],fps)
        pos,_=kc._fwd_track(frames,resolved,kc.detect_facing(frames))
        left=max(0,contact-a-round(2*fps))
        start=a+left+int(pos[left:contact-a+1].argmin())
        return kc.analyze(data,hand=resolved,contact_override=contact,seg=(start,b),observation_bounds=(a,b))
    return kc.analyze(data,hand=hand,contact_override=contact,seg=seg,observation_bounds=bounds)


def _detail_images(session, video_path, landmarks, res, seg, observation_bounds):
    """Merge three reads only for an immutable session with verified timestamps."""
    if (session is None or session.get("landmarks") is not landmarks or
            session.get("video") != video_path):
        return None
    frames = landmarks["frames"]
    clock = landmarks.get("presentation_clock") or {}
    times = clock.get("times")
    fps = float(landmarks.get("fps", 30.0))
    if (clock.get("state") != "uniform" or times is None or len(times) != len(frames)
            or not np.isfinite(fps) or fps <= 0):
        return None

    c = int(res["contact"])
    lo, hi = _slider_window(fps, c, len(frames), seg)
    a, b = observation_bounds or seg or (0, len(frames)-1)
    if not (0 <= a <= c <= b < len(frames) and 0 <= lo <= c <= hi < len(frames)):
        return None
    phases = [int(round(c + tau * res.get("loading_s", 1.0) * fps))
              for tau in shadow.SCRUB_PHASES]
    # Frames excluded by this cut must stay blank, even if cached for a wider cut.
    requests = {("phase", i) for i in phases if a <= i <= b}
    requests.update(("slider", i) for i in range(lo, hi+1))
    requests.add(("contact", c))
    cache = session.get("_detail_jpegs", {})
    images = {k: cache[k] for k in requests if k in cache}
    missing = requests.difference(images)

    if missing:
        cap = cv2.VideoCapture(video_path)
        try:
            next_i = None
            for i in sorted({i for kind, i in missing}):
                if next_i is None or i-next_i > 32:
                    if not cap.set(cv2.CAP_PROP_POS_FRAMES, i):
                        return None
                    next_i = i
                while next_i < i:
                    if not cap.grab():
                        return None
                    next_i += 1
                ok, frame = cap.read()
                next_i += 1
                if not ok or cap.get(cv2.CAP_PROP_POS_FRAMES) != i+1:
                    return None
                pts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                if not abs(pts - times[i]) <= min(.0015, .2/fps):
                    return None
                # Draw only after the unmarked preview. Skeleton rendering mutates
                # BGR pixels, so make one separate copy when both sizes are needed.
                if ("slider", i) in missing:
                    thumb = _encode_thumb(frame)
                    if not thumb:
                        return None
                    images["slider", i] = thumb
                if ("contact", i) in missing:
                    raw = frame.copy() if ("phase", i) in missing else frame
                    images["contact", i] = shadow.draw_skeleton_on_frame(raw, frames[i].get("img"))
                if ("phase", i) in missing:
                    images["phase", i] = shadow.draw_skeleton_on_frame(
                        frame, frames[i].get("img"), max_w=240)
        except cv2.error:
            return None
        finally:
            cap.release()

    # Keep only encoded JPEG data URLs for this session. No file handles, raw
    # frames, mutable responses, assumptions about contact or shared cache keys.
    if missing:
        lru = collections.OrderedDict(cache)
        for key in sorted(images):
            lru[key] = images[key]
            lru.move_to_end(key)
        total = sum(map(len, lru.values()))
        while total > 1024*1024:
            total -= len(lru.popitem(last=False)[1])
        session["_detail_jpegs"] = lru
    return (images["contact", c], [images.get(("phase", i)) for i in phases],
            [lo, hi], {str(i): images["slider", i] for i in range(lo, hi+1)})


def _build_result(landmarks: dict, video_path: str, hand: str,
                  contact_override: int = None, seg: tuple = None, observation_bounds: tuple = None, *, detail_session=None) -> dict:
    """跑分析 + 渲染, 给定 contact(自动或滑杆指定) 与可选挥拍片段 seg。analyze/recompute 共用。"""
    res = _analyze_segment(landmarks,hand,contact_override,seg,observation_bounds)
    report = diagnose.diagnose(res["metrics"], REFERENCE,
                               loading_frames=res.get("loading_frames"))
    ref = REFERENCE["reference"]
    chart,seq_chart=curve_support.render(landmarks,res,ref.get('ideal_curve'))

    contact_idx = int(res["contact"])
    contact_pose = landmarks["frames"][contact_idx].get("img")
    shared = _detail_images(detail_session, video_path, landmarks, res, seg, observation_bounds)
    if shared is None:
        user_contact = None
        frame = shadow.grab_frame(video_path, contact_idx)
        if frame is not None:
            user_contact = shadow.draw_skeleton_on_frame(frame, contact_pose)
    else:
        user_contact, scrub_user, detail_window, detail_thumbs = shared

    mirror_user = res.get("facing", 1.0) != REF_FACING
    # 3D 视角归一化: 取用户/德约 contact 帧的 world 坐标, 还原同一侧视
    uw = res["world"][contact_idx].tolist() if 0 <= contact_idx < len(res["world"]) else None
    overlay = None
    if (contact_pose and ref.get("contact_pose_img") and
            score_gate.coverage(landmarks["frames"],[11,12,23,24],contact_idx,contact_idx)==1):
        overlay = shadow.render_shadow_overlay(
            contact_pose, ref["contact_pose_img"], mirror_user=mirror_user,
            user_world=uw, ref_world=ref.get("contact_pose_world"))

    # 同步逐帧 scrubber: 线性相位映射(每相位点=各自 contact + τ·loading)。
    # 注: 曾试 DTW 非线性对应, 但它会按信号相似度 warp 掉用户的击球帧, 致逐帧不同步,
    # 反而忠实度更差 → 回退线性, 让用户能扫到自己挥拍的每一帧。
    fps_u = float(landmarks.get("fps", 30.0))
    if shared is None:
        scrub_user = shadow.scrub_strip(
            video_path, landmarks["frames"], res["contact"], res.get("loading_s", 1.0), fps_u,
            bounds=observation_bounds or seg) # 仅自动片段含安全准备段；人工选择仍按选定范围

    scalar = {k: round(float(v), 3) for k, v in res["metrics"].items()
              if isinstance(v, (int, float)) and not isinstance(v, bool)}

    # 发力顺序可靠性守卫: 前挥段(引拍底→击球)帧数太少 → 相位轴被压扁、散点/时序不可信。
    # 成因一: 视频从挥拍中途开始拍(没拍到向后引拍), 引拍底被取到片段开头 → 装载过短;
    # 成因二: 帧率太低。两者都提示重拍, 避免误导用户(见 rot_pre_frac / 发力时间轴 的相位失真)。
    fwd_frames = int(res["contact"]) - int(res.get("swing_start", 0))
    seq_warn = ""
    if fwd_frames < 6:
        if int(res.get("swing_start", 0)) < 5:
            seq_warn = ("⚠️ 你的视频可能从挥拍中途开始(没拍到向后引拍),发力顺序/相位分析可能不准。"
                        "建议：从持拍准备-向后引拍开始,拍完整动作到收拍结束。")
        else:
            seq_warn = ("⚠️ 前挥段采样帧数太少,发力顺序的精细先后不可信。"
                        "建议：用慢动作(120/240fps)拍摄以提升时序精度。")

    return {
        "ok": True, "hand": res["signals"]["hand"],
        "valid_ratio": round(res["valid_ratio"], 3),
        "contact": int(res["contact"]), "motion_start":int(res["swing_start"]), "observation_bounds":res["observation_bounds"], "n_frames": int(res.get("n_frames") or 0),
        "seq_warn": seq_warn,
        "metrics": scalar, "report": report,
        "kinetic_chart": chart, "sequence_chart": seq_chart, "seq_axis": shadow.SEQ_AXIS,
        "shadow_overlay": overlay,
        "user_contact": user_contact, "contact_has_pose": bool(contact_pose),
        "djokovic_contact": f"/assets/djokovic_contact.jpg?v={ASSET_VER}",
        **({"window": detail_window, "thumbs": detail_thumbs} if shared is not None else {}),
        "scrub_user": scrub_user,
        "scrub_source_frames":[int(round(res["contact"] + tau*res.get("loading_s",1.0)*fps_u)) if image else None
                               for tau,image in zip(shadow.SCRUB_PHASES,scrub_user)],
        "scrub_djoko": [f"/assets/djoko_scrub/{i:02d}.jpg?v={ASSET_VER}"
                        for i in range(len(shadow.SCRUB_PHASES))],
        "scrub_phases": shadow.SCRUB_PHASES,
    }


def _encode_thumb(fr, width: int = 132) -> "str | None":
    h, w = fr.shape[:2]
    th = cv2.resize(fr, (width, max(1, int(h * width / w))))
    ok, buf = cv2.imencode(".jpg", th, [cv2.IMWRITE_JPEG_QUALITY, 70])
    if not ok:
        return None
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def _frame_thumbs(video_path: str, indices, width: int = 132) -> dict:
    """抠出指定帧号的小缩略图(base64), 返回 {帧号字符串: dataURL}。"""
    out = {}
    cap = cv2.VideoCapture(video_path)
    current=0
    for idx in sorted(set(int(t) for t in indices)):
        if idx-current>100:
            if not cap.set(cv2.CAP_PROP_POS_FRAMES,idx):continue
            current=idx
        while current<idx and cap.grab():current+=1
        if current!=idx:break
        ok, fr = cap.read()
        current+=1
        if ok:
            t = _encode_thumb(fr, width)
            if t:
                out[str(idx)] = t
    cap.release()
    return out


def _thumbs(video_path: str, lo: int, hi: int, width: int = 132) -> dict:
    """[lo,hi] 每帧缩略图, 供击球帧滑杆即时预览。"""
    # Adjacent thumbnails are consecutive decoded frames. Avoid seeking
    # back to a keyframe dozens of times on every contact adjustment.
    out={}
    cap=cv2.VideoCapture(video_path)
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES,lo)
        for i in range(lo,hi+1):
            ok,fr=cap.read()
            if not ok:break
            thumb=_encode_thumb(fr,width)
            if thumb:out[str(i)]=thumb
    finally:
        cap.release()
    return out


def _filmstrip(video_path: str, n_frames: int, fps: float, max_thumbs: int = 60) -> dict:
    """全视频稀疏缩略图(约每 0.4s 一帧), 供"片段起止"滑杆拖动时预览。"""
    if n_frames <= 0:
        return {}
    step = max(int(round(0.4 * fps)), (n_frames + max_thumbs - 1) // max_thumbs, 1)
    idxs = list(range(0, n_frames, step))
    if idxs and idxs[-1] != n_frames - 1:
        idxs.append(n_frames - 1)
    return _frame_thumbs(video_path, idxs, width=120)


def _slider_window(fps: float, contact: int, n: int, bounds=None):
    """击球帧校正滑杆的窗口 [lo,hi] 及逐帧缩略图; bounds 给定时钳制在挥拍片段内。"""
    lo = max(0, contact - int(round(0.8 * fps)))
    hi = min(n - 1, contact + int(round(0.5 * fps)))
    if bounds:
        m = int(round(0.5 * fps))                 # 给余量: 自动片段可能切早, 让用户能拖到片段外的真实击球帧
        lo = max(0, max(lo, int(bounds[0]) - m)); hi = min(n - 1, min(hi, int(bounds[1]) + m))
    if hi < lo:
        hi = lo
    return [lo, hi]


def _contact_slider(video_path: str, fps: float, contact: int, n: int, bounds=None):
    lo, hi = _slider_window(fps, contact, n, bounds)
    return [lo, hi], _thumbs(video_path, lo, hi)


def _video_duration(video_path: str):
    """快速读视频时长(秒); 拿不到返回 None。"""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    nf = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
    cap.release()
    return (nf / fps) if fps > 0 and nf > 0 else None


_archive = Library(sys.modules[__name__])

@app.get("/api/health")
def health():
    return {"motion_library":_archive.active, "status": "ok", "reference_strokes": REFERENCE.get("n_strokes"), "max_duration_s": MAX_DURATION_S, "max_upload_mb": MAX_UPLOAD//1024//1024, "max_frames": pose.MAX_FRAMES, "max_swings": MAX_SWINGS}


@app.post("/api/analyze")
async def analyze(video: UploadFile = File(...), hand: str = Form("auto"),
                  view: str = Form("unknown"), normal_speed: bool = Form(False),
                  summary_only: bool = Form(False), x_motion_proof: str = Header("")):
    data = await video.read(MAX_UPLOAD + 1)
    if not data:
        raise HTTPException(400, "空文件")
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, f"文件过大 (上限 {MAX_UPLOAD // 1024 // 1024}MB)")
    hand = hand if hand in ("L", "R") else "auto"   # 用户指定惯用手, 否则自动判定

    token = uuid.uuid4().hex
    suffix = os.path.splitext(video.filename or "")[1] or ".mp4"
    if len(suffix)>12 or not suffix[1:].isalnum():
        suffix=".mp4"
    path = os.path.join(tempfile.gettempdir(), f"st_{token}{suffix}")
    with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as fh:
        fh.write(data)

    # 时长上限预检 (避免在超长视频上空跑 MediaPipe)
    dur = _video_duration(path)
    if dur is not None and dur > MAX_DURATION_S + 1.0:
        os.unlink(path)
        raise HTTPException(413, f"视频时长约 {dur:.0f} 秒, 超过 {MAX_DURATION_S} 秒上限。"
                                 f"请先裁剪到只含挥拍的 {MAX_DURATION_S} 秒内再上传。")
    cap_probe=cv2.VideoCapture(path)
    frame_count=int(cap_probe.get(cv2.CAP_PROP_FRAME_COUNT))
    cap_probe.release()
    if frame_count>pose.MAX_FRAMES:
        os.unlink(path)
        raise HTTPException(413,f"视频共有 {frame_count} 帧，超过 {pose.MAX_FRAMES} 帧上限，请分段上传")
    try:
        shared = None
        if os.environ.get("SMARTTENNIS_SERIAL_SCAN") == "1":
            landmarks = pose_roi.extract(path)
        else:
            landmarks, shared = shot_evidence.shared_scan(path, pose_roi.extract)
    except RuntimeError as e:
        os.unlink(path)
        raise HTTPException(422, str(e))

    frames = landmarks["frames"]
    fps = float(landmarks.get("fps", 30.0))
    n = len(frames)
    if n < 10:                                      # 帧太少 → 无法构成一次挥拍 (也防下游空数组)
        os.unlink(path)
        raise HTTPException(422, "视频太短或未能稳定提取到骨架, 请上传包含完整挥拍(引拍→收拍)的视频。")
    if n / fps > MAX_DURATION_S + 1.0:              # 后备: 部分容器读不到时长元数据
        os.unlink(path)
        raise HTTPException(413, f"视频时长约 {n / fps:.0f} 秒, 超过 {MAX_DURATION_S} 秒上限, 请裁剪后再传。")

    _store_session(token, landmarks, path, hand)    # 保留视频供片段/滑杆重算

    # 自动切出候选挥拍片段 (纯姿态, 无重型 ML); 默认分析最强的一拍, 其余供用户切换
    facing = kc.detect_facing(frames)
    real_hand = hand if hand in ("L", "R") else kc.detect_handedness(kc.load_world(landmarks)[0], fps)
    sess=SESSIONS[token]
    if hand=="auto":
        w=kc.load_world(landmarks)[0]
        # A single speed spike (e.g. at a splice) can reverse the chosen hand.
        speeds=[np.percentile(kc._smooth(kc._wrist_speed(w,j,fps)),95) for j in (kc.R_WR,kc.L_WR)]
        sess["hand_conflict"]=bool((speeds[0]>=speeds[1]) != (real_hand=="R"))
    timings=dict(landmarks.get('timings',{}));t=time.monotonic()
    sess.update(real_hand=real_hand,view=view if view in ("side_hitting_arm","front_oblique_45") else "unknown",normal_speed=normal_speed)
    try:
        sess['ball_scan']=shared if shared is not None else shot_evidence.scan(path,n)
    except Exception:
        sess['ball_scan']=None
    timings['scan_fallback_s' if shared is not None else 'ball_scan_s']=time.monotonic()-t;t=time.monotonic()
    cuts=(sess.get('ball_scan') or ({},0,0,[]))[3]
    swings=[]
    boundaries=[0]+cuts+[n]
    for lo,hi in zip(boundaries,boundaries[1:]):
        if hi-lo<10:continue
        sub={"frames":frames[lo:hi],"fps":fps}
        subhand=real_hand
        try:
            subhand=hand if hand in ("L","R") else kc.detect_handedness(kc.load_world(sub)[0],fps)
            cand,_=local_candidates(sub,subhand)
        except Exception:
            cand=[]
        if not cand:
            cand=kc.detect_swing_multiple(sub["frames"],fps,real_hand,max_n=MAX_SWINGS+1)
        for k,row in enumerate(cand):
            x=dict(row)
            for field in ("swing_start","contact","end","peak"):
                if field in x:x[field]=int(x[field])+lo
            # Expanded ball search, separated at midpoints between pose candidates.
            x["search_lo"]=max(lo,x["swing_start"]-round(.5*fps),lo+(cand[k-1]["contact"]+row["contact"])//2+1 if k else lo)
            x["search_hi"]=min(hi-1,x["end"]+round(.5*fps),lo+(cand[k+1]["contact"]+row["contact"])//2 if k+1<len(cand) else hi-1)
            left,right=x["search_lo"],x["search_hi"]
            if right<=left or not left<=x["contact"]<=right: continue
            x["end"]=min(right,x["end"])
            if x["swing_start"]<left:
                local=frames[left:x["contact"]+1]
                if len(local)<2: continue
                pos,_=kc._fwd_track(local,subhand,kc.detect_facing(local))
                x["swing_start"]=left+int(pos.argmin())
            x["swing_start"]=min(x["swing_start"],x["end"]-1)
            if x["swing_start"]<left:continue
            swings.append(x)
    if len(swings)>MAX_SWINGS:
        SESSIONS.pop(token,None)
        os.unlink(path)
        raise HTTPException(413,f"候选挥拍超过 {MAX_SWINGS} 拍上限，请分段上传")
    sess["swings"]=swings
    timings["candidate_s"]=time.monotonic()-t;t=time.monotonic()
    summaries=[]
    for k,s_ in enumerate(swings):
        original_seg=(s_["swing_start"],s_["end"])
        e=shot_evidence.shot_info(sess,original_seg,s_["contact"])
        ev=e["contact_evidence"]
        strong=ev.get("state")=="supported_candidate"
        turn=None if strong else short_turn(sess,s_,e["ball_track"])
        priority="supported" if strong else "turn" if turn is not None else "other"
        if strong:
            c=sum(ev["window"])//2
            if s_["search_lo"]<=c<=s_["search_hi"]:
                s_["pose_contact"]=s_["contact"];s_["contact"]=c
                s_["end"]=min(s_["search_hi"],max(s_["end"],c+round(.3*fps)))
                s_["swing_start"]=max(s_["search_lo"],min(s_["swing_start"],c-1))
                sess["evidence_cache"][(s_["swing_start"],s_["end"])]=sess["evidence_cache"][original_seg]
        elif turn is not None:
            # Preview only. Never overwrite an evidence window or certify a contact.
            s_["legacy_pose_contact"]=s_["contact"]
            s_["contact"]=turn
            for evidence in (ev, sess["evidence_cache"][original_seg]["contact_evidence"]):
                evidence["pose_preview"]="ball_turn_preview"
                evidence["preview_frame"]=turn
        elif (sess["view"] in ("side_hitting_arm","front_oblique_45")
              and not sess.get("hand_conflict") and s_.get("evidence_state")=="visible_candidate"
              and s_["swing_start"] < s_.get("peak",-1) < s_["end"]):
            # Pose-only preview. Segments, searches and independent ball gates stay unchanged.
            # A maximum reach in follow-through can lag the forward velocity peak.
            s_["legacy_pose_contact"] = s_["contact"]
            s_["contact"] = int(s_["peak"])
            for evidence in (ev, sess["evidence_cache"][original_seg]["contact_evidence"]):
                evidence["pose_contact"] = s_["contact"]
                evidence["pose_preview"] = "forward_velocity_peak"
        # A proposed position changes the preview, never the independent impact gate.
        # This runs once during upload, not on slider moves or manual submissions.
        if not strong and sess.get("view")=="side_hitting_arm":
            cue=flight.review(sess,s_)
            if cue['state']=='turn_preview':
                priority="turn"
                s_["contact"]=cue["frame"]
                # Replay only the observations selected on the two flights.
                # Never draw a fitted center or an interpolated ball at the hit.
                obs=cue["pre"]+cue["post"]
                if cue["observed_center"]:obs=obs+[[cue["frame"],*cue["point"]]]
                lo0,hi0=cue['bounds']
                track=[p for p in e["ball_track"] if not lo0<=p['frame']<=hi0]
                track.extend(dict(frame=i,x=x,y=y,source="flight_observation") for i,x,y in obs)
                e["ball_track"]=sess["evidence_cache"][original_seg]["ball_track"]=sorted(track,key=lambda p:p['frame'])
            for evidence in (ev,sess["evidence_cache"][original_seg]["contact_evidence"]):
                evidence["local_turn"]=cue
                if cue["state"]=="turn_preview":
                    evidence.update(preview_frame=cue["frame"],pose_preview="local_turn_preview")
        s_["initial_segment"]=(s_["swing_start"],s_["end"])
        summaries.append({"i":k,"review_priority":priority,"swing_start":s_["swing_start"],"contact":s_["contact"],"end":s_["end"],
            "duration_s":round((s_["end"]-s_["swing_start"])/fps,2),**{a:b for a,b in e.items() if a!="ball_track"}})
    timings["association_roi_speed_s"]=time.monotonic()-t;t=time.monotonic()
    speed_vals=[r["ball_speed_kmh"] for r in summaries if r.get("ball_speed_kmh") is not None]
    summary={"racket_scan":True, "uncalibrated":True,
             "independent_count":sum(bool(row["contact_evidence"].get("independent_match")) for row in summaries),
             "candidate_count":len(swings),"speed_samples":len(speed_vals),"speed_range_kmh":[min(speed_vals),max(speed_vals)] if speed_vals else None,
             "score_state":"reference_only_pending_view_validation","note":"候选挥拍，需人工核实；没有可信球速时留空"}
    sess["summaries"]=summaries
    sess["summary"]=summary
    # No second video decode or detail chart generation for overview grades.
    for row in summaries:
        row["motion_summary"] = _preview_motion(sess, row)
    timings["motion_summary_s"]=time.monotonic()-t
    t=time.monotonic()
    cand_thumbs=_frame_thumbs(path,[s["contact"] for s in swings])
    for row in summaries: row["thumb"]=cand_thumbs.get(str(row["contact"]))
    if summary_only:
        tracking=shot_evidence.replay(sess)
        timings["thumbs_replay_s"]=time.monotonic()-t
        response = JSONResponse({"ok":True,"token":token,"hand":real_hand,"hand_conflict":sess.get("hand_conflict",False),"n_frames":n,"fps":fps,"swings":summaries,"summary":summary,"tracking":tracking,"clock_state":sess["landmarks"].get("presentation_clock",{}).get("state"),"timings":timings})
        _archive.arm(sess,x_motion_proof)
        return response
    default_seg = None
    if swings:
        best = max(swings, key=lambda s: s["vf"])
        default_seg = (best["swing_start"], best["end"])

    obs_bounds=_automatic_observation_bounds(sess,default_seg) if default_seg else None
    result = _build_result(landmarks, path, hand, contact_override=best["contact"] if default_seg else None, seg=default_seg, observation_bounds=obs_bounds, detail_session=sess)
    c = result["contact"]
    if "thumbs" in result:
        win, thumbs = result.pop("window"), result.pop("thumbs")
    else:
        win, thumbs = _contact_slider(path, fps, c, n, default_seg)
    cand_thumbs = _frame_thumbs(path, [s["contact"] for s in swings])
    result.update({
        "token": token, "n_frames": n, "fps": fps,
        "window": win, "thumbs": thumbs,"clock_state":sess["landmarks"].get("presentation_clock",{}).get("state"),
        "filmstrip": _filmstrip(path, n, fps),
        "swings": summaries, "summary":summary, "tracking":shot_evidence.replay(sess),
    })
    if default_seg:
        e=shot_evidence.shot_info(sess,default_seg,c)
        result.update(e)
        result["score_evidence"]=_score_evidence(sess,default_seg,c,e,obs_bounds)
    else:
        result.update(score_state="review_required",score_evidence=score_gate.assess([],REFERENCE,"other"))
    _guard_report(result)
    _add_training(sess,result,bool(obs_bounds))
    selective_review.attach(sess,result,REFERENCE,default_seg if obs_bounds else None)
    response=JSONResponse(result)
    _archive.arm(sess,x_motion_proof)
    if default_seg:
        _archive.remember(sess,result,swings.index(best),default_seg)
    return response


def _motion_summary(m):
    return dict(contact=m["contact"],count=m["count"],total_25=m["total_25"],
                total_span=m["total_span"],scores=[x["score"] for x in m["items"]])


def _preview_motion(sess,row):
    """Use the exact automatic bounds and pose evidence used when opening a shot."""
    lo,c,hi=row['swing_start'],row['contact'],row['end']
    bounds=_automatic_observation_bounds(sess,(lo,hi))
    if not bounds or not lo<c<hi:return None
    try:
        gate=_score_evidence(sess,(lo,hi),c,row,bounds)
        stub=dict(motion_start=lo,contact=c,observation_bounds=bounds,hand=sess['real_hand'],
                  contact_evidence=row['contact_evidence'])
        m=motion_estimate.estimate(sess['landmarks'],stub['hand'],sess['view'],c,lo,bounds,
            row['contact_evidence'],gate,REFERENCE,extra=evidence13.reserve(sess,stub,True))
        return _motion_summary(m)
    except (ArithmeticError,IndexError,KeyError,RuntimeError,TypeError,ValueError):
        # A malformed candidate must not suppress playback of the other shots.
        return None


def _add_training(sess,result,auto=False):
    lm=sess["landmarks"]
    gate=result["score_evidence"]
    coarse=evidence13.reserve(sess,result,auto)
    result["motion_estimate"]=motion_estimate.estimate(
        lm, result["hand"], sess["view"], result["contact"], result["motion_start"],
        result["observation_bounds"], result.get("contact_evidence") or {}, gate, REFERENCE,extra=coarse)
    result["curve_support"]=curve_support.assess(sess,result)
    result["training"]=training_principles.describe(result.get("observations_2d",[]),gate,
        result["observation_bounds"],result["contact"],lm["fps"],sess["real_hand"],lm["frames"],sess["view"])
    result["available_2d"]=sum(m.get("state")=="observed_2d" for m in result.get("observations_2d",[]))


def _guard_report(result):
    """Expose the same decision to legacy API consumers and the detail view."""
    g=result["score_evidence"]
    report=result["report"]
    rows={m["key"]:m for m in g["metrics"]}
    report.update(score=g["overall_reference_median"],summary=g["view_note"] or g["reference_label"],
                  n_swings=1,locked=[k for k,m in rows.items() if m["state"]!="stable"])
    for item in report["items"]:
        m=rows[item["key"]]
        item.update(score=m["score_reference_median"],value=m["value_median"],label=m["label"],
                    locked=m["state"]!="stable",status=m["reference_direction"],ok=None,
                    tip=m["advice_note"] or ("仅供参考" if m["state"]=="stable" else "暂无可靠比较"))


def _automatic_observation_bounds(sess,seg):
    """Original, unedited automatic segment only. Keep adjacent shots disjoint."""
    if seg is None:return None
    n=len(sess["landmarks"]["frames"]); swings=sess.get("swings",[])
    for i,row in enumerate(swings):
        if (row["swing_start"],row["end"])!=seg:continue
        if row.get("manual_edited",False):return None
        if "search_lo" not in row or "search_hi" not in row:return None
        lo=max(0,int(row["search_lo"]))
        hi=min(n-1,int(row["search_hi"]))
        # search bounds are monotonically separated at original pose candidates.
        # They may share an endpoint; assign it to the earlier swing only.
        if i:lo=max(lo,int(swings[i-1].get("search_hi",lo-1))+1)
        if not lo<=seg[0]<=seg[1]<=hi:return None
        return (lo,hi)
    return None


def _score_evidence(sess,seg,contact,e,observation_bounds=None):
    lo,hi=seg
    win=tuple(e["contact_evidence"].get("window") or ())
    key=(lo,hi,contact,e["contact_evidence"].get("state"),e["contact_evidence"].get("auto_state"),win,sess["view"],observation_bounds)
    cache=sess.setdefault("reference_gate_cache",{})
    if key in cache:return cache[key]
    view={"side_hitting_arm":"side","front_oblique_45":"front45"}.get(sess["view"],"other")
    verified=shot_evidence.contact_evidence_matches(e["contact_evidence"],contact)
    conflict=bool(sess.get("hand_conflict"))
    if sess["hand"]=="auto" and hi-lo>=2:
        part={**sess["landmarks"],"frames":sess["landmarks"]["frames"][lo:hi+1]}
        w,_,fps=kc.load_world(part)
        if kc.detect_handedness(w,fps)!=sess["real_hand"]:conflict=True
    variants=[]
    if view=="side" and verified:
        # Do not remove an unstable edge of the original ball-evidence window
        # when the user selects its opposite edge. Test both uncertainties.
        centers=sorted(set(range(contact-1,contact+2)) | set(range(win[0],win[1]+1)))
        for c in centers:
            if not lo<c<=hi:
                variants=[]
                break
            r=_analyze_segment(sess["landmarks"],sess["hand"],c,seg,observation_bounds)
            if not r.get("metrics_valid",True):
                variants=[]
                break
            args=(sess["landmarks"],r["swing_start"],c,sess["real_hand"],r["signals"]["window"])
            issues=score_gate.window_issues(*args,r["observation_bounds"])
            # A 4/5 neighbourhood can hide a missing selected-frame wrist or
            # torso. Never let the adjacent frames authorize contact scores.
            if c==contact:
                wrist=15 if sess["real_hand"]=="L" else 16
                if not score_gate.coverage(sess["landmarks"]["frames"],[11,12,23,24,wrist],contact,contact):
                    issues.update(contact_forward="local_visibility_gap",contact_height="local_visibility_gap")
            if conflict:issues={k:"hand_conflict" for k in diagnose.ORDER}
            variants.append({"metrics":r["metrics"],"loading_frames":r["loading_frames"],
                             "coverage":score_gate.evidence(*args),"issues":issues})
    result=score_gate.assess(variants,REFERENCE,view)
    if sess["landmarks"].get("presentation_clock",{}).get("state") in ("variable","unknown"):
        for metric in result["metrics"]:
            if metric["key"] in ("seq_lead","rot_pre_frac"):
                metric.update(state="observation_only",value_median=None,value_range=None,score_reference_median=None,
                              score_sensitivity_range=None,reference_direction=None)
                metric["reason"].append("presentation_timing_unreliable")
        result["stable_count"]=sum(m["state"]=="stable" for m in result["metrics"])
        result["overall_reference_median"]=result["overall_reference_range"]=None
        result["view_note"]="视频时间戳不均匀或不可核验，暂不比较精细发力时序。"
    result["contact_supported"]=verified
    result["hand_conflict"]=conflict
    if not verified:
        result["view_note"]="当前触球位置缺少一致的独立图像证据，请查看动作粗估和逐帧对比，严格分暂缺。"
        for metric in result["metrics"]:
            if "contact_evidence_unconfirmed" not in metric["reason"]:metric["reason"].append("contact_evidence_unconfirmed")
    cache[key]=result
    return result


@app.post("/api/recompute")
async def recompute(token: str = Form(...), contact: int = Form(-1),
                    seg_lo: int = Form(-1), seg_hi: int = Form(-1), shot: int = Form(-1),
                    x_motion_proof: str = Header(""), manual_slot: int = Form(-1)):
    """滑杆校正击球帧 / 选定挥拍片段后, 用缓存 landmarks 快速重算 (不重跑 MediaPipe)。
    contact<0 表示该片段内自动找击球; seg_lo/seg_hi 给定时只在该片段内分析。"""
    sess = SESSIONS.get(token)
    if not sess:
        raise HTTPException(404, "会话已过期, 请重新上传分析")
    binding=_archive.check(sess,x_motion_proof)
    if binding and shot<0 and isinstance(manual_slot,int) and manual_slot!=-1:
        if not len(sess["swings"])<=manual_slot<MAX_SWINGS*2:
            raise HTTPException(400,"补拍编号无效")
    SESSIONS.move_to_end(token)
    landmarks = sess["landmarks"]
    fps = float(landmarks.get("fps", 30.0))
    n = len(landmarks["frames"])
    if shot < -1 or shot>=len(sess.get("swings",[])): raise HTTPException(400,"无此挥拍")
    if shot>=0 and seg_lo<0 and seg_hi<0:
        ss=sess["swings"][shot];seg_lo,seg_hi=ss["swing_start"],ss["end"]
    if (seg_lo>=0 or seg_hi>=0) and not (0<=seg_lo<seg_hi<n): raise HTTPException(400,"片段范围无效")
    if contact>=n or (contact>=0 and seg_lo>=0 and not seg_lo<=contact<=seg_hi): raise HTTPException(400,"触球帧超出范围")
    seg = (seg_lo, seg_hi) if (seg_lo >= 0 and seg_hi > seg_lo) else None
    contact_override = int(contact) if contact >= 0 else None
    auto_anchor=None
    obs_bounds=None
    keep_auto=False
    if shot>=0:
        row=sess["swings"][shot]
        original=(row["swing_start"],row["end"])
        if seg!=original and len(sess["swings"])>1:
            # An indexed edit must not enter a neighbour's evidence.
            if ((shot and seg_lo<=sess["swings"][shot-1]["search_hi"]) or
                (shot+1<len(sess["swings"]) and seg_hi>=sess["swings"][shot+1]["search_lo"])):
                raise HTTPException(400,"范围进入相邻拍，请缩短片段或返回总览单独补拍")
        if seg==tuple(row.get("initial_segment",original)):
            restored={**row,"swing_start":seg_lo,"end":seg_hi,"manual_edited":False}
            rows=list(sess["swings"])
            rows[shot]=restored
            obs_bounds=_automatic_observation_bounds({**sess,"swings":rows},seg)
            keep_auto=True
        elif seg_lo==row.get("initial_segment",original)[0]:
            # Editing the tail must not discard unedited lead-in frames. Keep
            # the strict association and never borrow a neighbouring swing.
            low=max(0,row["search_lo"],sess["swings"][shot-1]["search_hi"]+1 if shot else 0)
            if low<=seg_lo and seg_hi<=row["search_hi"]:
                obs_bounds=(low,seg_hi)
        if seg==original:
            if contact_override is None:
                if row.get("contact_selected"):contact_override=row["contact"]
                else:auto_anchor=row["contact"]
    # Unindexed manual additions never inherit an automatic preparation window.
    result = _build_result(landmarks, sess["video"], sess["hand"],
                           contact_override=contact_override if contact_override is not None else auto_anchor, seg=seg, observation_bounds=obs_bounds, detail_session=sess)
    c = result["contact"]
    if "thumbs" in result:
        win, thumbs = result.pop("window"), result.pop("thumbs")
    else:
        win, thumbs = _contact_slider(sess["video"], fps, c, n, seg)
    result.update({"token": token, "n_frames": n, "fps": fps,
                   "window": win, "thumbs": thumbs,"clock_state":landmarks.get("presentation_clock",{}).get("state")})
    e=shot_evidence.shot_info(sess,seg or (0,n-1),c,contact_override,strict=not keep_auto)
    result.update(e)
    result["score_evidence"]=_score_evidence(sess,seg or (0,n-1),c,e,obs_bounds)
    if contact_override is not None and seg is not None and shot>=0:
        result["review_priority"]="manual"
        for i,row in enumerate(sess.get("summaries",[])):
            if i==shot:
                for k in ("contact_evidence","ball_speed","ball_speed_kmh","view_evidence","score_state","review_priority","observations_2d"):
                    row[k]=result[k]
                row.update(contact=result["contact"],swing_start=seg[0],end=seg[1],duration_s=round((seg[1]-seg[0])/fps,2),
                           thumb=thumbs.get(str(result["contact"]),row.get("thumb")))
                if i<len(sess["swings"]):
                    previous=sess["swings"][i]
                    edited=tuple(previous.get("initial_segment",original))!=seg
                    previous.update(swing_start=seg[0],end=seg[1],contact=result["contact"],manual_edited=edited,contact_selected=True)
        vals=[r["ball_speed_kmh"] for r in sess.get("summaries",[]) if r.get("ball_speed_kmh") is not None]
        sess["summary"]["independent_count"]=sum(bool(r["contact_evidence"].get("independent_match")) for r in sess["summaries"])
        sess["summary"].update(speed_samples=len(vals),speed_range_kmh=[min(vals),max(vals)] if vals else None)
    _guard_report(result)
    _add_training(sess,result,bool(keep_auto and obs_bounds))
    if contact_override is not None and shot>=0 and seg is not None:
        sess["summaries"][shot]["motion_summary"]=_motion_summary(result["motion_estimate"])
    selective_review.attach(sess,result,REFERENCE,seg if keep_auto and obs_bounds else None)
    result.update(swings=sess.get("summaries",[]),summary=sess.get("summary",{}))
    response=JSONResponse(result)
    _archive.remember(sess,result,shot,seg,manual_slot)
    return response


@app.post("/api/shot")
async def get_shot(token: str = Form(...), shot: int = Form(...), x_motion_proof: str = Header("")):
    return await recompute(token,-1,-1,-1,shot,x_motion_proof,-1)


# Serialize opt-in detector work on small CPU instances. Scoring never waits on this lock.
import threading
_racket_lock = threading.Lock()


@app.post("/api/racket")
async def racket(token: str = Form(...), shot: int = Form(...),
                 mode: str = Form("sparse"), seg_lo: int = Form(-1), seg_hi: int = Form(-1),
                 x_motion_proof: str = Header("")):
    sess=SESSIONS.get(token)
    if not sess:raise HTTPException(404,"会话已过期")
    from fastapi.concurrency import run_in_threadpool
    if mode not in ("track","sparse"):raise HTTPException(400,"未知扫描方式")
    full=mode=="track" and shot==-1
    if not full and not 0<=shot<len(sess["swings"]):
        raise HTTPException(400,"无此挥拍")
    row={} if full else dict(sess["swings"][shot])
    if mode=="sparse" or (not full and seg_lo==seg_hi==-1):
        seg_lo,seg_hi=int(row["swing_start"]),int(row["end"])
    if not 0<=seg_lo<=seg_hi<len(sess['landmarks']['frames']):
        raise HTTPException(400,"片段超出视频范围")
    if mode=="track" and seg_hi-seg_lo>=(120 if full else 360):
        raise HTTPException(400,"请分段追踪")
    SESSIONS.move_to_end(token)
    key=(mode,shot,seg_lo,seg_hi)
    def compute():
        with _racket_lock:
            cache=sess.setdefault("racket_cache",{})
            if key not in cache:
                if mode=="track":
                    from racket_track import track
                    result=track(sess,seg_lo,seg_hi,full=full)
                else:
                    from racket_optional import search
                    result=search(sess,row)
                if result.get("state") in ("decode_failed","seek_failed"):
                    raise HTTPException(422,"无法读取目标帧，请重试")
                cache[key]=result
                if len(cache)>MAX_SWINGS*2:cache.pop(next(iter(cache)))
            return cache[key]
    binding=_archive.check(sess,x_motion_proof)
    if binding is not None:binding["inflight"]+=1
    try:
        result=await run_in_threadpool(compute)
        response=JSONResponse(result)
        _archive.track(binding,result,mode,shot,seg_lo,seg_hi)
        return response
    finally:
        if binding is not None:binding["inflight"]-=1


@app.post("/api/frame")
async def frame(token: str = Form(...), idx: int = Form(...), x_motion_proof: str = Header("")):
    """按需取单帧缩略图(base64), 供片段起止滑杆拖动时逐帧精确预览(不必预载全视频缩略图)。"""
    sess = SESSIONS.get(token)
    if not sess:
        raise HTTPException(404, "会话已过期, 请重新上传分析")
    _archive.check(sess,x_motion_proof)
    SESSIONS.move_to_end(token)
    n = len(sess["landmarks"]["frames"])
    i = max(0, min(n - 1, int(idx)))
    thumb = _frame_thumbs(sess["video"], [i], width=160).get(str(i))
    return JSONResponse({"ok": True, "idx": i, "thumb": thumb})


# 前端静态资源 (放最后, 不覆盖 /api/*)
# ── 教练盲评门户(独立页面, 主页无入口, 不影响普通用户) ──
import coach as _coach
app.include_router(_coach.router)


@app.get("/coach")
def coach_page():
    p = os.path.join(FRONTEND, "coach.html")
    if not os.path.isfile(p):
        raise HTTPException(404, "页面缺失")
    return FileResponse(p, media_type="text/html")


if os.path.isdir(FRONTEND):
    @app.get("/")
    def index():
        # no-cache: 每次部署后手机刷新一定拿到最新页面 (根治"重新部署了却还显示旧界面")
        return FileResponse(os.path.join(FRONTEND, "index.html"),
                            headers={"Cache-Control": "no-cache, no-store, must-revalidate"})
    app.mount("/", StaticFiles(directory=FRONTEND), name="static")
