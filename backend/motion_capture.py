"""SmartTennis motion-v1. Only allowlisted numerical outputs cross the archive boundary.
No image renderer, decoder or external service is required by regrade_pose().
"""
from __future__ import annotations
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import subprocess
import time
import numpy as np

import curve_support
import diagnose
import evidence13
import kinetic_chain
import shadow

ROOT = Path(__file__).resolve().parent
SCHEMA = "st.motion/1"
ACTION_TYPES = {
    # Family, stroke side, number of hands used, special technique.
    "unknown": ("unknown", "unknown", None, "unknown"),
    "forehand": ("groundstroke", "forehand", None, "unknown"),
    "one_hand_backhand": ("groundstroke", "backhand", 1, "unknown"),
    "two_hand_backhand": ("groundstroke", "backhand", 2, "unknown"),
    "serve": ("serve", "unknown", None, "unknown"),
    "forehand_volley": ("volley", "forehand", None, "unknown"),
    "backhand_volley": ("volley", "backhand", None, "unknown"),
    "overhead": ("overhead", "unknown", None, "unknown"),
    "slice": ("groundstroke", "unknown", None, "slice"),
    "forehand_slice": ("groundstroke", "forehand", None, "slice"),
    "backhand_slice": ("groundstroke", "backhand", None, "slice"),
}
DETAIL = (
    "hand", "motion_start", "observation_bounds", "contact", "seq_warn", "metrics",
    "report", "score_state", "score_evidence", "contact_evidence", "motion_estimate",
    "view_evidence", "observations_2d", "training", "curve_support", "seq_axis",
    "ball_speed", "ball_speed_kmh", "ball_track", "contact_review"
)

def action(label, hand, source="mode_only", *, classifier_version=None, confidence=None):
    if source not in {"user","manual","model","mode_only"}:
        raise ValueError("invalid label source")
    if source=="mode_only" and label!="unknown":
        raise ValueError("analysis mode cannot classify a shot")
    if source=="model" and (not classifier_version or not 0 <= float(confidence) <= 1):
        raise ValueError("model attribution required")
    family, side, hands, technique = ACTION_TYPES[label]
    return dict(schema=1, analysis_mode="forehand", label=label, family=family, side=side,
                hands=hands, technique=technique, handedness=hand, source=source,
                classifier_version=classifier_version, confidence=confidence)

def plain(x):
    """Drop non-semantic timers. Never accept an unselected session dictionary."""
    if isinstance(x, (np.generic, np.ndarray)):
        return plain(x.tolist())
    if isinstance(x, dict):
        return {str(k):plain(v) for k,v in x.items() if k!="elapsed_ms"}
    if isinstance(x, (tuple,list)):
        return [plain(v) for v in x]
    if isinstance(x,float) and not math.isfinite(x):
        return None
    return x

def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,
                                     allow_nan=False,separators=(",",":")).encode()).hexdigest()

def file_hash(p):
    with Path(p).open("rb") as f:
        h=hashlib.sha256()
        for chunk in iter(lambda:f.read(65536),b""):
            h.update(chunk)
        return h.hexdigest()

def manifest(api):
    config=dict(limits=evidence13.LIMITS,axis=shadow.SEQ_AXIS,
                max_frames=api.pose.MAX_FRAMES,max_swings=api.MAX_SWINGS,
                max_duration=api.MAX_DURATION_S,serial_scan=os.environ.get("SMARTTENNIS_SERIAL_SCAN")=="1",
                timing_min=diagnose.TIMING_MIN_LOADING)
    sources={p.name:file_hash(p) for p in sorted(ROOT.glob("*.py")) if not p.name.startswith("test_")}
    return dict(schema=SCHEMA,source_sha256=digest(sources),sources=sources,
                candidate_parent="eadec61376217b7600d23ac2fd3d70d9cc0ad75f",
                scoring_version=evidence13.VERSION,config=config,config_sha256=digest(config),
                reference_sha256=file_hash(api.REFERENCE_PATH),runtime_reference_sha256=digest(api.REFERENCE),
                packages={name:importlib.metadata.version(name) for name in ("numpy","scipy","mediapipe")},
                opencv=api.cv2.__version__,models={"pose_sha256":file_hash(api.pose.MODEL_PATH),
                              "racket_sha256":file_hash(ROOT/"models"/"nanodet.onnx")})

def probe(path):
    # Do not read container tags, file names or absolute creation time into the archive.
    try:
        p=subprocess.run(["ffprobe","-v","error","-protocol_whitelist","file","-select_streams","v:0",
            "-show_entries","stream=width,height,time_base,avg_frame_rate","-of","json",str(path)],
            stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,check=True,timeout=4)
        s=json.loads(p.stdout)["streams"][0]
        out={k:int(s[k]) for k in ("width","height")}
        for k in ("time_base","avg_frame_rate"):
            if re.fullmatch(r"\d+/[1-9]\d*",s.get(k,"")):
                out[k]=s[k]
        return out
    except (ValueError,IndexError,KeyError,TypeError,OSError,subprocess.SubprocessError):
        return {"time_base":None}

def ball(p,source):
    q={k:p[k] for k in ("frame","x","y","width","height","area","motion","fill","hue","sat",
                         "brightness","green_gain","large","crowded","search_error_px") if k in p}
    q["source"]=p.get("source") or source
    q["estimated"]=bool(p.get("estimated") or q["source"] in ("estimate","prediction","interpolated"))
    q["verified"]=False
    return plain(q)

def make_base(sess,api):
    lm=sess["landmarks"]
    replay=sess["replay"]
    clock=lm.get("presentation_clock") or {}
    frames=lm["frames"]
    fps=float(lm["fps"])
    times=clock.get("times")
    if times is not None and len(times)!=len(frames):
        raise ValueError("time count does not match frames")
    obs,_,_,cuts=sess.get("ball_scan") or ({},0,0,[])
    selected={}
    for e in sess.get("evidence_cache",{}).values():
        for p in e.get("ball_track",[]):
            selected[(p["frame"],round(p["x"],1),round(p["y"],1))]=p.get("source")
    balls=[]
    for f in replay["frames"]:
        if f["ball"] is not None:
            i=f["idx"];x,y=f["ball"]
            balls.append(ball(dict(frame=i,x=x,y=y,source=selected.get((i,x,y))),"associated_candidate"))
    rows=[]
    for i,f in enumerate(frames):
        for key,stride in [("img",4),("world",3)]:
            a=f.get(key)
            if a is not None and (len(a)!=33 or any(len(p)!=stride for p in a)):
                raise ValueError("incomplete pose dimensions")
        rows.append(dict(frame=i,t=f["t"],img=f.get("img"),world=f.get("world")))
    return dict(schema=SCHEMA, build=manifest(api),analysis_mode="forehand",hand=sess["real_hand"],
            hand_input=sess["hand"],hand_conflict=bool(sess.get("hand_conflict")),view=sess["view"],
            normal_speed=sess["normal_speed"],width=int(replay["width"]),height=int(replay["height"]),
            stream=probe(sess["video"]),fps=fps,clock_state=clock.get("state","unknown"),
            time_source="decoded_relative_seconds" if times is not None else "nominal_fps_estimate",
            times=times if times is not None else [i/fps for i in range(len(frames))],
            frame_count=len(frames),frames=rows,roi=lm.get("roi"),cuts=plain(cuts),
            spaces=dict(img="normalized_xyz_visibility",world="model_relative_xyz",objects="source_pixels"),
            connections=replay["connections"],balls=balls,
            candidates=[ball(dict(q,frame=i),"image_candidate") for i,qs in obs.items() for q in qs],
            curve_reference=api.REFERENCE["reference"]["ideal_curve"])

def capture_detail(result,shot,lo,hi):
    d=plain({k:result[k] for k in DETAIL if k in result})
    d.update(shot=shot,lo=lo,hi=hi)
    d["ball_track"]=[ball(p,"associated_candidate") for p in d.get("ball_track",[])]
    return d

def scan_chunk(result,mode,shot,lo,hi):
    pts=[]
    for p in result.get("points",[]):
        q={k:p[k] for k in ("frame","x","y","axes","angle_rad","score","grip","grip_source",
                              "anchors","body_overlap","break_before","state") if k in p}
        q.update(source=p.get("source","sparse"),estimated=p.get("source")=="estimate",verified=False)
        pts.append(q)
    return plain(dict(mode=mode,shot=shot,lo=lo,hi=hi,state=result.get("state"),points=pts))

def numeric_plots(lm,d):
    """Exact numeric inputs to shadow.render_power_transfer and render_kinetic_chart."""
    info,seq,kin=curve_support._plots(lm,d,d.get("seq_axis") or shadow.SEQ_AXIS)
    support=d.get("curve_support",info)
    if not support["available"]:
        seq=kin=None
    if not support["kinetic_available"]:
        kin=None
    c=d["contact"];fps=lm["fps"]
    return plain(dict(seq=seq,kin=kin,contact_t=c/fps,loading_s=max((c-d["motion_start"])/fps,1e-3),
                      timing_locked=c-d["motion_start"]<diagnose.TIMING_MIN_LOADING))

def unopened(api,sess,i):
    """Lazy materialisation of an unopened automatic shot, without JPEG or PNG rendering."""
    row=sess["summaries"][i]
    lo,c,hi=(row[k] for k in ("swing_start","contact","end"))
    bounds=api._automatic_observation_bounds(sess,(lo,hi))
    lm=sess["landmarks"]
    a=api._analyze_segment(lm,sess["hand"],c,(lo,hi),bounds)
    evidence=sess["evidence_cache"][(lo,hi)]
    e={k:row[k] for k in ("contact_evidence","ball_speed","ball_speed_kmh","score_state","view_evidence","observations_2d")}
    e["ball_track"]=evidence["ball_track"]
    e["view_evidence"]=api.shot_evidence.assessment(
        {"frames":lm["frames"][lo:hi+1]},sess["view"],
        sum(lo<=p["frame"]<=hi for p in e["ball_track"]),0,
        e["contact_evidence"]["independent_match"],False,hand=sess["real_hand"])
    d=dict(e,hand=a["signals"]["hand"],motion_start=a["swing_start"],contact=int(a["contact"]),
           observation_bounds=a["observation_bounds"],seq_axis=shadow.SEQ_AXIS,
           metrics={k:round(float(v),3) for k,v in a["metrics"].items() if isinstance(v,(float,int)) and not isinstance(v,bool)},
           report=diagnose.diagnose(a["metrics"],api.REFERENCE,loading_frames=a["loading_frames"]),
           score_evidence=api._score_evidence(sess,(lo,hi),c,e,bounds))
    api._guard_report(d)
    extra=evidence13.reserve(sess,d,True)
    d["motion_estimate"]=api.motion_estimate.estimate(lm,d["hand"],sess["view"],c,d["motion_start"],
            d["observation_bounds"],d["contact_evidence"],d["score_evidence"],api.REFERENCE,extra=extra)
    d["curve_support"]=curve_support._plots(lm,d,shadow.SEQ_AXIS)[0]
    if sess.get("hand_conflict") or d["score_evidence"]["hand_conflict"]:
        d["curve_support"]=curve_support._off("hand","持拍手判断不一致")
    return capture_detail(d,i,lo,hi)

def snapshot_scores(api,sess,details,previous):
    old={x["shot"]:x["action"] for x in previous}
    rows=[]
    for i in sorted(set(range(len(sess["swings"]))) | set(details)):
        d=details.get(i)
        if d is None:
            d=unopened(api,sess,i)
        row=dict(d,snapshot_source="submitted_detail" if i in details else "overview",action=old.get(i) or action("unknown",d["hand"]),
                 curves=numeric_plots(sess["landmarks"],d))
        rows.append(row)
    return rows

def regrade_pose(base,shot,reference):
    """Offline research result only. Never replace the saved historical or strict gate."""
    if base["schema"]!=SCHEMA:
        raise ValueError("unsupported schema")
    lm=dict(frames=base["frames"],fps=base["fps"])
    a=kinetic_chain.analyze(lm,hand=shot["hand"],contact_override=shot["contact"],
                seg=(shot["motion_start"],shot["hi"]),observation_bounds=tuple(shot["observation_bounds"]))
    metrics=a["metrics"]
    r=diagnose.diagnose(metrics,reference,loading_frames=a["loading_frames"])
    return plain(dict(kind="pose_only_regrade",historical=False,contact_reverified=False,
                 strict_score=None,reference_sha256=digest(reference),scorer_sha256=file_hash(diagnose.__file__),
                 kinetic_sha256=file_hash(kinetic_chain.__file__),time=int(time.time()),
                 metrics={k:round(float(v),3) for k,v in metrics.items() if isinstance(v,(float,int)) and not isinstance(v,bool)},
                 reference_only=r))
