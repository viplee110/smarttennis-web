"""
pose.py — 用 MediaPipe 从视频逐帧提取 33 关节点 (复用已验证的提取逻辑)
=====================================================================
返回与 extract_landmarks.py 相同结构的 dict, 直接喂给 kinetic_chain.analyze。
"""
from __future__ import annotations
import os
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    PoseLandmarker, PoseLandmarkerOptions, RunningMode,
)

MODEL_PATH = os.environ.get(
    "POSE_MODEL_PATH",
    os.path.join(os.path.dirname(__file__), "models", "pose_landmarker_lite.task"),
)
MAX_FRAMES = int(os.environ.get("MAX_FRAMES", "2700"))   # bounded continuous recording


def _make_landmarker():
    return PoseLandmarker.create_from_options(PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=RunningMode.VIDEO, num_poses=1,
        min_pose_detection_confidence=0.5, min_tracking_confidence=0.5))


def warmup() -> None:
    """启动预热: 加载模型 + 跑一帧空白检测, 触发 MediaPipe 计算图初始化,
    使第一个真实请求不必承担冷启动开销。"""
    import numpy as np
    lm = _make_landmarker()
    try:
        blank = np.zeros((64, 64, 3), dtype=np.uint8)
        lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=blank), 0)
    finally:
        lm.close()


def extract_from_video(video_path: str,roi=None,allow_sparse=False,on_source_frame=None) -> dict:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    long_take = cap.get(cv2.CAP_PROP_FRAME_COUNT)>450
    landmarker = _make_landmarker()

    frames, presentation_ms, idx = [], [], 0
    try:
        while idx < MAX_FRAMES:
            ok, frame = cap.read()
            if not ok:
                break
            presentation_ms.append(float(cap.get(cv2.CAP_PROP_POS_MSEC)))
            if on_source_frame is not None:
                on_source_frame(idx, frame)
            h,w=frame.shape[:2]
            if roi is not None:
                x0,y0,x1,y1=roi
                frame=frame[y0:y1,x0:x1]
            if long_take and max(frame.shape[:2])>960:
                scale=960/max(frame.shape[:2])
                frame=cv2.resize(frame,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = landmarker.detect_for_video(img, int(idx * 1000.0 / fps))
            entry = {"frame": idx, "t": idx / fps}
            if res.pose_landmarks and res.pose_world_landmarks:
                lm, wm = res.pose_landmarks[0], res.pose_world_landmarks[0]
                entry["img"] = [[round(p.x, 5), round(p.y, 5), round(p.z, 5),
                                 round(p.visibility, 3)] for p in lm]
                if roi is not None:
                    for p in entry["img"]:
                        p[0]=(x0+p[0]*(x1-x0))/w
                        p[1]=(y0+p[1]*(y1-y0))/h
                        p[2]*=(x1-x0)/w
                entry["world"] = [[round(p.x, 5), round(p.y, 5), round(p.z, 5)]
                                  for p in wm]
            else:
                entry["img"] = entry["world"] = None
            frames.append(entry)
            idx += 1
        if idx == MAX_FRAMES and cap.read()[0]:
            raise RuntimeError(f"视频超过 {MAX_FRAMES} 帧上限，请裁剪或降低采样率后重试")
    finally:
        cap.release()
        landmarker.close()

    n_ok = sum(1 for f in frames if f["world"])
    if idx == 0:
        raise RuntimeError("视频没有可读帧")
    if n_ok / idx < 0.5 and not allow_sparse:
        raise RuntimeError(f"只有 {n_ok}/{idx} 帧检测到人体, 请确保画面中只有一位球员且全身可见")
    clock = presentation_clock(presentation_ms, fps)
    return {"video": os.path.basename(video_path), "fps": clock.get("nominal_fps", fps), "frames": frames, "presentation_clock": clock}


def presentation_clock(ms, container_fps):
    """Decode presentation times, not physical capture time. Fail closed on unknown/VFR timing."""
    a = np.array(ms, dtype=float) / 1000
    if len(a) < 2 or not np.all(np.isfinite(a)) or np.any(np.diff(a) <= 0):
        return {"state": "unknown", "times": None}
    a -= a[0]
    dt = np.diff(a)
    med = float(np.median(dt))
    # One-millisecond timestamp quantization is normal for many containers.
    if np.max(np.abs(dt-med)) > max(.0015, .08*med):
        return {"state": "variable", "times": a.tolist()}
    return {"state": "uniform", "nominal_fps": 1/med, "times": a.tolist()}
