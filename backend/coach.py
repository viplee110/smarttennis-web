"""
coach.py — 教练盲评门户(效度评测数据采集)
=============================================
设计(2026-07-08):
- 一人一码: coach_data/codes.json {"码": {"name": "教练A"}}; 评分按码落盘, 天然归属。
- 盲评: 教练只看到原始视频片段(无骨架/无系统分数/无来源标注); 每位教练看同一批、
  但顺序按其授权码做确定性洗牌(防串答案时对照位置)。
- 评测集: coach_data/manifest.json [{"id":"c01","file":"clips/c01.mp4", ...隐藏字段}] ——
  隐藏字段(来源/锚点/重复标记)永不下发给前端, 只在离线分析时用。
- 数据: coach_data/ratings/<码>.json, 原子写盘; 容器外挂载(docker -v), 重部署不丢。
- 防不认真: 前端上报每条停留秒数; 重复/锚点片段在 manifest 里定义, 离线核查。
- 上传(2026-12-21): 评测集就绪之前, codes.json 里带 "upload": true 的授权码登录后进入上传步骤,
  把学员的原始视频直接传到 coach_data/uploads/<码>/S01.mov…(按到达顺序编号)。
  只收文件、不做任何分析、不显示任何系统结果——教练先看到系统输出, 后面的盲评就不算数了。
  manifest.json 一出现(片段整理好), 同一个链接自动变成评分, 不再接收视频。

普通用户完全无感: 独立页面 /coach, 主页无入口; 不触碰任何分析代码路径。
"""
from __future__ import annotations
import hashlib
import json
import os
import random
import re
import shutil
import time

import threading
from urllib.parse import unquote

import cv2
from fastapi import APIRouter, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from pydantic import BaseModel

router = APIRouter(prefix="/api/coach")
_LOCK = threading.Lock()          # 评分文件读-改-写互斥(同码双开设备的竞态保护)

# 原因芯片白名单(教练行话, 刻意不含我们的指标名——离线才映射回指标, 免得给教练发答案)。
# 前 7 个映射到现有指标(逐指标验证效度); 后 5 个映射不到 = "缺口探针"(反推我们缺哪个指标)。
FAULT_CODES = frozenset((
    "contact_late", "contact_early", "contact_low", "contact_high",   # → contact_forward/height
    "arm_only", "no_load", "rotate_late",                             # → seq_lead/xfactor/rot_pre
    "footwork", "finish", "balance", "tempo", "other",               # → 无指标(缺口探针)
))
MAX_FAULTS = 6                    # 一拍最多记几个芯片(防手滑全选)
MIN_REPEAT_GAP = 6                # 隐藏重复与它的原片至少隔几条(挨着放教练一眼就认出来)

# 上传步骤的限制(都可用环境变量调)
UPLOAD_EXTS = {".mp4", ".mov", ".m4v", ".webm", ".avi", ".mkv", ".3gp"}
UPLOAD_TYPES = {"video/mp4": ".mp4", "video/quicktime": ".mov", "video/x-m4v": ".m4v",
                "video/webm": ".webm", "video/3gpp": ".3gp"}
MAX_UPLOAD_MB = int(os.environ.get("COACH_MAX_UPLOAD_MB", "800"))    # 单个视频上限
MAX_UPLOADS = int(os.environ.get("COACH_MAX_UPLOADS", "40"))         # 每个授权码最多几段
MIN_FREE_MB = int(os.environ.get("COACH_MIN_FREE_MB", "3072"))       # 磁盘剩余低于此值就不收

# 容器内路径; 部署时用 docker run -v /home/ubuntu/coach_data:/app/coach_data 挂载宿主目录
COACH_DIR = os.environ.get("COACH_DATA_DIR",
                           os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                        "coach_data"))


def _load_json(path, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def _codes() -> dict:
    return _load_json(os.path.join(COACH_DIR, "codes.json"), {})


def _manifest() -> list:
    return _load_json(os.path.join(COACH_DIR, "manifest.json"), [])


def _rating_path(code: str) -> str:
    return os.path.join(COACH_DIR, "ratings", f"{code}.json")


def _load_rating(code: str) -> dict:
    return _load_json(_rating_path(code),
                      {"code": code, "started_at": None, "ratings": {}, "submitted": False})


def _save_rating(code: str, doc: dict) -> None:
    os.makedirs(os.path.join(COACH_DIR, "ratings"), exist_ok=True)
    p = _rating_path(code)
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=1)
    os.replace(tmp, p)


def _auth(code: str) -> dict:
    info = _codes().get(code or "")
    if not info:
        raise HTTPException(403, "授权码无效")
    return info


def _clip_order(code: str, items: list) -> list:
    """同一批片段, 每位教练确定性洗牌(seed=码)——断点续评顺序稳定, 教练间顺序不同。
    items 是 manifest 条目; 返回 id 顺序。隐藏重复(repeat_of)与原片至少隔 MIN_REPEAT_GAP 条:
    洗完后把挨得太近的重复条换到别处(同样由 seed 决定, 所以结果仍然确定)。"""
    order = [it["id"] for it in items]
    rng = random.Random(code)
    rng.shuffle(order)
    rep = {it["id"]: it["repeat_of"] for it in items if it.get("repeat_of")}
    if rep:
        gap = min(MIN_REPEAT_GAP, max(1, len(order) // 4))
        for _ in range(500):
            pos = {c: i for i, c in enumerate(order)}
            bad = [r for r, o in rep.items() if o in pos and abs(pos[r] - pos[o]) < gap]
            if not bad:
                break
            i, j = pos[bad[0]], rng.randrange(len(order))
            order[i], order[j] = order[j], order[i]
    return order


# ---------- 上传步骤: 目录、索引、探测 ----------
def _can_upload(info: dict) -> bool:
    return bool(info.get("upload"))


def _upload_dir(code: str) -> str:
    """每个授权码一个目录。目录名只留字母数字, 加码的哈希防重名。"""
    slug = re.sub(r"[^A-Za-z0-9_-]", "", code)[:24] or "code"
    return os.path.join(COACH_DIR, "uploads",
                        f"{slug}-{hashlib.sha1(code.encode('utf-8')).hexdigest()[:8]}")


def _upload_index(code: str) -> dict:
    return _load_json(os.path.join(_upload_dir(code), "index.json"),
                      {"code": code, "next": 1, "items": []})


def _save_upload_index(code: str, doc: dict) -> None:
    d = _upload_dir(code)
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, "index.json")
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=1)
    os.replace(tmp, p)


def _public_uploads(doc: dict) -> list:
    """下发给上传页的列表: 编号、大小、时长、帧率。不含服务器路径。"""
    return [{"label": it["label"], "mb": round(it["bytes"] / 1e6, 1),
             "seconds": it.get("seconds", 0), "fps": it.get("fps", 0),
             "thumb": bool(it.get("thumb")), "ts": it.get("ts", "")}
            for it in doc.get("items", []) if not it.get("deleted")]


def _probe_upload(path: str, thumb: str) -> dict:
    """读帧率/时长/尺寸, 顺手存一张缩略图(教练靠它认出哪个编号是哪位学员)。
    读不出来不算失败: 有些手机编码 OpenCV 解不了, 文件照收, 离线再处理。"""
    meta = {"fps": 0.0, "seconds": 0.0, "w": 0, "h": 0, "thumb": False}
    try:
        cap = cv2.VideoCapture(path)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        meta.update(fps=round(fps, 2), seconds=round(n / fps, 1) if fps > 0 else 0.0,
                    w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0),
                    h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0))
        if n > 1 and fps > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, min(n - 1, int(round(fps))))
        ok, fr = cap.read()
        cap.release()
        if ok and fr is not None:
            h, w = fr.shape[:2]
            fr = cv2.resize(fr, (240, max(1, int(h * 240 / w))))
            meta["thumb"] = bool(cv2.imwrite(thumb, fr, [cv2.IMWRITE_JPEG_QUALITY, 70]))
    except Exception:                                  # noqa: BLE001
        pass
    return meta


def _finish_upload(code: str, tmp: str, ext: str, size: int) -> dict:
    """整段收完后: 定编号、改名、探测、记索引。在线程池里跑(有磁盘读写)。"""
    d = _upload_dir(code)
    with _LOCK:
        doc = _upload_index(code)
        n = int(doc.get("next", 1))
        label = f"S{n:02d}"
        final = os.path.join(d, label + ext)
        os.replace(tmp, final)
        doc["next"] = n + 1
        _save_upload_index(code, doc)                  # 先占住编号, 探测慢也不会撞号
    meta = _probe_upload(final, os.path.join(d, label + ".jpg"))
    with _LOCK:
        doc = _upload_index(code)
        doc["items"].append({"label": label, "file": label + ext, "bytes": size,
                             "ts": time.strftime("%Y-%m-%d %H:%M:%S"), **meta})
        _save_upload_index(code, doc)
    return {"ok": True, "label": label, "uploads": _public_uploads(doc)}


class LoginReq(BaseModel):
    code: str


class RateReq(BaseModel):
    code: str
    clip_id: str
    score: int           # 1~10 总体
    good: bool           # 好/差 二选一
    faults: list[str] = []   # 原因芯片 code(有序, 第一个=主要问题); 落盘按白名单过滤
    clarity: int = 0     # 拍摄清晰度 0未答/1看不清/2一般/3清楚(剔除拍摄质量混淆)
    comment: str = ""
    seconds: float = 0.0  # 该条停留时长(防敷衍核查用)


class SubmitReq(BaseModel):
    code: str


@router.post("/login")
def login(req: LoginReq):
    info = _auth(req.code)
    items = _manifest()
    if not items:
        if _can_upload(info):                          # 上传步骤(旧前端只认 reason, 照常提示)
            return {"ok": False, "stage": "upload", "name": info.get("name", ""),
                    "uploads": _public_uploads(_upload_index(req.code)),
                    "max_mb": MAX_UPLOAD_MB, "reason": "评测集尚未就绪, 请稍后再来"}
        return {"ok": False, "reason": "评测集尚未就绪, 请稍后再来"}
    doc = _load_rating(req.code)
    if doc.get("started_at") is None:
        doc["started_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        doc["name"] = info.get("name", "")
        _save_rating(req.code, doc)
    order = _clip_order(req.code, items)
    return {"ok": True, "name": info.get("name", ""),
            "clips": order,                        # 只有 id 顺序, 无任何隐藏字段
            "done": sorted(doc["ratings"].keys()),
            "submitted": bool(doc.get("submitted"))}


@router.get("/clip/{clip_id}")
def clip(clip_id: str, code: str):
    _auth(code)
    it = next((x for x in _manifest() if x["id"] == clip_id), None)
    if it is None:
        raise HTTPException(404, "无此片段")
    path = os.path.normpath(os.path.join(COACH_DIR, it["file"]))
    if not path.startswith(os.path.normpath(COACH_DIR)) or not os.path.isfile(path):
        raise HTTPException(404, "片段文件缺失")
    return FileResponse(path, media_type="video/mp4")


@router.post("/rate")
def rate(req: RateReq):
    _auth(req.code)
    if not any(x["id"] == req.clip_id for x in _manifest()):
        raise HTTPException(404, "无此片段")
    if isinstance(req.score, bool) or not 1 <= req.score <= 10:
        raise HTTPException(422, "score 需在 1~10")
    with _LOCK:
        doc = _load_rating(req.code)
        if doc.get("submitted"):
            raise HTTPException(409, "已最终提交, 不可修改")
        # 芯片按白名单过滤+去重保序(第一个=主要问题), 截断到 MAX_FAULTS; 未知 code 丢弃
        seen = set()
        faults = [f for f in (req.faults or [])
                  if f in FAULT_CODES and not (f in seen or seen.add(f))][:MAX_FAULTS]
        clarity = int(req.clarity) if req.clarity in (0, 1, 2, 3) else 0
        doc["ratings"][req.clip_id] = {
            "score": int(req.score), "good": bool(req.good),
            "faults": faults, "clarity": clarity,
            "comment": (req.comment or "")[:500],
            "seconds": round(float(req.seconds), 1),
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        _save_rating(req.code, doc)
    return {"ok": True, "done": len(doc["ratings"]), "total": len(_manifest())}


@router.post("/submit")
def submit(req: SubmitReq):
    _auth(req.code)
    with _LOCK:
        doc = _load_rating(req.code)
        missing = [it["id"] for it in _manifest() if it["id"] not in doc["ratings"]]
        if missing:
            raise HTTPException(422, f"还有 {len(missing)} 条未评")
        doc["submitted"] = True
        doc["submitted_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        _save_rating(req.code, doc)
    return {"ok": True}


# ---------- 上传步骤: 接口 ----------
class UploadDelReq(BaseModel):
    code: str
    label: str


def _upload_guard(code: str) -> dict:
    info = _auth(code)
    if not _can_upload(info):
        raise HTTPException(403, "此授权码不能上传视频")
    return info


@router.post("/upload")
async def upload(request: Request):
    """收一段原始视频。请求体就是文件本身(不是表单), 边收边写盘, 超限立刻掐断。
    授权码和文件名放在请求头里(URI 编码), 不进 URL。
    原文件名只用来认扩展名, 不落盘: 里面可能有学员姓名, 而同意书承诺不记录姓名。"""
    code = unquote(request.headers.get("x-coach-code", ""))
    _upload_guard(code)
    if _manifest():
        raise HTTPException(409, "评测片段已经整理好, 不再接收视频")
    orig = os.path.basename(unquote(request.headers.get("x-file-name", "")).replace("\\", "/"))[:80]
    ext = os.path.splitext(orig)[1].lower()
    if ext not in UPLOAD_EXTS:
        ext = UPLOAD_TYPES.get(request.headers.get("x-file-type", "").split(";")[0].strip().lower(), "")
    if not ext:
        raise HTTPException(415, "只接收视频文件")
    limit = MAX_UPLOAD_MB * 1024 * 1024
    clen = request.headers.get("content-length", "")
    if clen.isdigit() and int(clen) > limit:
        raise HTTPException(413, f"单个视频不能超过 {MAX_UPLOAD_MB} MB")
    d = _upload_dir(code)
    os.makedirs(d, exist_ok=True)
    if shutil.disk_usage(d).free < MIN_FREE_MB * 1024 * 1024:
        raise HTTPException(507, "服务器空间不足, 请联系管理员")
    with _LOCK:
        if len(_public_uploads(_upload_index(code))) >= MAX_UPLOADS:
            raise HTTPException(409, f"最多上传 {MAX_UPLOADS} 段")
    tmp = os.path.join(d, f".part-{int(time.time() * 1000)}-{random.randrange(10 ** 6)}")
    size = 0
    try:
        with open(tmp, "wb") as f:
            async for chunk in request.stream():
                size += len(chunk)
                if size > limit:
                    raise HTTPException(413, f"单个视频不能超过 {MAX_UPLOAD_MB} MB")
                f.write(chunk)
        if size < 1024:
            raise HTTPException(400, "文件是空的, 请重新选择")
        return await run_in_threadpool(_finish_upload, code, tmp, ext, size)
    finally:
        if os.path.exists(tmp):                        # 成功时已改名; 还在说明中断或被拒, 清掉半截文件
            os.remove(tmp)


@router.post("/uploads")
def uploads(req: LoginReq):
    _upload_guard(req.code)
    return {"ok": True, "uploads": _public_uploads(_upload_index(req.code)),
            "open": not _manifest()}


@router.post("/upload_delete")
def upload_delete(req: UploadDelReq):
    """教练删掉传错的一段: 立刻删文件和缩略图; 编号作废不复用, 免得对错人。"""
    _upload_guard(req.code)
    if _manifest():
        raise HTTPException(409, "评测片段已经整理好, 不能再改")
    d = _upload_dir(req.code)
    with _LOCK:
        doc = _upload_index(req.code)
        it = next((x for x in doc["items"] if x["label"] == req.label and not x.get("deleted")), None)
        if it is None:
            raise HTTPException(404, "没有这一段")
        for name in (it["file"], it["label"] + ".jpg"):
            fp = os.path.join(d, name)
            if os.path.isfile(fp):
                os.remove(fp)
        it["deleted"] = time.strftime("%Y-%m-%d %H:%M:%S")
        _save_upload_index(req.code, doc)
    return {"ok": True, "uploads": _public_uploads(doc)}


@router.get("/upload_thumb/{label}")
def upload_thumb(label: str, code: str):
    _upload_guard(code)
    if not re.fullmatch(r"S\d{2,4}", label):
        raise HTTPException(404, "无此缩略图")
    p = os.path.join(_upload_dir(code), label + ".jpg")
    if not os.path.isfile(p):
        raise HTTPException(404, "无此缩略图")
    return FileResponse(p, media_type="image/jpeg")
