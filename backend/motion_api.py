"""Optional, owner-scoped motion library. No route registration unless explicitly configured."""
from __future__ import annotations
import asyncio
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import secrets
import stat
from urllib.parse import urlsplit
from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.concurrency import run_in_threadpool
import motion_capture as cap
from motion_store import Store, StoreError, MIB

SAFE = {"Cache-Control":"no-store, private","X-Content-Type-Options":"nosniff"}
HEX = re.compile(r"[a-f0-9]{64}")
def sha(s):
    return hashlib.sha256(s.encode("ascii")).hexdigest()

def credentials(path):
    f=path.lstat()
    if not stat.S_ISREG(f.st_mode) or f.st_mode & 0o077 or f.st_size>131072:
        raise ValueError("private motion credential list required")
    xs=path.read_text(encoding="ascii").splitlines()
    if not xs or any(not HEX.fullmatch(x) for x in xs):
        raise ValueError("invalid motion credential list")
    return set(xs)

class Library:
    def __init__(self,api):
        self.api=api
        self.active=False
        self.busy=asyncio.Lock()
        if os.getenv("MOTION_LIBRARY")!="1":
            return
        self.origin=os.environ["MOTION_ORIGIN"]
        u=urlsplit(self.origin)
        if not u.hostname or u.username is not None or self.origin!="https://"+u.netloc:
            raise ValueError("set MOTION_ORIGIN to the exact trusted HTTPS origin")
        self.keys=Path(os.environ["MOTION_AUTH_FILE"])
        db=Path(os.environ["MOTION_DB"])
        repo=Path(api.BASE).resolve().parent
        if any(not p.is_absolute() or p.resolve().is_relative_to(repo) or p.is_symlink() for p in [db,self.keys]):
            raise ValueError("private paths must be absolute and outside the application")
        if self.keys.resolve()==db.resolve():
            raise ValueError("credential file must be separate")
        credentials(self.keys)
        self.store=Store(db,quota_bytes=int(os.getenv("MOTION_QUOTA_MIB","1024"))*MIB)
        self.active=True
        api.app.add_api_route("/api/motion/{op}",self.dispatch,methods=["POST"],include_in_schema=False)

    def arm(self,sess,proof):
        # Temporary binding only after successful analysis. No database I/O.
        if self.active and isinstance(proof,str) and HEX.fullmatch(proof):
            sess["_motion"]=dict(proof=sha(proof),uid=secrets.token_hex(16),details={},chunks={},inflight=0,
                                 saving=False,owner=None,version=0)

    def check(self,sess,proof):
        m=sess.get("_motion")
        if m:
            if not isinstance(proof,str) or not HEX.fullmatch(proof) or not hmac.compare_digest(m["proof"],sha(proof)):
                raise HTTPException(403,"请在分析原页面操作")
            if m["saving"]:
                raise HTTPException(409,"正在保存动作，请稍后再试")
        return m

    def remember(self,sess,d,shot,seg,manual_slot=-1):
        m=sess.get("_motion")
        if not m:return
        lo,hi=seg or (0,len(sess["landmarks"]["frames"])-1)
        if shot<0 and isinstance(manual_slot,int) and manual_slot>=len(sess["swings"]):
            # The slot never enters the scoring, segmentation or contact path.
            shot=manual_slot
        if shot<0:
            # The legacy UI uses unindexed calls for additional manual strokes.
            manual=m.setdefault("manual",{})
            if (lo,hi) not in manual:
                manual[(lo,hi)]=len(sess["swings"])+len(manual)
            shot=manual[(lo,hi)]
        if shot>=self.api.MAX_SWINGS*2:
            m["too_many"]=True
            return
        m["details"][shot]=cap.capture_detail(d,shot,lo,hi)

    def track(self,m,result,mode,shot,lo,hi):
        if m is None:return
        chunk=cap.scan_chunk(result,mode,shot,lo,hi)
        key=cap.digest(chunk)
        if key not in m["chunks"] and len(m["chunks"])>=256:
            m["too_many"]=True
            return
        m["chunks"][key]=chunk

    def auth(self,r):
        # Never trust X-User, query strings, a coach code, or a client-supplied owner.
        if (r.url.scheme!="https" or r.headers.get("origin")!=self.origin or
                r.headers.get("host")!=urlsplit(self.origin).netloc):
            raise StoreError(403,"请通过指定的 HTTPS 页面访问")
        a=r.headers.get("authorization","")
        if not re.fullmatch(r"Bearer [a-zA-Z0-9_-]{43}",a):
            raise StoreError(401,"需要本人档案访问码")
        k=a[7:]
        if sha(k) not in credentials(self.keys):
            raise StoreError(401,"无效的档案访问码")
        return sha("motion-owner-v1:"+k)

    def save(self,owner,sess,m,expected,training):
        api=self.api
        if m["owner"] and owner!=m["owner"]:
            raise StoreError(403,"当前分析已绑定其他档案")
        if m.get("too_many"):
            raise StoreError(413,"扫描或片段过多，未保存不完整档案")
        uid=m["uid"]
        if expected==0 and m["version"]:
            raise StoreError(409,"已有保存版本，请刷新档案列表")
        previous=[]
        if expected:
            stored=self.store.load(owner,uid)
            if stored["meta"]["version"]!=expected:
                raise StoreError(409,"版本已更新，请刷新档案列表")
            previous=stored["scores"]
            del stored
        b=None if expected else cap.make_base(sess,api)
        # Other requests for this session cannot mutate it while 'saving' is set.
        scores=cap.snapshot_scores(api,sess,m["details"],previous)
        meta=self.store.save(owner,uid,expected,b,scores,list(m["chunks"].values()),
                             consent=True,training=training)
        m.update(version=meta["version"],owner=owner)
        m["chunks"].clear()
        return dict(meta=meta)

    def action(self,op,owner,b):
        db=self.store
        if op=="list":return dict(records=db.list(owner))
        uid=b["id"]
        if op=="load":return db.load(owner,uid,b.get("version"))
        if op=="delete":
            db.delete(owner,uid,b["expected"])
            return dict(ok=True)
        if op=="revoke":
            return dict(ok=True,meta=db.revoke(owner,uid))
        if op=="label":
            if (type(b["expected"]) is not int or type(b["shot"]) is not int or
                    not isinstance(b["label"],str) or b["label"] not in cap.ACTION_TYPES):
                raise StoreError(422,"动作标签无效")
            d=db.load(owner,uid)
            if d["meta"]["version"]!=b["expected"]:
                raise StoreError(409,"只可更正最新版本")
            row=next((x for x in d["scores"] if x["shot"]==b["shot"]),None)
            if row is None:raise StoreError(404,"未找到该拍")
            row["action"]=cap.action(b["label"],row["hand"],"user")
            return dict(meta=db.save(owner,uid,b["expected"],None,d["scores"],[],
                         consent=True,training=d["meta"]["training"]))
        raise StoreError(404,"不支持此操作")

    async def run(self,op,r):
        owner=self.auth(r)
        if r.headers.get("content-type","").split(";")[0]!="application/json":
            raise StoreError(415,"需要 JSON 请求")
        buf=bytearray()
        async for p in r.stream():
            if len(buf)+len(p)>2048:raise StoreError(413,"请求过大")
            buf.extend(p)
        try:b=json.loads(buf)
        except (ValueError,RecursionError):raise StoreError(422,"请求格式错误") from None
        fields={"save":{"token","expected","consent","training"},"list":set(),"load":{"id","version"},
                "delete":{"id","expected"},"revoke":{"id"},"label":{"id","expected","shot","label"}}
        if op not in fields or type(b) is not dict or set(b)-fields[op] or (fields[op]-{"version","training"})-set(b):
            raise StoreError(422,"档案参数无效")
        if self.busy.locked():raise StoreError(409,"档案正在处理，请稍后重试")
        async with self.busy:
            if op=="save":
                if b["consent"] is not True or type(b.get("training",False)) is not bool:
                    raise StoreError(403,"每次保存均需明确同意")
                if type(b["expected"]) is not int or b["expected"]<0 or type(b["token"]) is not str:
                    raise StoreError(422,"无效的版本或分析记录")
                sess=self.api.SESSIONS.get(b["token"])
                if not sess or not sess.get("_motion"):
                    raise StoreError(404,"无可保存的本页分析，请重新上传")
                m=self.check(sess,r.headers.get("x-motion-proof"))
                if m["inflight"]:raise StoreError(409,"请等待扫描完成")
                if not b["expected"] and m["version"] and m["owner"]==owner:
                    # Recover the binding after a lost acknowledgement, without writing.
                    records=await run_in_threadpool(self.store.list,owner)
                    meta=next((x for x in records if x["id"]==m["uid"]),None)
                    if not meta:raise StoreError(404,"这次档案已删除")
                    return JSONResponse({"detail":"已保存，请核对后再提交","meta":meta},status_code=409,headers=SAFE)
                m["saving"]=True
                try:
                    data=await run_in_threadpool(self.save,owner,sess,m,b["expected"],b.get("training",False))
                finally:
                    m["saving"]=False
            else:
                data=await run_in_threadpool(self.action,op,owner,b)
            # Serialize larger histories off the event loop.
            return await run_in_threadpool(JSONResponse,data,headers=SAFE)

    async def dispatch(self,op:str,request:Request):
        try:
            return await self.run(op,request)
        except StoreError as exc:
            return JSONResponse({"detail":str(exc)},status_code=exc.status,headers=SAFE)
        except HTTPException as exc:
            return JSONResponse({"detail":exc.detail},status_code=exc.status_code,headers=SAFE)
        except Exception:
            # Never echo body, credentials, paths, or detector internals to the browser.
            return JSONResponse({"detail":"档案处理失败，原分析未被更改。"},status_code=503,headers=SAFE)
