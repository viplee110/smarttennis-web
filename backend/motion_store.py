"""Local motion archive. Only the server can provide the owner digest and snapshots.

Use one dedicated private directory, a local filesystem and the SQLite backup
API. No session, caller-supplied metadata, filename or media belongs here.
The score/pose adapters are responsible for allow-listing fields. Training
eligibility always comes from the *current* head, never a historical revision.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import stat
import tempfile
import time
import zlib


SCHEMA = 1
APP_ID = 0x534D5431  # SMT1
MIB = 1024 ** 2
MAX_RAW = 64 * MIB  # maximum inflated size of a single replay
MAX_CHUNKS = 256
_CONSENT = "motion-v1"
_SCHEMA = (
    """CREATE TABLE heads (
        uid TEXT PRIMARY KEY, owner TEXT NOT NULL, version INTEGER NOT NULL,
        created INTEGER NOT NULL, updated INTEGER NOT NULL, bytes INTEGER NOT NULL,
        consent TEXT NOT NULL, training INTEGER NOT NULL CHECK(training IN (0,1)),
        training_since INTEGER
    )""",
    "CREATE INDEX owner_date ON heads(owner,updated DESC)",
    """CREATE TABLE blobs (
        uid TEXT REFERENCES heads(uid) ON DELETE CASCADE,
        digest TEXT NOT NULL, raw_size INTEGER NOT NULL, data BLOB NOT NULL,
        PRIMARY KEY(uid,digest)
    ) WITHOUT ROWID""",
    """CREATE TABLE revisions (
        uid TEXT REFERENCES heads(uid) ON DELETE CASCADE, version INTEGER NOT NULL,
        saved INTEGER NOT NULL, manifest BLOB NOT NULL, digest TEXT NOT NULL,
        PRIMARY KEY(uid,version)
    ) WITHOUT ROWID""",
    *(f"""CREATE TRIGGER freeze_{name} BEFORE UPDATE ON {name}
          BEGIN SELECT RAISE(ABORT,'immutable'); END""" for name in ("blobs", "revisions")),
)


class StoreError(Exception):
    def __init__(self, status, message):
        self.status = status
        super().__init__(message)


def _owner(owner):
    if not isinstance(owner, str) or not re.fullmatch("[a-f0-9]{64}", owner):
        raise StoreError(403, "无效的档案授权")


def _id(uid):
    if not isinstance(uid, str) or not re.fullmatch("[a-f0-9]{32}", uid):
        raise StoreError(404, "未找到此档案")


def _version(v, minimum=1):
    if type(v) is not int or not minimum <= v < 2**63:
        raise StoreError(400, "版本号无效")


def _private(path: Path, directory=False):
    info = path.lstat()
    ok = stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode) and info.st_nlink == 1
    if not ok or info.st_uid != os.geteuid() or info.st_mode & 0o077:
        raise StoreError(503, "请配置专用私有档案目录和文件权限")


def _reserve(folder: Path, reserve, incoming):
    if shutil.disk_usage(folder).free < reserve + incoming:
        raise StoreError(507, "档案剩余空间不足，已保留运行空间")


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def _encode(value):
    try:
        return json.dumps(value, allow_nan=False, sort_keys=True, ensure_ascii=False,
                          separators=(",", ":")).encode()
    except (ValueError, TypeError, RecursionError):
        raise StoreError(422, "档案数据无法序列化") from None


def _pack(value):
    raw = _encode(value)
    if len(raw) > MAX_RAW:
        raise StoreError(413, "档案数据过大")
    # Defense in depth. Do not accept full /analyze or /recompute responses.
    if (b'data:image/' in raw or b'data:video/' in raw or
        re.search(rb'"(?:token|session_token|video|video_path|filename|original_name|'
                  rb'user_id|email|phone|username|thumb|thumbs|filmstrip|user_contact|'
                  rb'shadow_overlay|scrub_user|scrub_djoko|screenshot)":', raw, re.I)):
        raise StoreError(422, "档案包含未经允许的数据")
    return _hash(raw), (len(raw), zlib.compress(raw, level=4))


def _corrupt():
    raise StoreError(500, "档案完整性校验失败")


def _unpack(digest, row):
    try:
        decoder = zlib.decompressobj()
        raw = decoder.decompress(row["data"], row["raw_size"] + 1)
        if (not decoder.eof or decoder.unused_data or len(raw) != row["raw_size"]
                or _hash(raw) != digest):
            _corrupt()
        return json.loads(raw)
    except (zlib.error, ValueError, RecursionError):
        _corrupt()


def _meta(row):
    return {"id": row["uid"], "version": row["version"], "created": row["created"],
            "updated": row["updated"], "bytes": row["bytes"], "training": bool(row["training"]),
            "training_since": row["training_since"], "consent": row["consent"]}


def _head(db, owner, uid, expected=None):
    h = db.execute("SELECT * FROM heads WHERE uid=? AND owner=?", (uid, owner)).fetchone()
    if h is None:
        raise StoreError(404, "未找到此档案")
    if expected is not None and h["version"] != expected:
        raise StoreError(409, "版本已变更，请刷新档案后重试")
    return h


def _revision(db, uid, version):
    r = db.execute("SELECT * FROM revisions WHERE uid=? AND version=?", (uid, version)).fetchone()
    if r is None:
        raise StoreError(404, "未找到此版本")
    if _hash(r["manifest"]) != r["digest"]:
        _corrupt()
    m = json.loads(r["manifest"])
    if m["schema"] != SCHEMA or m["codec"] != "zlib-json":
        raise StoreError(409, "不支持的档案版本")
    return m, r["saved"]


def _digests(m):
    return (m["base"], m["scores"], *m["rackets"])


def _commit(db, h, m, training, added):
    now = int(time.time())
    version = h["version"] + 1
    raw = _encode(m)
    db.execute("INSERT INTO revisions VALUES(?,?,?,?,?)",
               (h["uid"], version, now, raw, _hash(raw)))
    since = (h["training_since"] or now) if training else None
    db.execute("""UPDATE heads SET version=?, updated=?, bytes=bytes+?, training=?,
                  training_since=? WHERE uid=?""",
               (version, now, added + len(raw), int(training), since, h["uid"]))
    return _meta(_head(db, h["owner"], h["uid"]))


class Store:
    """Each operation uses a short-lived connection. Creating the object writes nothing."""

    def __init__(self, db_path, min_free_bytes=4096*MIB, quota_bytes=2048*MIB):
        self.path = Path(db_path).absolute()
        self.min_free = max(0, int(min_free_bytes))
        self.quota = max(0, int(quota_bytes))

    @contextmanager
    def _db(self, *, create=False, write=False, snapshot=False):
        path = self.path
        db = None
        try:
            if create:
                path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            if not create and not path.exists():
                raise StoreError(404, "未找到此档案")
            _private(path.parent, True)
            if create and not path.exists():
                _reserve(path.parent, self.min_free, MIB)
                try:
                    os.close(os.open(path, os.O_WRONLY | os.O_EXCL | os.O_CREAT, 0o600))
                except FileExistsError:
                    pass
            _private(path)
            db = sqlite3.connect(path.as_uri() + "?mode=rw", uri=True,
                                 timeout=3, isolation_level=None)
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("PRAGMA secure_delete=ON")
            db.execute("PRAGMA synchronous=FULL")
            db.execute("PRAGMA temp_store=MEMORY")
            if not snapshot:
                db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            identity = db.execute("PRAGMA application_id").fetchone()[0]
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if create and identity == version == 0 and not db.execute(
                    "SELECT 1 FROM sqlite_master LIMIT 1").fetchone():
                for ddl in _SCHEMA:
                    db.execute(ddl)
                db.execute(f"PRAGMA application_id={APP_ID}")
                db.execute(f"PRAGMA user_version={SCHEMA}")
            elif (identity, version) != (APP_ID, SCHEMA):
                raise StoreError(503, "数据库类型或版本不匹配")
            yield db
            db.commit()
        except (sqlite3.Error, OSError) as e:
            if getattr(e, "sqlite_errorcode", None) == sqlite3.SQLITE_FULL or getattr(e, "errno", None) == 28:
                raise StoreError(507, "档案写入空间不足") from None
            raise StoreError(503, "档案暂不可用，请稍后重试") from None
        finally:
            if db is not None:
                db.close()  # rolls back an uncommitted transaction

    def save(self, owner, uid, expected, base, scores, rackets, *, consent=False, training=False):
        """Compare-and-swap. Only changes create revisions. Reusing a stale version fails."""
        if consent is not True or type(training) is not bool:
            raise StoreError(403, "需要明确的保存授权")
        _owner(owner)
        _id(uid)
        _version(expected, 0)
        if ((expected == 0 and (base is None or scores is None))
                or (base is not None and not isinstance(base, dict))
                or (scores is not None and (not isinstance(scores, list)
                    or not all(isinstance(s, dict) for s in scores)))
                or not isinstance(rackets, list) or len(rackets) > MAX_CHUNKS
                or not all(isinstance(s, dict) for s in rackets)):
            raise StoreError(422, "档案结构无效")
        payloads = {}

        def add(value):
            digest, blob = _pack(value)
            payloads[digest] = blob
            return digest

        pose = add(base) if base is not None else None
        grades = add(scores) if scores is not None else None
        tracks = [add(chunk) for chunk in rackets]
        if sum(raw for raw, _ in payloads.values()) > MAX_RAW:
            raise StoreError(413, "档案数据过大")
        if not expected and sum(len(p) for _, p in payloads.values()) > self.quota:
            raise StoreError(507, "档案容量达到上限")
        with self._db(write=True, create=not expected) as db:
            if not expected:
                if db.execute("SELECT 1 FROM heads WHERE uid=?", (uid,)).fetchone():
                    _head(db, owner, uid, 0)  # 404 for foreign, 409 for stale
                now = int(time.time())
                db.execute("INSERT INTO heads VALUES(?,?,?,?,?,?,?,?,?)",
                           (uid, owner, 0, now, now, 0, _CONSENT, 0, None))
            h = _head(db, owner, uid, expected)
            old = _revision(db, uid, expected)[0] if expected else {"rackets": []}
            if expected and pose and pose != old["base"]:
                raise StoreError(409, "原始动作数据不可替换")
            m = dict(schema=SCHEMA, codec="zlib-json", base=pose or old["base"],
                     scores=grades or old["scores"],
                     rackets=list(dict.fromkeys(old["rackets"] + tracks)))
            if len(m["rackets"]) > MAX_CHUNKS:
                raise StoreError(413, "球拍片段数量达到上限")
            if old == m and h["training"] == training:
                return _meta(h)
            known = dict(db.execute("SELECT digest,raw_size FROM blobs WHERE uid=?", (uid,)))
            add_size = sum(len(p) for k, (_, p) in payloads.items() if k not in known)
            raw_size = sum(known[k] if k in known else payloads[k][0] for k in _digests(m))
            if raw_size > MAX_RAW:
                raise StoreError(413, "档案数据过大")
            used = db.execute("SELECT COALESCE(sum(bytes),0) FROM heads").fetchone()[0]
            if used + add_size + len(_encode(m)) > self.quota:
                raise StoreError(507, "档案容量达到上限")
            _reserve(self.path.parent, self.min_free, 2 * add_size + MIB)
            for k, (n, p) in payloads.items():
                if k not in known:
                    db.execute("INSERT INTO blobs VALUES(?,?,?,?)", (uid, k, n, p))
            return _commit(db, h, m, training, add_size)

    def list(self, owner):
        _owner(owner)
        if not self.path.exists():
            return []
        with self._db() as db:
            return [_meta(h) for h in db.execute(
                "SELECT * FROM heads WHERE owner=? ORDER BY updated DESC,uid", (owner,))]

    def load(self, owner, uid, version=None):
        _owner(owner)
        _id(uid)
        if version is not None:
            _version(version)
        with self._db() as db:
            h = _head(db, owner, uid)
            version = version or h["version"]
            m, saved = _revision(db, uid, version)
            rows = {}
            size = 0
            for k in _digests(m):
                row = db.execute("SELECT raw_size,data FROM blobs WHERE uid=? AND digest=?",
                                 (uid, k)).fetchone()
                if row is None or not 0 <= row["raw_size"] <= MAX_RAW - size:
                    _corrupt()
                size += row["raw_size"]
                rows[k] = row
            meta = dict(_meta(h), version=version, latest=h["version"], saved=saved)
        # Release the SQLite read lock before decompressing arrays.
        values = {k: _unpack(k, row) for k, row in rows.items()}
        return dict(meta=meta, base=values[m["base"]], scores=values[m["scores"]],
                    rackets=[values[k] for k in m["rackets"]])

    def delete(self, owner, uid, expected):
        _owner(owner)
        _id(uid)
        _version(expected)
        with self._db(write=True) as db:
            _head(db, owner, uid, expected)
            db.execute("DELETE FROM heads WHERE uid=? AND owner=?", (uid, owner))

    def revoke(self, owner, uid):
        _owner(owner)
        _id(uid)
        with self._db(write=True) as db:
            h = _head(db, owner, uid)
            if not h["training"]:
                return _meta(h)
            m, _ = _revision(db, uid, h["version"])
            return _commit(db, h, m, False, 0)

    def purge(self, before, *, dry_run=False):
        """Operator-only expiry cutoff in Unix seconds, based on last revision."""
        if type(before) is not int or not 0 < before < 2**63:
            raise StoreError(400, "清理时间无效")
        with self._db(write=not dry_run) as db:
            n = db.execute("SELECT count(*) FROM heads WHERE updated < ?", (before,)).fetchone()[0]
            if not dry_run:
                db.execute("DELETE FROM heads WHERE updated < ?", (before,))
            return n

    def backup(self, dest):
        """Local administrator snapshot. Publish only a checked file, never overwrite."""
        dest = Path(dest).absolute()
        with self._db(snapshot=True) as db:
            dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            _private(dest.parent, True)
            if dest.exists():
                raise StoreError(409, "备份文件已存在")
            _reserve(dest.parent, self.min_free, self.path.stat().st_size + MIB)
            fd, tmp = tempfile.mkstemp(prefix=".snapshot-", dir=dest.parent)
            os.close(fd)
            try:
                out = sqlite3.connect(tmp)
                try:
                    db.backup(out, pages=256, sleep=.05)
                    if (out.execute("PRAGMA integrity_check").fetchone()[0] != "ok"
                            or out.execute("PRAGMA foreign_key_check").fetchone()):
                        _corrupt()
                finally:
                    out.close()
                os.link(tmp, dest)
            finally:
                os.unlink(tmp)


def main():
    parser = argparse.ArgumentParser(description="本机动作档案维护")
    parser.add_argument("db_path")
    cmd = parser.add_subparsers(dest="command", required=True)
    cmd.add_parser("backup").add_argument("dest")
    expire = cmd.add_parser("purge")
    expire.add_argument("--before", type=int, required=True)
    expire.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    store = Store(args.db_path)
    if args.command == "backup":
        store.backup(args.dest)
        print("备份及 SQLite 完整性校验完成")
    else:
        if args.apply and args.before > int(time.time()):
            parser.error("截止时间不能在未来")
        print("已删除" if args.apply else "预计清理", store.purge(args.before, dry_run=not args.apply))


if __name__ == "__main__":
    main()
