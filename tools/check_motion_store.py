"""Synthetic store controls. Run with PYTHONPATH=backend python tools/check_motion_store.py."""
import json
from pathlib import Path
import tempfile
import time
import concurrent.futures
import sqlite3
import threading
import unittest
import uuid
import zlib
from unittest import mock

from motion_store import Store, StoreError


class Archives(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name, "private", "mov.sqlite")
        self.store = Store(self.path, min_free_bytes=0)
        self.owner = '8' * 64
        self.other = '9' * 64
        self.uid = uuid.uuid4().hex
        self.base = dict(schema=1, times=[0, .0166833], fps=59.94, frames=[
            dict(img=[[i/33, j/35, i/497.6, .957831] for i in range(33)],
                 world=[[i/37, -.31, j/7] for i in range(33)]) for j in range(2)])
        self.scores = [dict(contact=1, metrics={"seq_lead": .055},
                            confidence="medium", strict=66, total25=21, scores=[5,4,5,4,3])]
        self.racket = dict(frame=1, source='estimate', anchors=[0,2], point=[33.543,4.897])

    def create(self, **kw):
        return self.store.save(self.owner, self.uid, 0, self.base, self.scores, [],
                               consent=True, **kw)

    def add(self, version, tracks=None, scores=None, training=False):
        return self.store.save(self.owner, self.uid, version, None, scores, tracks or [],
                               consent=True, training=training)

    def read(self, version=None):
        return self.store.load(self.owner, self.uid, version)

    def fail_code(self, code, fn, *args, **kw):
        with self.assertRaises(StoreError) as caught:
            fn(*args, **kw)
        self.assertEqual(caught.exception.status, code)

    def sql(self, q):
        db = sqlite3.connect(self.path)
        try:
            with db:
                return db.execute(q).fetchall()
        finally:
            db.close()

    def counts(self):
        return [self.sql("SELECT COUNT(*) FROM "+tbl)[0][0]
                for tbl in ("heads","blobs","revisions")]

    def test_denied_writes_nothing(self):
        self.assertEqual(self.store.list(self.owner), [])
        for consent in (False, 1, "true", None):
            self.fail_code(403, self.store.save, self.owner,self.uid,0,self.base,self.scores,[],
                           consent=consent,training=True)
        self.fail_code(403, self.create, training="yes")
        self.fail_code(403, self.store.list, "visitor")
        self.fail_code(404, self.read)
        self.fail_code(404, self.add,1)
        self.assertFalse(self.path.parent.exists())

    def test_bad_fields_and_partial_states(self):
        for invalid in [{"a":{"token":"not-for-archive"}}, {"thumb":0},
                        {"s":"data:image/jpeg;base64,1"}, {"filename":"x"},
                        {"video_path":"/tmp/secret"},{"u":float('nan')},
                        {"nested":[{'user_id':7}]}, None]:
            self.fail_code(422,self.store.save,self.owner,self.uid,0,invalid,[],[],consent=True)
        self.fail_code(422,self.store.save,self.owner,self.uid,0,self.base,None,[],consent=True)
        self.fail_code(422,self.store.save,self.owner,self.uid,0,self.base,[[]],[],consent=True)
        self.assertFalse(self.path.parent.exists())

    def test_round_trip_and_layout(self):
        m = self.create()
        self.assertEqual(m['version'], 1)
        self.assertFalse(m["training"])
        self.assertIsNone(m["training_since"])
        self.assertEqual(m, self.store.list(self.owner)[0])
        self.assertNotIn("owner", m)
        self.assertEqual(self.read()['base'], self.base)
        self.assertEqual(self.read()['scores'], self.scores)
        self.assertEqual(Store(self.path).load(self.owner,self.uid,1)['base'], self.base)
        self.assertEqual(self.counts(), [1,2,1])
        self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)
        self.assertEqual(self.path.parent.stat().st_mode & 0o777, 0o700)
        blobs=self.sql("SELECT data FROM blobs")
        self.assertIn(self.base,[json.loads(zlib.decompress(z)) for z, in blobs])
        self.assertEqual(m["bytes"],sum(len(z) for z, in blobs)+self.sql(
            "SELECT length(manifest) FROM revisions")[0][0])

    def test_owner_isolation(self):
        self.create(training=True)
        self.assertEqual(self.store.list(self.other), [])
        self.fail_code(404,self.store.load,self.other,self.uid)
        self.fail_code(404,self.store.delete,self.other,self.uid,1)
        self.fail_code(404,self.store.revoke,self.other,self.uid)
        for ver in [0,1]:
            self.fail_code(404,self.store.save,self.other,self.uid,ver,self.base,self.scores,[],consent=True)
        other_id=uuid.uuid4().hex
        self.store.save(self.other,other_id,0,self.base,self.scores,[],consent=True)
        self.assertEqual(len(self.store.list(self.owner)),1)
        self.assertTrue(self.read()['meta']['training'])
        self.assertEqual(self.counts(),[2,4,2])  # no cross-user deduplication
        self.store.delete(self.owner,self.uid,1)
        self.assertEqual(self.store.load(self.other,other_id)['base'],self.base)

    def test_revisions_and_cumulative_append(self):
        self.create()
        self.assertEqual(self.add(1, [self.racket,self.racket])['version'],2)
        self.assertEqual(self.read(1)['rackets'],[])
        self.assertEqual(self.read(2)['rackets'],[self.racket])
        self.assertEqual(self.add(2,[dict(reversed(list(self.racket.items())))])['version'],2)
        self.assertEqual(self.counts(),[1,3,2])
        changed=[dict(self.scores[0],total25=18,contact=0)]
        self.add(2,[{"frame":2,"source":"rim"}],changed)
        self.assertEqual(self.counts(),[1,5,3])
        self.assertEqual(self.read(2)['scores'],self.scores)
        self.assertEqual(self.read(3)['scores'],changed)
        self.assertEqual(len(self.read()['rackets']),2)
        self.assertEqual(self.read(1)['meta']['latest'],3)
        self.fail_code(409,self.store.save,self.owner,self.uid,3,{"new":True},None,[],consent=True)
        self.assertEqual(self.counts(),[1,5,3])

    def test_frozen_and_integrity(self):
        self.create()
        for q in ["UPDATE blobs SET data=X'00'", "UPDATE revisions SET saved=1"]:
            with self.assertRaises(sqlite3.IntegrityError):
                self.sql(q)
        self.sql("DROP TRIGGER freeze_blobs")
        self.sql("UPDATE blobs SET data=X'00'")
        self.fail_code(500,self.read)

    def test_atomic_failure(self):
        self.create()
        self.sql("""CREATE TRIGGER fail_next BEFORE INSERT ON revisions
                 BEGIN SELECT RAISE(ABORT,'test'); END""")
        self.fail_code(503,self.add,1,[self.racket])
        self.assertEqual(self.counts(),[1,2,1])
        self.assertEqual(self.read()['rackets'],[])
        self.assertEqual(self.read()['meta']['version'],1)

    def test_revoke_and_disable(self):
        self.create(training=True)
        self.assertTrue(self.read()['meta']['training'])
        self.assertIsNotNone(self.read()['meta']['training_since'])
        q=Store(self.path,min_free_bytes=2**60,quota_bytes=1)
        m=q.revoke(self.owner,self.uid)
        self.assertEqual(m['version'],2)
        self.assertFalse(self.read(1)['meta']['training'])
        self.assertIsNone(m['training_since'])
        self.assertEqual(m,self.store.revoke(self.owner,self.uid))
        self.fail_code(409,self.add,1,training=True)
        self.assertFalse(self.store.list(self.owner)[0]['training'])
        self.assertTrue(self.add(2,training=True)['training'])
        self.assertFalse(self.add(3,training=False)['training'])

    def test_stale_and_delete(self):
        self.create()
        self.fail_code(409,self.create)
        self.fail_code(404,self.read,2)
        self.fail_code(400,self.read,0)
        self.fail_code(400,self.add,True)
        self.add(1,[self.racket])
        self.fail_code(409,self.store.delete,self.owner,self.uid,1)
        self.store.delete(self.owner,self.uid,2)
        self.assertEqual(self.counts(),[0,0,0])
        self.assertEqual(self.store.list(self.owner),[])
        self.fail_code(404,self.add,2,scores=self.scores)
        self.fail_code(404,self.read,1)

    def test_race(self):
        self.create()
        latch=threading.Barrier(2)
        def writer(n):
            latch.wait()
            try:
                return self.add(1,[dict(self.racket,frame=n)])['version']
            except StoreError as e:
                return e.status
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            self.assertEqual(sorted(pool.map(writer,[7,9])),[2,409])
        self.assertEqual(len(self.read()['rackets']),1)
        self.assertEqual(self.counts(),[1,3,2])


    def test_concurrent_create(self):
        latch=threading.Barrier(2)
        def writer(n):
            latch.wait()
            try:
                return self.create()['version']
            except StoreError as e:
                return e.status
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            self.assertEqual(sorted(pool.map(writer,[0,1])),[1,409])
        self.assertEqual(self.counts(),[1,2,1])

    def test_busy_never_mutates(self):
        self.create()
        connect=sqlite3.connect
        locker=connect(self.path)
        try:
            locker.execute("BEGIN IMMEDIATE")
            def briefly(*args,**kwargs):
                return connect(*args,**{**kwargs, "timeout":0.01})
            with mock.patch("motion_store.sqlite3.connect",side_effect=briefly):
                self.fail_code(503,self.add,1,[self.racket])
                self.assertEqual(self.read()['meta']['version'],1)
        finally:
            locker.close()
        self.assertEqual(self.counts(),[1,2,1])
        self.assertEqual(self.add(1,[self.racket])['version'],2)

    def test_damaged_backup_detected(self):
        self.create()
        backup=self.path.parent/'snapshot.sqlite'
        self.store.backup(backup)
        db=sqlite3.connect(backup)
        try:
            with db:
                db.execute("DROP TRIGGER freeze_revisions")
                db.execute("UPDATE revisions SET manifest=X'01'")
        finally:
            db.close()
        self.fail_code(500,Store(backup).load,self.owner,self.uid)
        self.assertEqual(self.read()['scores'],self.scores)

    def test_reserve_and_quota(self):
        s=Store(self.path,0,1)
        self.fail_code(507,s.save,self.owner,self.uid,0,self.base,self.scores,[],consent=True)
        self.assertFalse(self.path.exists())
        meta=self.create()
        for guarded in [Store(self.path,2**60), Store(self.path,0,meta['bytes'])]:
            self.fail_code(507,guarded.save,self.owner,self.uid,1,None,None,[self.racket],consent=True)
            self.assertEqual(guarded.list(self.owner),[meta])
        self.assertEqual(self.counts(),[1,2,1])

    def test_backup_and_purge(self):
        self.create()
        self.add(1,[self.racket])
        backup=self.path.parent/'snapshot.sqlite'
        self.store.backup(backup)
        self.fail_code(409,self.store.backup,backup)
        self.assertEqual(backup.stat().st_mode & 0o777,0o600)
        self.assertEqual(self.store.purge(1),0)
        cutoff=int(time.time())+1
        self.assertEqual(self.store.purge(cutoff,dry_run=True),1)
        snapshot=Store(backup)
        self.assertEqual(snapshot.load(self.owner,self.uid),self.read())
        self.assertEqual(self.store.purge(cutoff),1)
        self.assertEqual(self.counts(),[0,0,0])
        self.assertEqual(snapshot.load(self.owner,self.uid)['rackets'],[self.racket])

    def test_reject_unsafe_path(self):
        self.path.parent.mkdir(mode=0o700)
        self.path.parent.chmod(0o755)
        self.fail_code(503,self.create)
        self.assertFalse(self.path.exists())
        self.path.parent.chmod(0o700)
        self.path.symlink_to('missing-db')
        self.fail_code(503,self.create)
        self.assertFalse((self.path.parent/'missing-db').exists())

    def test_existing_foreign_database(self):
        self.path.parent.mkdir(mode=0o700)
        self.sql('CREATE TABLE unrelated (x INTEGER)')
        self.path.chmod(0o600)
        self.fail_code(503,self.create)
        self.assertEqual(self.sql("SELECT name FROM sqlite_master"),[('unrelated',)])


if __name__ == "__main__":
    unittest.main(verbosity=2)
