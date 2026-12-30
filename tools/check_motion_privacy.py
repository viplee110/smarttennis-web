"""Run from repository root: PYTHONPATH=backend python tools/check_motion_privacy.py.
FastAPI routes with ephemeral credentials and synthetic arrays only. No model startup.
"""
from hashlib import sha256
import os
from pathlib import Path
import secrets
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient


def run(root):
    url = 'https://testserver'
    codes = [secrets.token_urlsafe(32) for _ in range(2)]
    keys = root / 'test.motion-auth'
    db = root / 'archive' / 'test.sqlite3'
    keys.write_text(''.join(sha256(k.encode()).hexdigest()+'\n' for k in codes))
    keys.chmod(0o600)
    os.environ.update(MOTION_LIBRARY='1', MOTION_ORIGIN=url, MOTION_AUTH_FILE=str(keys),
                      MOTION_DB=str(db), MOTION_QUOTA_MIB='2')
    import app
    import motion_capture as cap

    client = TestClient(app.app, base_url=url)
    api = app._archive
    api.store.min_free = 0  # tiny test db, not an application setting
    proof, token = secrets.token_hex(32), secrets.token_hex(16)
    session = {'swings': [{}]}
    api.arm(session, proof)
    app.SESSIONS[token] = session

    def post(op, status=200, who=0, origin=url, secret=proof, **payload):
        headers = {'Origin':origin, 'X-Motion-Proof':secret}
        if who is not None:
            headers['Authorization'] = 'Bearer '+codes[who]
        r = client.post('/api/motion/'+op, headers=headers, json=payload)
        assert r.status_code == status, (op, status, r.status_code)
        assert 'no-store' in r.headers['cache-control']
        return r.json()

    assert post('list')['records'] == []
    post('list', 401, who=None)
    post('list', 403, origin='https://other.invalid')
    post('save', 403, token=token, expected=0, consent=False)
    post('save', 403, token=token, expected=0, consent=True, secret='')
    post('save', 422, token=token, expected=0, consent=True, owner=1)
    assert not db.exists()
    base = dict(frame_count=1, times=[0], frames=[dict(img=None, world=None)])
    scores = [dict(shot=0, hand='R', action=cap.action('unknown','R'), contact=0)]
    with patch.object(cap,'make_base',return_value=base), patch.object(cap,'snapshot_scores',return_value=scores):
        meta = post('save', token=token, expected=0, consent=True)['meta']
        assert meta['version']==1 and not meta['training']
        again = post('save', 409, token=token, expected=0, consent=True)
        assert again['meta']==meta
        post('save', 403, who=1, token=token, expected=1, consent=True)
        api.track(session['_motion'], {'points':[]}, 'track', 0, 0, 0)
        second = post('save', token=token, expected=1, consent=True, training=True)['meta']
        assert second['version']==2 and second['training']

    uid = meta['id']
    assert post('list', who=1)['records']==[]
    post('load',404,who=1,id=uid)
    post('delete',404,who=1,id=uid,expected=2)
    post('revoke',404,who=1,id=uid)
    post('label',404,who=1,id=uid,expected=2,shot=0,label='forehand')
    post('label',409,id=uid,expected=1,shot=0,label='forehand')
    post('label',422,id=uid,expected=2,shot=0,label='arbitrary')
    post('label',id=uid,expected=2,shot=0,label='two_hand_backhand')
    assert post('load',id=uid,version=1)['scores']==scores
    latest = post('load',id=uid)
    assert latest['scores'][0]['action']['hands']==2 and latest['base']==base
    assert len(latest['rackets'])==1 and not post('load',id=uid,version=1)['rackets']
    final = post('revoke',id=uid)['meta']
    assert not final['training']
    post('delete',id=uid,expected=final['version'])
    post('load',404,id=uid,version=1)
    post('save',404,token=token,expected=0,consent=True)
    assert post('list')['records']==[]
    client.close()
    print('PASS: explicit consent, retry, ownership, labels, training, history and deletion')


if __name__ == '__main__':
    with TemporaryDirectory(dir='/tmp') as private:
        run(Path(private))
