"""Regression for confidence and presentation semantics; no private test footage."""
from shot_evidence import contact_evidence_matches
from score_gate import assess
from view_eligibility import assessment
from pathlib import Path
import json
assert contact_evidence_matches({'state':'supported_candidate','window':[95,97]},96)
assert contact_evidence_matches({'state':'user_selected','auto_state':'supported_candidate','window':[95,97]},95)
assert not contact_evidence_matches({'state':'user_selected','auto_state':'supported_candidate','window':[95,97]},103)
assert not contact_evidence_matches({'state':'user_selected','auto_state':'candidate_needs_visual_confirmation','window':[95,97]},96)
assert not contact_evidence_matches({'state':'user_selected','window':[95,97]},96)
def fvis(joints):
    pts=[[.3,.5,0,.01] for _ in range(33)]
    for j in joints:pts[j][3]=.99
    return {'img':pts}
for hand,joints in [('R',[12,14,16]),('L',[11,13,15])]:
    d=assessment({'frames':[fvis(joints)]*10},'side_hitting_arm',hand=hand)
    assert next(m for m in d['metrics'] if m['metric']=='手腕轨迹（图像平面）')['coverage']==1
ref=json.loads((Path(__file__).parent/'reference'/'djokovic_forehand.json').read_text())
vals={k:v['median'] for k,v in ref['metrics_band'].items()};vals['seq_lead']=.018
v=[{'metrics':dict(vals),'loading_frames':12,'coverage':{k:1 for k in vals}} for _ in range(3)]
res=assess(v,ref,'side');m=next(x for x in res['metrics'] if x['key']=='seq_lead')
assert 'below_one_frame_resolution' in m['reason'] and m['score_reference_median'] is None
assert m['score_sensitivity_range'] is None and res['overall_reference_median'] is None
print('PASS evidence window, handedness, subframe lead guard')
