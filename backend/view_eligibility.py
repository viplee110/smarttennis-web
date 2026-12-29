"""Local 1.0 view/evidence policy prototype. No production changes.
Camera view chosen by user or confirmed by reviewer, never guessed from pose coordinates.
Availability means supported 2-D observations, not validated view-invariant metrics."""
import json
from pathlib import Path
import numpy as np
STANDARD={'side_hitting_arm','front_oblique_45'}
HINTS={'side_hitting_arm':'持拍手一侧的侧面：全身、拍头及来球方向均入画',
       'front_oblique_45':'持拍侧前方约45°：全身及两脚入画'}
def coverage(frames,joints,minvis=.6):
 if not frames:return 0.
 return sum(bool(f.get('img')) and all(float(f['img'][j][3])>=minvis and 0<=f['img'][j][0]<=1 and 0<=f['img'][j][1]<=1 for j in joints) for f in frames)/len(frames)
def assessment(data,view,ball_observed=0,racket_auto=0,contact_verified=False,calibrated=False,hand="R"):
 f=data['frames'];n=len(f)
 standard=view in STANDARD
 def state(name,cv,need,measurable=True):
  return {'metric':name,'state':'available_2d' if cv>=.8 and measurable else 'needs_view_or_visibility','coverage':round(cv,2),'suggested_capture':None if cv>=.8 and measurable else HINTS[need]}
 rows=[state('全身骨架与逐帧对比',coverage(f,[11,12,23,24,25,26,27,28]),'front_oblique_45'),
       state('脚步与站姿（图像平面）',coverage(f,[23,24,25,26,27,28]),'front_oblique_45'),
       state('肩髋运动（图像平面）',coverage(f,[11,12,23,24]),'front_oblique_45'),
       state('手腕轨迹（图像平面）',coverage(f,[11,13,15] if hand=='L' else [12,14,16]),'side_hitting_arm'),
       state('网球轨迹（图像平面）',ball_observed/max(1,n),'side_hitting_arm'),
       state('拍头自动追踪',racket_auto/max(1,n),'side_hitting_arm')]
 # a high-quality image-plane observation does not authorize validated scoring on an untested viewpoint
 rows.extend([{'metric':'触球相位','state':'available_reviewed' if contact_verified else 'needs_contact_review','suggested_capture':None if contact_verified else HINTS['side_hitting_arm']},
              {'metric':'技术分数（德约参考）','state':'pending_view_validation' if standard else 'needs_standard_view_and_validation','suggested_capture':HINTS['side_hitting_arm']},
              {'metric':'物理球速 km/h','state':'calibration_review_required' if calibrated else 'needs_scale_and_flight_geometry','suggested_capture':HINTS['side_hitting_arm']+'；已知尺度和球运动平面'}])
 return {'view':view,'standard':standard,'frame_count':n,'metrics':rows,'note':'阈值是实验的可见性筛选，尚无跨机位评分标定；由用户选择或人工确认机位。'}
if __name__=='__main__':
 P=Path('side-test')
 s=json.load(open(P/'ICS01_crop_pose.json'));t=json.load(open(P/'ICT01_crop_pose.json'))
 a=assessment(s,'side_hitting_arm',102,29,True,False)
 b=assessment(t,'other_top',0,0,False,False)
 assert next(x['state'] for x in a['metrics'] if x['metric']=='网球轨迹（图像平面）')=='available_2d'
 assert next(x['state'] for x in a['metrics'] if x['metric']=='拍头自动追踪')!='available_2d'
 assert next(x['state'] for x in b['metrics'] if x['metric']=='技术分数（德约参考）')=='needs_standard_view_and_validation'
 assert next(x['state'] for x in a['metrics'] if x['metric']=='物理球速 km/h')=='needs_scale_and_flight_geometry'
 json.dump({'side':a,'top':b},open(P/'view_eligibility_results.json','w'),ensure_ascii=False,indent=2)
 print('4/4 guard assertions passed')
