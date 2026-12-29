"""View-independent *candidate* from image-plane ball direction changes and athlete proximity.
No reconstruction of physical speed. Bounce far from hitting wrist should not qualify.
No manually supplied contact frames are used by detect()."""
import json,numpy as np
from pathlib import Path
def detect(pose,points,width,height,hand='R'):
 fps=pose['fps'];wrist=16 if hand=='R' else 15
 pts={int(p['frame']):np.array([p['x'],p['y']],float) for p in points if np.isfinite([p['x'],p['y']]).all()}
 frames=pose['frames'];N=len(frames);candidates=[]
 def vel(ids):
  if len(ids)<3:return None
  t=np.array(ids,float);X=np.column_stack([np.ones(len(ids)),t-t.mean()])
  xy=np.array([pts[i] for i in ids]);coef=np.linalg.lstsq(X,xy,rcond=None)[0]
  rms=np.sqrt(np.mean(np.sum((xy-X@coef)**2,axis=1)))
  return coef[1],rms
 for c in range(4,N-4):
  a=frames[c].get('img')
  if not a:continue
  a=np.array(a)
  if a[wrist,3]<.35:continue
  core=a[[11,12,23,24],:2]*[width,height]
  torso=np.linalg.norm(core[:2].mean(0)-core[2:].mean(0))
  if torso<10:continue
  pre=vel([i for i in range(c-5,c) if i in pts]);post=vel([i for i in range(c+1,c+6) if i in pts])
  if pre is None or post is None:continue
  u,e1=pre;v,e2=post
  if min(np.linalg.norm(u),np.linalg.norm(v))<1.3:continue
  turn=1-np.dot(u,v)/(np.linalg.norm(u)*np.linalg.norm(v)+1e-9)
  # With perspective, bounce and hit can both change direction. Use position near the player,
  # excluding a remote bounce. Wrist is only an approximate proximity gate, not racket head.
  near=min([np.linalg.norm(pts[i]-a[wrist,:2]*[width,height])/torso for i in range(c-2,c+3) if i in pts] or [99])
  if near>1.6 or turn<.6:continue
  ratio=max(np.linalg.norm(v),np.linalg.norm(u))/min(np.linalg.norm(v),np.linalg.norm(u))
  score=turn*np.exp(-.8*near)*(1+.1*np.log(ratio))/(1+.1*(e1+e2))
  candidates.append({'frame':c,'score':float(score),'turn':float(turn),'wrist_proximity_torso':float(near),'fit_pre_rms':float(e1),'fit_post_rms':float(e2)})
 if not candidates:return {'state':'not_supported','window':None,'candidates':[]}
 candidates.sort(key=lambda p:p['score'],reverse=True);best=candidates[0]
 return {'state':'candidate_needs_visual_confirmation','window':[max(0,best['frame']-1),min(N-1,best['frame']+1)],'best':best,'candidates':candidates[:10],'note':'Ball image-plane direction change near wrist; physical contact not guaranteed.'}
if __name__=='__main__':
 p=Path('side-test');a=json.load(open(p/'ICS01_crop_pose.json'));b=json.load(open(p/'ball/ICS01_ball_reviewed.json'));r=detect(a,b['points'],b['width'],b['height']);print(json.dumps(r,indent=2));json.dump(r,open(p/'view-batch'/'ICS01_contact_candidate.json','w'),indent=2)
