"""1.0 ball-speed reference estimate for fixed side camera, not calibrated 3-D truth.
Estimate apparent local inverse scale from the ITF-style ball diameter and transverse image size.
No gap fill. Missing / poor image evidence yields no km/h."""
from pathlib import Path
import argparse,json,math
import cv2
import numpy as np
from scipy.ndimage import label
BALL_NOMINAL_M=.067
BALL_MIN_M=.0654
BALL_MAX_M=.0686
ALPHAS=(.25,.35,.45,.55)

def kmh(px_per_second,pixels_per_meter):
    if pixels_per_meter<=0:raise ValueError("positive scale needed")
    return 3.6*px_per_second/pixels_per_meter

def apparent_width(frames,i,x,y,u,alpha):
    h,w=frames[i].shape[:2];r=35;cx,cy=round(x),round(y)
    x0,x1=max(0,cx-r),min(w,cx+r+1);y0,y1=max(0,cy-r),min(h,cy+r+1)
    cur=frames[i][y0:y1,x0:x1].astype(np.float32)
    idx=[j for j in (i-4,i-3,i-2,i+2,i+3,i+4) if 0<=j<len(frames)]
    if len(idx)<4:return None
    bg=np.median(np.stack([frames[j][y0:y1,x0:x1] for j in idx]),axis=0)
    diff=np.max(np.abs(cur-bg),axis=2)
    yy,xx=np.mgrid[y0:y1,x0:x1];dx=xx-x;dy=yy-y
    along=dx*u[0]+dy*u[1];normal=-dx*u[1]+dy*u[0]
    mask=(abs(along)<=30)&(abs(normal)<=18)
    if mask.sum()<30:return None
    peak=np.percentile(diff[mask],97.5);m=(diff>max(8,alpha*peak))&mask
    ids,n=label(m,np.ones((3,3),int));best=None
    for j in range(1,n+1):
        sel=ids==j;area=int(sel.sum())
        if area<5:continue
        distance=math.hypot(float(dx[sel].mean()),float(dy[sel].mean()))
        if distance>15:continue
        d=float(np.percentile(normal[sel],97.5)-np.percentile(normal[sel],2.5)+1)
        key=distance-.03*area
        if best is None or key<best[0]:best=(key,d,distance,area)
    if not best:return None
    _,d,dist,area=best
    if not 6<=d<=25:return None
    return {'short_axis_px':d,'component_center_error_px':dist,'component_pixels':area}

def fixed_camera_check(a,b):
    a=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY);b=cv2.cvtColor(b,cv2.COLOR_BGR2GRAY)
    h,w=a.shape;mask=np.zeros_like(a);mask[:h//5,:]=255;mask[:,:w//7]=255;mask[:,w-w//7:]=255
    p=cv2.goodFeaturesToTrack(a,maxCorners=140,qualityLevel=.015,minDistance=12,mask=mask)
    if p is None or len(p)<20:return {'ok':False,'n':0}
    q,st,_=cv2.calcOpticalFlowPyrLK(a,b,p,None,winSize=(21,21),maxLevel=3)
    if q is None:return {'ok':False,'n':0}
    m=np.linalg.norm((q-p).reshape(-1,2),axis=1)[st.reshape(-1)==1]
    if len(m)<20:return {'ok':False,'n':len(m)}
    med=float(np.median(m));p90=float(np.percentile(m,90));scale=h/1080
    return {'ok':med<=1.5*scale and p90<=3*scale,'n':int(len(m)),'median_px':med,'p90_px':p90}

def estimate(video,track,side_confirmed=False,normal_speed_confirmed=False):
    cap=cv2.VideoCapture(str(video));fps=cap.get(cv2.CAP_PROP_FPS);frames=[]
    while True:
        ok,im=cap.read()
        if not ok:break
        frames.append(im)
    cap.release()
    return estimate_frames(frames,fps,track,side_confirmed,normal_speed_confirmed,Path(video).name)

def estimate_frames(frames,fps,track,side_confirmed=False,normal_speed_confirmed=False,video='local'):
    if not frames or fps<=0:return {'state':'insufficient','kmh_estimate':None,'reason':'需要固定机位及可靠视频时间戳'}
    c=int(track['contact']);first=c+math.ceil(.05*fps);last=min(len(frames)-1,c+math.floor(.2*fps));st=fixed_camera_check(frames[max(0,c+2)],frames[min(len(frames)-1,c+12)]);pts={int(p['frame']):np.array([p['x'],p['y']],float) for p in track['points'] if np.isfinite([p['x'],p['y']]).all()}
    support={}
    for a in ALPHAS:support[a]=[]
    base_v=[]
    for i in range(first,last+1):
        if not all(j in pts for j in (i-1,i,i+1)) or i>=len(frames):continue
        v=(pts[i+1]-pts[i-1])/2;speed=float(np.linalg.norm(v))
        if speed<3:continue
        u=v/speed;base_v.append(u);x,y=pts[i]
        for a in ALPHAS:
            d=apparent_width(frames,i,float(x),float(y),u,a)
            if d:
                z=kmh(fps*speed,d['short_axis_px']/BALL_NOMINAL_M)
                support[a].append({'frame':i,'pixel_speed_px_s':fps*speed,'kmh_nominal':z,**d})
    def stats(rows):
        return {'n':len(rows),'width_median_px':float(np.median([a['short_axis_px'] for a in rows])) if rows else None,'speed_median_kmh':float(np.median([a['kmh_nominal'] for a in rows])) if rows else None,'points':rows}
    by={str(a):stats(rows) for a,rows in support.items()}
    result={'video':str(video),'fixed_camera':st,'state':'insufficient','kmh_estimate':None,'fps':fps,'contact_frame':c,'sensitivity':by,'assumption':'nominal ITF ball 6.7cm; apparent transverse width, local image-plane projection. Not true 3D, not radar validated.'}
    if not side_confirmed or not normal_speed_confirmed or not st['ok']:
        result['reason']='未确认标准侧拍/正常录制速度或固定机位不合格';return result
    if len(base_v)<5 or any(v['n']<5 for v in by.values()):
        result['reason']='短轴图像支持不足（至少5帧）';return result
    u=np.stack(base_v);coherence=float(np.linalg.norm(u.mean(0)));result['direction_coherence']=coherence
    axis=np.median(u,axis=0);axis=axis/max(np.linalg.norm(axis),1e-8);angles=np.degrees(np.arccos(np.clip(u@axis,-1,1)))
    if coherence<.90 or abs(axis[0])<.707 or np.percentile(angles,95)>30:
        result['reason']='出球方向不稳定';return result
    med=[v['speed_median_kmh'] for v in by.values()]
    lo=min(med)*BALL_MIN_M/BALL_NOMINAL_M;hi=max(med)*BALL_MAX_M/BALL_NOMINAL_M
    mid=by['0.35']['speed_median_kmh']
    result['threshold_and_ball_diameter_sensitivity_kmh']=[lo,hi]
    result['pixel_speed_reference_px_s']=float(np.median([r['pixel_speed_px_s'] for r in by['0.35']['points']]))
    ds=np.array([z['short_axis_px'] for z in by['0.35']['points']]);mad=float(np.median(np.abs(ds-np.median(ds)))/np.median(ds));result['diameter_mad_fraction']=mad
    if max(med)/min(med)>1.50 or np.median(ds)<8 or mad>.25 or not (15<=mid<=200):
        result['reason']='尺寸或速度阈值敏感，暂不输出公制参考值';return result
    coarse=max(med)/min(med)>1.35
    unit=10 if coarse else 5
    result.update(state='unvalidated_plane_estimate',quality='coarse_sensitive' if coarse else 'relative_stable',kmh_estimate=unit*round(mid/unit),kmh_nominal=mid,display='侧拍球速粗略估测（波动较大，未标定）' if coarse else '侧拍球速估测（相机平面，未标定）',warning='范围是图像阈值及球径假设的敏感性，不是置信区间；出平面运动和透视会产生额外误差。')
    return result

def calibrated_plane_speed(pixel_velocity_px_s,reference_px,reference_m=1.0):
    """User places a known reference (at same local depth) and marks endpoints.
    This yields a projected local speed; true 3-D not inferred."""
    if min(reference_px,reference_m,pixel_velocity_px_s)<=0:raise ValueError("positive measurements required")
    return {'kmh_plane_estimate':kmh(pixel_velocity_px_s,reference_px/reference_m),'assumption':'固定相机；参考长度与球在局部同深度/运动平面；不等价于3D速度'}

def main():
    p=Path(__file__).resolve().parents[1]
    results=[]
    for s in ['ICS01','ISS01','OCS01','OSS01']:
        data=json.load(open(p/'ball-batch'/f'{s}_auto.json'));res=estimate(p/'view-batch'/f'{s}.mp4',data,side_confirmed=True,normal_speed_confirmed=True)
        results.append(res)
        print(s,res['state'],res['kmh_estimate'],res.get('threshold_and_ball_diameter_sensitivity_kmh'),[(a,z['n'],round(z['width_median_px'],2) if z['n'] else None,round(z['speed_median_kmh'],1) if z['n'] else None) for a,z in res['sensitivity'].items()])
    assert abs(kmh(3200,170)-67.76470588)<1e-6
    assert abs(calibrated_plane_speed(3200,170,1)['kmh_plane_estimate']-67.76470588)<1e-6
    assert abs(kmh(1000,100)-36)<1e-9
    try:kmh(100,0);raise AssertionError('invalid scale allowed')
    except ValueError:pass
    json.dump(results,open(p/'speed-calibration'/'speed_results.json','w'),ensure_ascii=False,indent=2)
if __name__=='__main__':main()
