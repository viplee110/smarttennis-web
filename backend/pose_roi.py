"""Only re-run on low coverage / small distant athlete. Preserve original pixel mapping."""
import cv2,numpy as np,time
from pathlib import Path
import pose

def extract(video, on_source_frame=None):
    t=time.monotonic();d=pose.extract_from_video(video,allow_sparse=True,on_source_frame=on_source_frame);timings={'pose_raw_s':time.monotonic()-t,'pose_roi_s':0.}
    n=len(d['frames']);good=[f for f in d['frames'] if f.get('img')]
    cap=cv2.VideoCapture(video);w=int(cap.get(3));h=int(cap.get(4));cap.release()
    pts=[]
    for f in good:
        a=np.array(f['img']); mask=a[:,3]>.6
        pts.extend(a[mask,:2]*[w,h])
    roi=None
    if len(pts)>=30:
        lo,hi=np.percentile(pts,[1,99],axis=0)
        cx,cy=(lo+hi)/2;ht=hi[1]-lo[1]
        if len(good)/n<.9 or ht/h<.45:
            hx=max((hi[0]-lo[0])/2+.65*ht,.95*ht);hy=max((hi[1]-lo[1])/2+.45*ht,.95*ht)
            roi=[max(0,round(cx-hx)),max(0,round(cy-hy)),min(w,round(cx+hx)),min(h,round(cy+hy))]
    elif len(good)/n<.5:
        # Coarse independent person boxes only; no video-specific coordinates.
        try:
            from detect_v2 import NanoDetCompatible
            net=NanoDetCompatible(str(Path(__file__).parent/'models/nanodet.onnx'),prob_threshold=.35)
            boxes=[];cap=cv2.VideoCapture(video)
            for i in np.linspace(0,n-1,9,dtype=int):
                cap.set(1,int(i));ok,im=cap.read()
                if not ok:continue
                scale=416/max(h,w);nw,nh=round(w*scale),round(h*scale)
                left,top=(416-nw)//2,(416-nh)//2
                im=cv2.copyMakeBorder(cv2.resize(cv2.cvtColor(im,cv2.COLOR_BGR2RGB),(nw,nh)),top,416-nh-top,left,416-nw-left,cv2.BORDER_CONSTANT,value=0)
                rows=net.infer(im);rows=[p for p in rows if int(p[5])==0]
                if rows:
                    p=max(rows,key=lambda p:(p[3]-p[1])*p[4]);boxes.append((np.array(p[:4])-[left,top,left,top])/scale)
            cap.release()
            if len(boxes)>=4:
                b=np.array(boxes);hh=np.median(b[:,3]-b[:,1]);cx=(b[:,0]+b[:,2])/2;cy=(b[:,1]+b[:,3])/2
                b=b[(abs(cx-np.median(cx))<.9*hh)&(abs(cy-np.median(cy))<.8*hh)]
                if len(b)>=4:
                    lo=b[:,:2].min(0);hi=b[:,2:].max(0)
                    roi=[max(0,round(lo[0]-.6*hh)),max(0,round(lo[1]-.3*hh)),min(w,round(hi[0]+.6*hh)),min(h,round(hi[1]+.3*hh))]
        except Exception: pass
    if roi and roi[2]-roi[0]>=120 and roi[3]-roi[1]>=120 and (roi[2]-roi[0])*(roi[3]-roi[1])<.8*w*h:
        try:
            t=time.monotonic();crop=pose.extract_from_video(video,roi=roi,allow_sparse=True);timings['pose_roi_s']=time.monotonic()-t
            def quality(a):
                return sum(sum(p[3]>=.6 for p in f['img']) if f.get('img') else 0 for f in a['frames'])
            if quality(crop)>quality(d):
                crop['roi']=roi;d=crop
        except RuntimeError:pass
    if sum(bool(f.get('img')) for f in d['frames'])<.5*n:
        raise RuntimeError('少于半数帧识别骨架；请提供全身入画、固定机位的单人视频')
    d["timings"]=timings
    return d
