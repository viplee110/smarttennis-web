"""Generic COCO NanoDet racket-box detector. Frozen first-pass acceptance."""
import cv2 as cv, numpy as np
from nanodet import NanoDet
class NanoDetCompatible(NanoDet):
    def post_process(self,outputs):
        # OpenCV 5 changes graph output ordering; shape-pair class and box tensors.
        cls=sorted([v for v in outputs if v.shape[-1]==80],key=lambda v:v.shape[-2],reverse=True)
        box=sorted([v for v in outputs if v.shape[-1]==32],key=lambda v:v.shape[-2],reverse=True)
        if len(cls)!=len(box) or any(c.shape[-2]!=b.shape[-2] for c,b in zip(cls,box)):
            raise ValueError("Unexpected model outputs")
        ordered=[v for pair in zip(cls,box) for v in pair]
        return super().post_process(ordered)
class RacketDetector:
    def __init__(self,model='nanodet.onnx',threshold=.35):
        cv.setNumThreads(2)
        self.net=NanoDetCompatible(model,prob_threshold=threshold,backend_id=cv.dnn.DNN_BACKEND_OPENCV,target_id=cv.dnn.DNN_TARGET_CPU)
    def _infer(self,im,offset=(0,0)):
        h,w=im.shape[:2];scale=416/max(h,w)
        nw,nh=max(1,int(w*scale)),max(1,int(h*scale));left=(416-nw)//2;top=(416-nh)//2
        data=cv.copyMakeBorder(cv.resize(cv.cvtColor(im,cv.COLOR_BGR2RGB),(nw,nh)),top,416-nh-top,left,416-nw-left,cv.BORDER_CONSTANT,value=0)
        out=self.net.infer(data)
        res=[]
        for row in out:
            if int(row[5])!=38:continue
            b=row[:4].copy()
            b[[0,2]]=(b[[0,2]]-left)/scale;b[[1,3]]=(b[[1,3]]-top)/scale
            b[[0,2]]=np.clip(b[[0,2]],0,w-1);b[[1,3]]=np.clip(b[[1,3]],0,h-1)
            b[[0,2]]+=offset[0];b[[1,3]]+=offset[1]
            res.append({'bbox':b.round(1).tolist(),'score':round(float(row[4]),3)})
        return res
    def detect(self,im,lm):
        h,w=im.shape[:2]; res=self._infer(im)
        if not res and lm is not None:
            p=np.array(lm)[:,:2]*[w,h]
            part=p[[11,12,13,14,15,16,23,24]]; torso=np.linalg.norm(part[:2].mean(0)-part[-2:].mean(0))
            if torso>10 and np.isfinite(torso):
                x0,y0=np.maximum(0,(part.min(0)-1.65*torso).astype(int));x1,y1=np.minimum([w,h],(part.max(0)+1.65*torso).astype(int))
                if x1>x0 and y1>y0:
                    res=self._infer(im[y0:y1,x0:x1],(x0,y0))
        if not res:return None
        det=max(res,key=lambda p:p['score'])
        return dict(det,racket_state='visible_box_candidate',head=None,head_state='missing',handle=None,handle_state='missing')
