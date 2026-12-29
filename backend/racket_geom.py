import cv2 as cv,numpy as np,json,sys,time
from pathlib import Path
# Fixed camera diagnostic; no manual anchors loaded.
# Edge support on projected hoop; wrist only sets a scale and admissible search area.
N=40
theta=np.arange(N)*2*np.pi/N
co,si=np.cos(theta),np.sin(theta)
# geometry outputs: cx,cy,a,b,angle,score,support,shaft,body
def score_geom(g,dt,body,wrist,T,bgdiff):
    x,y,a,b,ang=g.T
    u,v=np.cos(ang),np.sin(ang)
    xx=x[:,None]+a[:,None]*co*u[:,None]-b[:,None]*si*v[:,None]
    yy=y[:,None]+a[:,None]*co*v[:,None]+b[:,None]*si*u[:,None]
    hx=np.rint(xx).astype(np.int32);hy=np.rint(yy).astype(np.int32)
    hx=np.clip(hx,0,dt.shape[1]-1);hy=np.clip(hy,0,dt.shape[0]-1)
    d=dt[hy,hx]
    s=np.exp(-.5*(d/2.1)**2)
    support=s.mean(1)
    # each quarter contributes; half rings alone not robust
    q=s.reshape((-1,4,N//4)).mean(2)
    minimum=np.min(q,axis=1)
    # interior edge penalty penalizes face/clothing clutter
    ix=np.rint(x[:,None]+.55*(xx-x[:,None])).astype(np.int32);iy=np.rint(y[:,None]+.55*(yy-y[:,None])).astype(np.int32)
    ix=np.clip(ix,0,dt.shape[1]-1);iy=np.clip(iy,0,dt.shape[0]-1)
    inside=np.exp(-.5*(dt[iy,ix]/1.7)**2).mean(1)
    bodyover=body[hy,hx].mean(1)/255
    center_body=body[np.clip(np.rint(y).astype(int),0,body.shape[0]-1),np.clip(np.rint(x).astype(int),0,body.shape[1]-1)]/255
    # Transparent string-bed should expose the static background. Dense moving clothing/limbs cannot serve as hoop.
    interior=np.mean(bgdiff[iy,ix]<20,axis=1)
    inner_center=bgdiff[np.clip(np.rint(y).astype(int),0,body.shape[0]-1),np.clip(np.rint(x).astype(int),0,body.shape[1]-1)]
    # shaft alignment from wrist toward ellipse nearer rim. Edge must be nearby across shaft width.
    dx=x-wrist[0];dy=y-wrist[1];dist=np.sqrt(dx*dx+dy*dy)
    ux=dx/(dist+1e-6);uy=dy/(dist+1e-6)
    ks=np.linspace(.13,.97,12);travel=np.maximum(0,dist-a-3)
    sx=wrist[0]+ux[:,None]*travel[:,None]*ks
    sy=wrist[1]+uy[:,None]*travel[:,None]*ks
    ds=[]
    for off in [-4,-2,0,2,4]:
        px=np.rint(sx-uy[:,None]*off).astype(np.int32);py=np.rint(sy+ux[:,None]*off).astype(np.int32)
        ds.append(dt[np.clip(py,0,dt.shape[0]-1),np.clip(px,0,dt.shape[1]-1)])
    shaft=np.exp(-.5*(np.min(ds,axis=0)/3)**2).mean(1)
    # very thin hoops require continuous shape evidence, not one edge reused twice.
    # favor wider geometries if both supports comparable
    slender=np.maximum(0, .11-b/T)/.11
    prior=np.maximum(0,.57-dist/T) + np.maximum(0,dist/T-1.30)
    score=.72*support+.20*minimum+.14*shaft-.13*inside-.28*bodyover-.30*center_body-.1*slender-.16*prior+.12*interior-.07*(inner_center>30)
    return np.column_stack([g,score,support,shaft,bodyover,minimum,interior,center_body])

def body_mask(lm,shape,T):
    m=np.zeros(shape,'uint8')
    p=lm[:,:2].astype(np.int32)
    # body head and trunk excludes spurious face/torso hoop edges; hands not excluded
    if all(np.isfinite(lm[j,:2]).all() for j in [11,12,23,24]):
        poly=p[[11,12,24,23]]
        cv.fillConvexPoly(m,poly,255)
        # project a thicker torso tube even when side-on shoulder/hip joints are nearly coincident
        cv.line(m,tuple(np.mean(p[[11,12]],axis=0).astype(int)),tuple(np.mean(p[[23,24]],axis=0).astype(int)),255,max(8,int(T*.53)))
        for j,k in [(11,13),(12,14),(13,15),(14,16),(23,25),(24,26),(25,27),(26,28)]:
            # arm proximal masking; racket/grip allowed beyond wrist
            cv.line(m,tuple(p[j]),tuple(p[k]),255,max(5,int(T*.22)))
        cv.circle(m,tuple(p[0]),max(5,int(T*.26)),255,-1)
        m=cv.dilate(m,np.ones((5,5),np.uint8))
    return m

def generate(w,T):
    # candidate annulus with plausible head center distances from grip; theta angular range all directions
    r=np.arange(.31,1.51,.075)*T
    ang=np.arange(0,2*np.pi,np.pi/24)
    a=np.array([.23,.29,.35,.41])*T
    b=np.array([.045,.09,.145,.21,.27,.33])*T
    offset=np.array([-20.,0,20.])*np.pi/180
    rr,aa,ax,bx,o=np.meshgrid(r,ang,a,b,offset,indexing='ij')
    X=w[0]+rr*np.cos(aa);Y=w[1]+rr*np.sin(aa)
    good=(bx<ax)&(rr>ax*.9)
    return np.column_stack([X[good],Y[good],ax[good],bx[good],(aa+o)[good]])

def refine(top,dt,body,w,T,bgdiff):
    # refine around separate promising centers
    dx,dy,da,db,dang=np.meshgrid([-4,0,4],[-4,0,4],[-3,0,3],[-2,0,2],np.radians([-10,0,10]),indexing='ij')
    offs=np.column_stack([dx.flatten(),dy.flatten(),da.flatten(),db.flatten(),dang.flatten()])
    g=(top[:,None,:5]+offs[None,:,:]).reshape((-1,5))
    g=g[(g[:,2]>=T*.19)&(g[:,3]>=2)&(g[:,3]<=g[:,2])]
    return score_geom(g,dt,body,w,T,bgdiff)

def pick_distinct(s,n=20,sep=8):
    a=[]
    for q in s[np.argsort(-s[:,5])]:
        if not a or min(np.linalg.norm(q[:2]-x[:2]) for x in a)>=sep:
            a.append(q)
            if len(a)>=n:break
    return np.array(a)

