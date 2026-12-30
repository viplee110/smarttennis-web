"""Offline checks for optional 2-D racket replay.

Run from the repository root with python tools/check_racket_replay.py.
Uses synthetic images and the existing local detector. No uploads or footage.
"""
import sys
from pathlib import Path
import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
import racket_track as rt


def main():
    cv.setNumThreads(2)
    passed={}
    def check(name,ok):
        if not ok:
            raise AssertionError(name)
        passed[name]="PASS"
    times=np.arange(30)/30
    def point(x=120,masked=False,sem=True):
        return dict(pt=np.array([x,100.]),axes=np.array([21.,14.]),t=65,shaft=.98,
                    score=.80,sem=sem,grip=None,masked=masked)
    def patch(blank=False):
        frame=np.full((200,200),153,np.uint8)
        if not blank:cv.ellipse(frame,(120,100),(21,14),0.,0.,360.,25,2)
        return dict(gray=frame,t=65,origin=np.zeros(2),scale=1.,hand=np.array([68,100]))
    def bridge(missing,blank=False):
        rows={i:([point(116+i*2)] if i in (0,1,2+missing,3+missing) else []) for i in range(missing+4)}
        return [p for p in rt._resolve(rows,{i:patch(blank) for i in rows},times) if p['source']=='estimate']
    for m in [1,2]:
        ps=bridge(m)
        check(f"bracketed_{m}",len(ps)==m and all(p['anchors']==[1,m+2] and p['grip']==None for p in ps))
    check("blank_occlusion",not bridge(1,True))
    check("long_occlusion",not bridge(3))
    check("unobserved_ends", [p['frame'] for p in rt._resolve({0:[],1:[point()],2:[point()],3:[]},{0:patch(),3:patch()},times)]==[1,2])
    check("static_without_semantic",not rt._resolve({i:[point(120,False,False)] for i in range(8)}, {},times))
    check("unsupported_jump",not rt._resolve({0:[point()],1:[point(320)]},{},times))
    check("body_only",not rt._resolve({i:[point(120+i*8,True)] for i in range(5)},{},times))
    check("no_box_or_wrist_substitute",not rt._observe(np.full((240,320,3),160,np.uint8),{},True,None,False))
    a=np.tile([70.,75.,0,1],(33,1));a[[23,24],1]=140;a[[16,18,20,22],:2]=[150,112]
    a[:,:2]/=[320,240]
    det=rt._Detector()
    for scene in ["empty","yellow_grip","yellow_grip_and_ball","fence"]:
        rows={};patches={}
        for i in range(8):
            im=np.full((240,320,3),141,np.uint8)
            if scene.startswith("yellow"):
                cv.line(im,(147,112),(184,108+i),(0,227,252),7)
            if scene.endswith("ball"):cv.circle(im,(231-3*i,90+i),6,(24,255,240),-1)
            if scene=="fence":
                for x in range(0,320,15):cv.line(im,(x,0),(x,239),(42,64,59),2)
                for y in range(0,240,15):cv.line(im,(0,y),(319,y),(42,64,59),2)
            patches[i]={}
            rows[i]=rt._observe(im,{"img":a},True,det,i%3==0,patches[i])
        check(scene,not rt._resolve(rows,patches,times))
    session = dict(view="side_hitting_arm", real_hand="R", landmarks={"frames": [{}] * 10})
    check("conflicting_hand", rt.track(dict(session, hand_conflict=True), 0, 9)["state"] == "check_hand")
    check("unknown_view", rt.track(dict(session, view="unknown"), 0, 9)["state"] == "needs_standard_side_view")
    check("invalid_range", rt.track(session, 9, 7)["state"] == "invalid_segment")
    start = {0: point(104)}
    crossing = {0: [point(104)], 1: [point(132, True)]}
    check("no_exit", 1 not in rt._crossings(start, crossing, times))
    print(len(passed), "checks passed")


if __name__ == "__main__":
    main()
