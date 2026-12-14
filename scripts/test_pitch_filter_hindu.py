"""Exploratory: drop boxes whose foot point is off the pitch (in-goal 10 m ASSUMED, margin 2/5 m), score what is removed against the blind
labels and rerun team colour. "all estimates" also uses camera matrices the position gate REJECTED. Not part of the pipeline. Run from the
repo root: PYTHONPATH="src;scripts" .venv/Scripts/python.exe scripts/test_pitch_filter_hindu.py"""
import json,collections,subprocess,sys,os,numpy as np
from score_blind_teams import score_predictions
IG=10.0
def inside(H,pt,M):
    Hi=np.linalg.inv(H); s=np.sign((Hi@[640,700,1.0])[2]); q=Hi@[pt[0],pt[1],1.0]
    if np.sign(q[2])!=s: return False
    x,y=q[:2]/q[2]; return -IG<=x<=100+IG and -M<=y<=70+M
for clip in ("1854_1872","1225_1255"):
    O=f"output/clip_hindu_{clip}"
    C=json.load(open(O+"/00_camera/cal-1/cameras.json"))["frames"]
    man=json.load(open(O+"/frames/manifest.json"))["frames"]
    inp=json.load(open(O+"/04_teams/input-no-camera.json"))
    V=json.load(open(f"benchmark/annotations/team-review/clip_hindu_{clip}-blind-review-20261125.json"))["verdicts"]
    nf=lambda r:str(man[r["frame_index"]]["source_frame_index"])
    kind=lambda r:{"team0":"player","team1":"player","referee":"referee","other":"other"}.get(V.get(r.get("segment_id")))
    for mode,M in (("gate-passed only",2),("all estimates",2),("all estimates",5)):
        keep=[];tot=collections.Counter();gone=collections.Counter();nocam=0
        for r in inp["tracks"]:
            c=C.get(nf(r)) or {}
            H=c.get("pitch_to_pixel") or (c.get("candidate") if mode=="all estimates" else None)
            small=(r["bbox_xyxy"][3]-r["bbox_xyxy"][1])<40
            ok=True
            if H is None: nocam+=1
            else:
                b=r["bbox_xyxy"];ok=inside(np.array(H,float),((b[0]+b[2])/2,b[3]),M)
            k=kind(r)
            if k:
                tot[(k,small)]+=1; gone[(k,small)]+=not ok
            tot[("allbox",small)]+=1; gone[("allbox",small)]+=not ok
            if ok: keep.append(r)
        print(f"{clip} [{mode}, {M} m] no camera for {nocam}/{len(inp['tracks'])} boxes")
        for k in ("player","other","referee","allbox"):
            print("    %-8s removed: <40px %d/%d   >=40px %d/%d"%(k,gone[(k,True)],tot[(k,True)],gone[(k,False)],tot[(k,False)]))
        if mode=="all estimates":
            d=f"{O}/09_pitch_filter_test";os.makedirs(d,exist_ok=True)
            fin=f"{d}/input-m{M}.json";out=f"{d}/teams-m{M}.json"
            json.dump({**inp,"tracks":keep},open(fin,"w"))
            if os.path.exists(out):os.remove(out)
            subprocess.run([sys.executable,"-m","videoanalyst.team_colour","--positions",fin,"--frames-manifest",O+"/frames/manifest.json","--output",out],check=True,capture_output=True)
            T=json.load(open(out))["tracks"]
            new={(r["segment_id"],r["frame_index"]):(r["team"] if r["role_hint"]=="pitch_participant" else None) for r in T if r.get("segment_id")}
            old=json.load(open(O+"/04_teams/predictions-frozen-v1.json"))["observations"]
            # same observation set as the frozen test: a removed box counts as "no team"
            obs=[{"segment_id":o["segment_id"],"frame_index":o["frame_index"],"before":o["colour_current"],"after":new.get((o["segment_id"],o["frame_index"]))} for o in old]
            for m,r in score_predictions(obs,V).items():
                print(f"    team colour {m:6s} right {r['right']:.1%} wrong {r['wrong']:.1%} no team {r['unassigned']:.1%}; non-players left out {r['non_players_left_out']}/{r['non_player_observations']}")
