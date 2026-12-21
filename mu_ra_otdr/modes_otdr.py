import sys, json, time; sys.path.insert(0,"/home/claude/wers_particles")
import wers_modes as M
rows=[]
t0=time.time()
for w,ntop,cov,tag in [(650,1.0,True,"oxide"),(700,1.0,True,"oxide"),(800,1.0,True,"oxide"),(812,1.0,True,"oxide"),(1000,1.0,True,"oxide"),(2000,1.0,True,"oxide"),
                       (700,1.333,False,"water"),(812,1.333,False,"water"),(1000,1.333,False,"water"),
                       (700,1.377,False,"IPA"),(812,1.377,False,"IPA"),(700,1.0,False,"air"),(812,1.0,False,"air")]:
    r=M.mode_point(w,785.0,ntop,cov,store=False)
    rows.append(dict(w_nm=w,clad=tag,neff=float(r[0]),ng=float(r[1]),G_core=float(r[2]),G_top=float(r[3]),guided=bool(r[5])))
    print(rows[-1], "%.0fs"%(time.time()-t0), flush=True)
json.dump(rows,open("/home/claude/gds_mu/work/modes_785.json","w"),indent=1)
