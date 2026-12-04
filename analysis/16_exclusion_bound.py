import csv, statistics as st, sys
from pathlib import Path
import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.paths import TABLES_DIR, dpy_conditions, dpy_strain_pairs

dec={r['obj_id']:r['decision'] for r in csv.DictReader((TABLES_DIR / 'manual_qc_decisions.csv').open())}
rows=[]
for r in csv.DictReader((TABLES_DIR / 'dpy_25x_revised_per_object.csv').open()):
    oid=r['filename'].rsplit('.',1)[0]+'__obj'+str(int(r['object_label'])).zfill(2)
    if oid not in dec: continue
    L=float(r['length_px']); W=float(r['width_px'])
    nep=int(float(r['n_endpoints'])) if r['n_endpoints'] else 0
    rows.append(dict(cond=r['condition'],keep=dec[oid]=='keep',flag=r['qc_flag'].strip(),L=L,W=W,blbw=L/W,nep=nep))

STRA = dpy_strain_pairs()
def med(v): return st.median(v) if v else float('nan')

pool={}
print('BOUND: what if every rejected mask were a genuine single worm?')
print('')
print('%-9s %-6s %5s %8s %5s %8s %8s %9s' % ('strain','cond','nK','medK','nR','medR','pooledN','pooledMed'))
for s,a,b in STRA:
    for c in (a,b):
        K=[r['blbw'] for r in rows if r['cond']==c and r['keep']]
        R=[r['blbw'] for r in rows if r['cond']==c and not r['keep']]
        P=K+R
        pool[c]=P
        print('%-9s %-6s %5d %8.3f %5d %8.3f %8d %9.3f' % (s,c,len(K),med(K),len(R),med(R),len(P),med(P)))
print('')
print('dpy-5 comparison: kept-only vs worst-case (all rejects counted)')
for s,a,b in STRA:
    Ke=[r['blbw'] for r in rows if r['cond']==a and r['keep']]
    Kd=[r['blbw'] for r in rows if r['cond']==b and r['keep']]
    rc=med(Kd)/med(Ke); rw=med(pool[b])/med(pool[a])
    pc=stats.mannwhitneyu(Kd,Ke,alternative='two-sided')[1]
    pw=stats.mannwhitneyu(pool[b],pool[a],alternative='two-sided')[1]
    print('%-9s kept %2d vs %2d ratio=%.3f p=%.3g | worst %2d vs %2d ratio=%.3f p=%.3g | ratio shift %+.3f' % (
        s,len(Ke),len(Kd),rc,pc,len(pool[a]),len(pool[b]),rw,pw,rw-rc))
print('')
print('recoverable-single-worm candidates per condition:')
for c in dpy_conditions():
    R=[r for r in rows if r['cond']==c and not r['keep']]
    rings=sum(1 for r in R if r['flag']=='ring_loop')
    y3=sum(1 for r in R if r['flag']=='branched_cluster' and r['nep']==3)
    poolmed=med([r['blbw'] for r in R])
    print('   %-5s rejects=%2d rings=%d Y3=%2d  rejected med blbw=%.3f' % (c,len(R),rings,y3,poolmed))
