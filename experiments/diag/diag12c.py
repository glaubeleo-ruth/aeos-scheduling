"""Exact orbit-level repair: starting from the ALNS 702 solution, re-solve one orbit at a time
exactly (Gurobi, dt=1s), with tasks used in other orbits excluded. Repeat until no orbit improves."""
import os, sys, glob, pickle, time, dataclasses
from collections import defaultdict
os.environ['GRB_LICENSE_FILE'] = '/content/gurobi.lic'
sys.path.insert(0, '/content/aeos/src')
from aeos.instance import load_eosbench, Solution, Observation
from aeos.mip import solve as mip_solve
from aeos.evaluate import evaluate
import gurobipy as gp

files = sorted(glob.glob('/content/aeos/data/raw/output_re_s1/Sats1_M100_T7.0d_cities_*.json'))
inst = load_eosbench(files, end_h=12)
T = {t.id: t for t in inst.tasks}
d = pickle.load(open('/content/diag12.pkl', 'rb'))
env = gp.Env(empty=True); env.setParam('OutputFlag', 0); env.start()

orb = lambda o: T[o.task_id].windows[o.window].orbit
cur = {k: [] for k in sorted({w.orbit for t in inst.tasks for w in t.windows})}
for o in d['alns'].observations:
    cur[orb(o)].append(o)
prof = lambda obs: sum(T[o.task_id].priority for o in obs)
print('start', sum(prof(v) for v in cur.values()))

t0 = time.time()
for sweep in range(5):
    improved = False
    for k in cur:
        used_elsewhere = {o.task_id for j, v in cur.items() if j != k for o in v}
        sub_tasks, back = [], {}
        for t in inst.tasks:
            if t.id in used_elsewhere:
                continue
            ws = tuple(w for w in t.windows if w.orbit == k)
            if ws:
                sub_tasks.append(dataclasses.replace(t, windows=ws))
                back[t.id] = [t.windows.index(w) for w in ws]
        sub = dataclasses.replace(inst, tasks=tuple(sub_tasks), name=f'orbit{k}')
        r = mip_solve(sub, 'conflict', dt=1.0, threads=8, env=env)
        new = [Observation(o.start, o.task_id, back[o.task_id][o.window]) for o in r.solution.observations]
        if prof(new) > prof(cur[k]) + 1e-9:
            print(f'  sweep {sweep} orbit {k}: {prof(cur[k])} -> {prof(new)} ({r.status}, {r.runtime:.1f}s)')
            cur[k] = new; improved = True
    total = sum(prof(v) for v in cur.values())
    print(f'sweep {sweep}: total {total}  ({time.time()-t0:.0f}s)')
    if not improved:
        break
ev = evaluate(inst, Solution([o for v in cur.values() for o in v]))
print('final', ev.profit, 'feasible', ev.feasible)
