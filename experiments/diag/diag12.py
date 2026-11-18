import os, sys, glob, pickle, time
from collections import Counter, defaultdict
import numpy as np
os.environ['GRB_LICENSE_FILE'] = '/content/gurobi.lic'
sys.path.insert(0, '/content/aeos/src')
from aeos.instance import load_eosbench
from aeos.alns import solve as alns_solve
from aeos.mip import solve as mip_solve
from aeos.schedule import Schedule

files = sorted(glob.glob('/content/aeos/data/raw/output_re_s1/Sats1_M100_T7.0d_cities_*.json'))
inst = load_eosbench(files, end_h=12)
T = {t.id: t for t in inst.tasks}
print('tasks', inst.n_tasks, 'power/orbit', inst.power_per_orbit, 'storage/orbit', inst.storage_per_orbit)

# 1. ALNS search behavior
r = alns_solve(inst, time_limit=30, seed=0)
h = r.history
cur = np.array([r.initial_profit] + h['current'][:-1]); cand = np.array(h['candidate'])
d = cand - cur
print(f"\nALNS 30s: best {r.best_profit}, iters {r.iterations}")
print(f"candidate vs current: equal {np.mean(d==0):.3f}, worse {np.mean(d<0):.3f}, better {np.mean(d>0):.3f}")
print('worse deltas (counts):', Counter(np.round(d[d<0]).astype(int)).most_common(6))
same_set = None

# 2. Optimum (dt=1s conflict model)
t0 = time.time()
m = mip_solve(inst, 'conflict', dt=1.0, threads=8, time_limit=1800)
print(f"\nMIP dt=1: obj {m.objective} status {m.status} feasible {m.evaluation.feasible} ({time.time()-t0:.0f}s)")
pickle.dump({'alns': r.solution, 'opt': m.solution}, open('/content/diag12.pkl', 'wb'))

A = {o.task_id: o for o in r.solution.observations}
O = {o.task_id: o for o in m.solution.observations}
def orbit(task_id, o): return T[task_id].windows[o.window].orbit if hasattr(T[task_id].windows[0], 'orbit') else None
only_a = sorted(set(A) - set(O), key=str); only_o = sorted(set(O) - set(A), key=str)
print(f"\nobserved: ALNS {len(A)}, OPT {len(O)}, common {len(set(A)&set(O))}")
print('only ALNS:', [(t, T[t].priority, orbit(t, A[t])) for t in only_a])
print('only OPT :', [(t, T[t].priority, orbit(t, O[t])) for t in only_o])
print('sum prio only ALNS', sum(T[t].priority for t in only_a), '| only OPT', sum(T[t].priority for t in only_o))
moved = [t for t in set(A) & set(O) if A[t].window != O[t].window or abs(A[t].start - O[t].start) > 0.5]
print('common but different window/start:', len(moved))

# 3. Per-orbit load
def load(sol):
    c = defaultdict(lambda: [0, 0.0, 0])
    for o in sol.observations:
        k = orbit(o.task_id, o); c[k][0] += 1; c[k][1] += T[o.task_id].power; c[k][2] += T[o.task_id].priority
    return c
la, lo = load(r.solution), load(m.solution)
print('\norbit: ALNS(n,power,prio) | OPT(n,power,prio)')
for k in sorted(set(la) | set(lo)):
    if la[k] != lo[k]:
        print(k, la[k], '|', lo[k])

# 4. Can an OPT-only task be inserted into the ALNS schedule directly?
s = Schedule(inst)
for o in sorted(r.solution.observations, key=lambda o: o.start):
    s.insert(T[o.task_id], T[o.task_id].windows[o.window], o.start)
for t in only_o:
    w = T[t].windows[O[t].window]
    print(f"OPT task {t}: fits resources {s.fits_resources(T[t], w)}, earliest start in ALNS schedule {s.earliest_start(T[t], w)}")
