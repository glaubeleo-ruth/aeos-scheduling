import sys, glob, pickle
import numpy as np
sys.path.insert(0, '/content/aeos/src')
from aeos.instance import load_eosbench
from aeos.schedule import Schedule

files = sorted(glob.glob('/content/aeos/data/raw/output_re_s1/Sats1_M100_T7.0d_cities_*.json'))
inst = load_eosbench(files, end_h=12)
T = {t.id: t for t in inst.tasks}
d = pickle.load(open('/content/diag12.pkl', 'rb'))
orb = lambda o: T[o.task_id].windows[o.window].orbit

def build(obs):
    s = Schedule(inst)
    for o in sorted(obs, key=lambda o: o.start):
        s.insert(T[o.task_id], T[o.task_id].windows[o.window], o.start)
    return s

def insert_first(s, task, wins):
    for w in wins:
        t = s.earliest_start(task, w)
        if t is not None:
            s.insert(task, w, t); return True
    return False

rng = np.random.default_rng(0)
total_gain = 0
for k in (1, 5, 8):
    base = [o for o in d['alns'].observations if orb(o) != k]
    a_k = [o for o in d['alns'].observations if orb(o) == k]
    o_k = sorted([o for o in d['opt'].observations if orb(o) == k], key=lambda o: o.start)
    pa, po = sum(T[o.task_id].priority for o in a_k), sum(T[o.task_id].priority for o in o_k)
    # (a) OPT's orbit-k tasks, inserted at earliest start in OPT's time order, into ALNS's other orbits
    s = build(base)
    ok = sum(insert_first(s, T[o.task_id], [w for w in T[o.task_id].windows if w.orbit == k]) for o in o_k)
    # (b) all candidate tasks for orbit k: priority order (what repair does) vs random orders
    cands = [t for t in inst.tasks if t.id not in {o.task_id for o in base} and any(w.orbit == k for w in t.windows)]
    def fill(order):
        s = build(base)
        for t in order:
            insert_first(s, t, [w for w in t.windows if w.orbit == k])
        return sum(T[o.task_id].priority for o in s.obs if orb(o) == k)
    prio_order = fill(sorted(cands, key=lambda t: (-t.priority, t.duration)))
    time_order = fill(sorted(cands, key=lambda t: (min(w.start for w in t.windows if w.orbit == k), -t.priority)))
    rand = [fill(list(rng.permutation(np.array(cands, dtype=object)))) for _ in range(2000)]
    print(f"orbit {k}: ALNS {pa}, OPT {po} | OPT tasks re-inserted at earliest start: {ok}/{len(o_k)} | "
          f"candidates {len(cands)} | priority-order fill {prio_order}, time-order fill {time_order}, "
          f"random fill best {max(rand)} (reached OPT in {np.mean(np.array(rand) >= po):.3f} of 2000)")
    total_gain += max(rand) - pa
print('total gain from random re-fill of orbits 1,5,8:', total_gain)
