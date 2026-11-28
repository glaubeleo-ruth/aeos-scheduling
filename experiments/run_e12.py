"""실험 E12: 규모 사다리. 현실적인 규모에서 Gurobi가 운용 시간 안에 좋은 해를 내는가, ALNS가 더 나은가.

E10, E11의 "어려운 경우" (12시간 ×4, 무제한)는 증명만 어려웠다. Gurobi는 60초에 이미 갭 0.17%, 0.66%의 해를
가졌고 같은 60초의 ALNS는 5~6%였다. 그래서 질문을 바꾼다: 증명이 아니라, 정해 둔 시간 예산 T 안에 누가 더
좋은 해를 내는가. 규모는 실제 운용에서 커지는 축 (위성 수, 계획 기간)으로 키우고, 전력은 위성 사양 그대로 (×1) 둔다.

축 (기본 9칸):
- 위성: S3 ⊂ S7 ⊂ S16. 위성 20대 묶음에서 시간창이 있는 위성만 (DEIMOS-1, DEIMOS-2, GOKTURK-1A, SMOS는 시간창 0).
  S3 = s5 묶음의 유효 위성 3대, S7 = s10 묶음의 유효 위성 7대, S16 = s20 묶음의 유효 위성 16대.
- 계획 기간: 12, 24, 48시간 (시작 0시).
- 요청: output_s20 dist0 + dist1 (2000건) + output_re_s20 도시 10개 (1000건) = 3000건 전부. --sizes로 줄일 수 있다
  (고정 해시로 뽑은 중첩 부분집합).
- 궤도당 전력: ×1 (위성 사양 500W = 10장). --factors로 바꿀 수 있다.

칸마다:
- 탐욕 4종 중 최고.
- ALNS 시드 3개, 각 300초, 1스레드, 병렬 프로세스. 반복 기록에서 T = 10, 30, 60, 120, 300초의 최고해를 읽는다.
- 충돌 쌍 MIP Δt=10초, 8스레드, 기본 600초. 콜백으로 (시각, 최선해, 상한)을 기록한다. 시각은 네트워크 구성 +
  모형 구성 + 풀이를 합친 벽시계 시간이다 (ALNS의 시간도 탐욕 초기해를 포함한 전체 시간).
  충돌 제약이 --max-conflicts보다 많으면 MIP를 만들지 않고 "too_big"으로 기록한다.
- 상한 UB: Gurobi의 최종 상한. MIP를 못 돌리면 None (그 칸의 갭은 따로 잰 상한으로 계산한다).

판정 (실행 전에 정함, experiment.md에도 적음):
- T초 예산에서 "휴리스틱 필요" = Gurobi가 T초 안에 해가 없거나, Gurobi 해의 UB 대비 갭 > ALNS 시드 평균 갭.
- T는 60초 (긴급 재계획)와 300초 (교신 주기마다 하는 정규 계획) 두 가지.

사용 (저장소 루트에서, 고용량 CPU 세션):
    python scripts/fetch_data.py output_s20 output_re_s20
    python scripts/slice_data.py --end-h 48 output_s20 output_re_s20
    python experiments/run_e12.py                 # 전체 (이어 하기 지원)
    python experiments/run_e12.py --dry-run       # 풀지 않고 칸별 규모만
결과: experiments/results/E12/results.jsonl (칸 × 방법 × 시드마다 한 줄), Gurobi 로그는 gurobi_logs/
"""
from __future__ import annotations

import argparse
import os
import dataclasses
import hashlib
import json
import resource
import sys
import time
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from aeos.greedy import KEYS, greedy_schedule  # noqa: E402
from aeos.gurobi_log import parse_file  # noqa: E402
from aeos.instance import load_eosbench_multi, satellite_of  # noqa: E402
from aeos.network import build_network  # noqa: E402

# AEOS_DATA: 다른 구간으로 잘라 낸 폴더를 쓸 때 (예: E20 확대 진단의 data/processed/e20_144_168). 안의 폴더 이름은 같다
DATA = Path(os.environ.get("AEOS_DATA", ROOT / "data" / "processed")).resolve()
POOL = [DATA / "output_s20" / f"Sats20_M1000_T7d_dist{i}.json" for i in (0, 1)]
# 도시 요청 파일: AEOS_CITIES=fixed이면 scripts/regen_windows.py로 다시 만든 시간창 (E17)
CITIES_DIR = "output_re_s20_fixed" if os.environ.get("AEOS_CITIES") == "fixed" else "output_re_s20"
POOL += [DATA / CITIES_DIR / f"Sats20_M100_T7d_cities_{i:02d}.json" for i in range(1, 11)]
POOL_SIZE = 3000
LADDER = {
    "S3": [0, 1, 2],
    "S7": [0, 1, 2, 5, 7, 8, 9],
    "S16": [0, 1, 2, 5, 7, 8, 9, 10, 11, 12, 14, 15, 16, 17, 18, 19],
}
BUDGETS = (10, 30, 60, 120, 300, 600)
OUT = ROOT / "experiments" / "results" / "E12"
INF = float("inf")
UNLIMITED = 1e9


def factor_name(k: float) -> str:
    return "inf" if k == INF else f"x{k:g}"


def rank(task_id) -> float:
    """요청 id의 고정 해시를 [0, 1)로. u < M / POOL_SIZE이면 뽑는다. 그래서 M이 커지면 부분집합이 중첩된다."""
    return int(hashlib.md5(str(task_id).encode()).hexdigest()[:12], 16) / 16 ** 12


def grid(args) -> list[dict]:
    jobs = [dict(horizon_h=h, start_h=args.start, sats=s, M=m, power_factor=k)
            for h in args.horizons for s in args.sats for m in args.sizes for k in args.factors]
    for j in jobs:
        j.update(dt=args.dt, mip_time_limit=args.mip_time_limit, alns_time_limit=args.alns_time_limit,
                 threads=args.threads)
    # 풀은 계획 기간마다 한 번 읽는다. 같은 기간 안에서는 작은 칸부터
    order = list(LADDER)
    jobs.sort(key=lambda j: (j["horizon_h"], order.index(j["sats"]), j["M"], j["power_factor"]))
    return jobs


def key(job) -> str:
    return (f"{job['horizon_h']}h_s{job['start_h']}_{job['sats']}_M{job['M']}_P{factor_name(job['power_factor'])}"
            f"_dt{job['dt']:g}")


def make(pool, job):
    """풀 (위성 16대 전부)에서 위성과 요청을 골라 인스턴스를 만든다. 시간창 번호는 요청마다 다시 매긴다."""
    keep = set(LADDER[job["sats"]])
    tasks = []
    for t in pool.tasks:
        if rank(t.id) >= job["M"] / POOL_SIZE:
            continue
        ws = [w for w in t.windows if satellite_of(w) in keep]
        if ws:
            tasks.append(dataclasses.replace(
                t, windows=tuple(dataclasses.replace(w, index=i) for i, w in enumerate(ws))))
    k = job["power_factor"]
    power = UNLIMITED if k == INF else pool.power_per_orbit * k
    return dataclasses.replace(pool, tasks=tuple(tasks), power_per_orbit=power, name=key(job))


def stats(inst) -> dict:
    orbits = {w.orbit for t in inst.tasks for w in t.windows}
    shot_power = max(t.power for t in inst.tasks)
    cap = int(inst.power_per_orbit // shot_power) if inst.power_per_orbit < UNLIMITED else None
    supply = len(orbits) * cap if cap else None
    return dict(n_tasks=inst.n_tasks, n_windows=inst.n_windows, n_orbits=len(orbits), cap_per_orbit=cap,
                supply_shots=supply, demand_ratio=round(inst.n_tasks / supply, 3) if supply else None)


def max_rss_gb() -> float:
    """이 프로세스의 최대 메모리 (GB). 리눅스는 KB, macOS는 바이트 단위로 준다."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(rss / (2 ** 30 if sys.platform == "darwin" else 2 ** 20), 1)


def best_at(times, values, budgets=BUDGETS, offset: float = 0.0) -> dict:
    """(시각, 그때까지의 최고값) 기록에서 예산 T마다 T초까지 얻은 최고값. 아직 해가 없으면 None."""
    out = {}
    for T in budgets:
        vals = [v for t, v in zip(times, values) if t + offset <= T and v is not None]
        out[str(T)] = max(vals) if vals else None
    return out


# ---------- ALNS (병렬 프로세스) ----------
# fork는 macOS에서 멈춘다 (스레드가 있는 부모를 fork). spawn으로 띄우고, 인스턴스는 일꾼마다 한 번만 넘긴다.

_INST = None


def _init_worker(inst):
    global _INST
    _INST = inst


def _alns(task):
    seed, time_limit = task
    from aeos.alns import solve as alns_solve
    t0 = time.time()
    r = alns_solve(_INST, time_limit=time_limit, seed=seed)
    # 기록의 시각은 ALNS 시작부터 (탐욕 초기해 포함). 첫 반복 전의 초기해는 첫 반복 시각에 얻은 것으로 본다 (보수적)
    times, vals = list(r.history.get("time", [])), list(r.history.get("best", []))
    at = best_at(times, vals)
    at = {T: (v if float(T) <= time_limit else None) for T, v in at.items()}  # 돌리지 않은 예산은 비운다
    return dict(seed=seed, best=r.best_profit, initial=r.initial_profit, iterations=r.iterations,
                runtime=round(r.runtime, 1), feasible=r.evaluation.feasible, best_at=at,
                wall_s=round(time.time() - t0, 1), max_rss_gb=max_rss_gb())


def run_alns(inst, seeds: list[int], time_limit: float) -> list[dict]:
    with get_context("spawn").Pool(len(seeds), initializer=_init_worker, initargs=(inst,)) as p:
        return p.map(_alns, [(s, time_limit) for s in seeds])


# ---------- MIP ----------

def run_mip(inst, net, net_build_s: float, job: dict) -> dict:
    from aeos.mip import solve as mip_solve
    log = OUT / "gurobi_logs" / f"{key(job)}.log"
    log.unlink(missing_ok=True)
    trace: list = []
    r = mip_solve(inst, "conflict", dt=job["dt"], time_limit=job["mip_time_limit"], threads=job["threads"],
                  network=net, log_file=log, trace=trace)
    g = parse_file(log)
    offset = net_build_s + r.build_time  # 벽시계: 네트워크 + 모형 구성 + 풀이
    first = next((t for t, b, _ in trace if b is not None), None)
    bound = min((bd for _, _, bd in trace), default=r.bound)
    has_sol = r.objective == r.objective  # nan이면 해 없음
    return dict(
        best=r.objective if has_sol else None, bound=bound, mip_gap_pct=round(100 * r.gap, 3) if has_sol else None,
        status=r.status, solve_s=round(r.runtime, 1), model_build_s=round(r.build_time, 1),
        net_build_s=round(net_build_s, 1), n_vars=r.n_vars, n_constrs=r.n_constrs,
        feasible=r.evaluation.feasible if has_sol else None,
        first_incumbent_s=round(first + offset, 1) if first is not None else None,
        best_at=best_at([t for t, _, _ in trace], [b for _, b, _ in trace], offset=offset),
        trace=[(round(t + offset, 1), b, round(bd, 2)) for t, b, bd in trace],
        root_lp=g["root_lp"], root_intinf=g["root_intinf"], root_bound=g["root_bound"], bb_nodes=g["bb_nodes"],
        cuts=g["cuts"], max_rss_gb=max_rss_gb(),
    )


def rkey(k: str, method: str, seed=None) -> str:
    return f"{k}|{method}" + ("" if seed is None else f"|{seed}")


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", type=int, nargs="+", default=[12, 24, 48])
    ap.add_argument("--sats", nargs="+", default=list(LADDER), choices=list(LADDER))
    ap.add_argument("--sizes", type=int, nargs="+", default=[POOL_SIZE])
    ap.add_argument("--factors", type=float, nargs="+", default=[1])
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--dt", type=float, default=10.0)
    ap.add_argument("--mip-time-limit", type=float, default=600.0)
    ap.add_argument("--alns-time-limit", type=float, default=300.0)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-conflicts", type=float, default=1.5e8, help="충돌 제약이 이보다 많으면 MIP를 건너뛴다")
    ap.add_argument("--no-alns", action="store_true")
    ap.add_argument("--no-mip", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="풀지 않고 칸별 규모와 탐욕 값만")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    OUT = args.out
    OUT.mkdir(parents=True, exist_ok=True)
    missing = [p for p in POOL if not p.exists()]
    if missing:
        sys.exit(f"잘라 낸 데이터가 없다: {missing[0]}\n"
                 "python scripts/fetch_data.py output_s20 output_re_s20 && "
                 "python scripts/slice_data.py --end-h 48 output_s20 output_re_s20")
    res_path = OUT / ("dry_run.jsonl" if args.dry_run else "results.jsonl")
    started_path = OUT / "started.txt"

    done = set()
    if res_path.exists():
        for line in res_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done.add(rkey(r["key"], r["method"], r.get("seed")))
    # 시작했는데 결과가 없는 MIP = 지난번에 프로세스가 죽은 칸 (메모리 부족 등). 다시 돌리지 않고 기록만 남긴다
    crashed = set()
    if not args.dry_run and started_path.exists():
        crashed = {l.strip() for l in started_path.read_text().splitlines() if l.strip()} - done

    jobs = grid(args)
    print(f"칸 {len(jobs)}개, 이미 끝난 기록 {len(done)}줄, 지난번에 죽은 MIP {len(crashed)}개", flush=True)
    pool, pool_h = None, None
    with open(res_path, "a") as f:
        def emit(row):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()

        for i, job in enumerate(jobs, 1):
            k = key(job)
            base = dict(job, power_factor=factor_name(job["power_factor"]), key=k)
            need = [rkey(k, "greedy")]
            if not args.dry_run:
                need += [] if args.no_alns else [rkey(k, "ALNS", s) for s in range(args.seeds)]
                need += [] if args.no_mip else [rkey(k, "MIP")]
            if all(n in done for n in need):
                continue
            if pool_h != job["horizon_h"]:
                t0 = time.time()
                pool = None
                pool = load_eosbench_multi(POOL, satellites=LADDER["S16"], start_h=job["start_h"],
                                           end_h=job["start_h"] + job["horizon_h"])
                pool_h = job["horizon_h"]
                print(f"풀 읽기 {pool_h}h: 요청 {pool.n_tasks}건, {time.time() - t0:.0f}초", flush=True)
            inst = make(pool, job)
            st = stats(inst)
            t0 = time.time()
            net = build_network(inst, job["dt"])
            net_build_s = time.time() - t0
            n_conf = int(sum(net.conflicts(u).size for u in range(net.n_nodes)))
            base.update(st, n_nodes=net.n_nodes, n_conflicts=n_conf)
            print(f"[{i}/{len(jobs)}] {k} tasks={st['n_tasks']} orbits={st['n_orbits']} "
                  f"demand/supply={st['demand_ratio']} nodes={net.n_nodes} conflicts={n_conf:,}", flush=True)

            if rkey(k, "greedy") not in done:
                t0 = time.time()
                g = max((greedy_schedule(inst, kk) for kk in KEYS), key=lambda s: s.profit)
                emit(dict(base, method="greedy", best=g.profit, wall_s=round(time.time() - t0, 1)))
                print(f"    greedy {g.profit:.0f}", flush=True)
            if args.dry_run:
                continue

            todo = [s for s in range(args.seeds) if rkey(k, "ALNS", s) not in done]
            if not args.no_alns and todo:
                for r in run_alns(inst, todo, job["alns_time_limit"]):
                    emit(dict(base, method="ALNS", **r))
                    print(f"    ALNS seed={r['seed']} best={r['best']:.0f} @60={r['best_at']['60']} "
                          f"@300={r['best_at']['300']} iters={r['iterations']}", flush=True)

            mk = rkey(k, "MIP")
            if args.no_mip or mk in done:
                continue
            if mk in crashed:
                emit(dict(base, method="MIP", status="crashed"))
                print("    MIP CRASHED (지난 실행에서 프로세스 종료)", flush=True)
                continue
            if n_conf > args.max_conflicts:
                emit(dict(base, method="MIP", status="too_big"))
                print(f"    MIP too_big ({n_conf:,} > {args.max_conflicts:,.0f})", flush=True)
                continue
            with open(started_path, "a") as s:
                s.write(mk + "\n")
            t0 = time.time()
            try:
                row = run_mip(inst, net, net_build_s, job)
            except Exception as e:  # noqa: BLE001
                row = dict(status="failed", error=repr(e))
            emit(dict(base, method="MIP", wall_s=round(time.time() - t0, 1), **row))
            print(f"    MIP {row.get('status')} best={row.get('best')} bound={row.get('bound')} "
                  f"first={row.get('first_incumbent_s')}s @60={row.get('best_at', {}).get('60')} "
                  f"@300={row.get('best_at', {}).get('300')} build={row.get('model_build_s')}s "
                  f"rss={row.get('max_rss_gb')}GB {row.get('error', '')}", flush=True)
            del net
    print("ALLDONE", flush=True)


if __name__ == "__main__":
    main()
