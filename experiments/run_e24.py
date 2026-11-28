"""E24: LR-DP의 보폭 규칙 (굴절, θ0, 첫 보폭, CFM 굴절). 설계와 판정 기준은 experiment.md의 E24 기록.

    python experiments/run_e24.py --part 0 --parts 4    # 프로세스 4개를 동시에 (part 0~3), 각 1스레드
    python experiments/run_e24.py --list                 # 작업 목록과 나눈 결과만 보인다

결과는 experiments/results/E24/step_p<part>.jsonl. 끊기면 같은 명령을 다시 돌리면 끝난 줄은 건너뛴다.
--scale로 모든 시간 한도에 곱해 짧게 확인할 수 있다 (로컬 확인용).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
os.environ.setdefault("AEOS_CITIES", "fixed")

from run_e18 import DEFAULT, load  # noqa: E402  (AEOS_CITIES를 run_e12보다 먼저 정한다)
from run_e12 import best_at, max_rss_gb, stats  # noqa: E402
from run_e15 import min_at  # noqa: E402

OUT = ROOT / "experiments" / "results" / "E24"
INSTANCES = ((24, 0), (24, 24), (48, 0))
REFERENCE = {(24, 0): 14785.0, (24, 24): 14916.0, (48, 0): 16621.463911996918}  # E17 summary.json의 ub (실행 당시). 48h 0시는 2026-11-28에 16,170.78 (E24)로 고쳤다. 다시 돌린 실행과 비교할 수 있게 그대로 둔다
# 변형 이름 -> 기본값 (DEFAULT)에서 바꾸는 solve 인자. base는 두 번 돌려 시계 잡음을 잰다
PARTS = {"base": {}, "d09": {"deflect": 0.9}, "d09t05": {"deflect": 0.9, "theta0": 0.5},
         "first05": {"first_theta": 0.5}, "cfm": {"deflect_rule": "cfm"}}
VARIANTS = (("base", 0), ("base", 1), ("d09", 0), ("d09t05", 0), ("first05", 0), ("cfm", 0))  # (변형, 반복 번호)
BUDGETS = (60, 300)


def jobs() -> list[dict]:
    return [dict(horizon_h=h, start_h=s, variant=v, rep=k, time_limit=T)
            for (h, s) in INSTANCES for (v, k) in VARIANTS for T in BUDGETS]


def key(job) -> str:
    return f"{job['horizon_h']}h_s{job['start_h']}_{job['variant']}_r{job['rep']}_T{job['time_limit']}"


def split(all_jobs: list[dict], parts: int) -> list[list[dict]]:
    """긴 작업부터 가장 덜 찬 프로세스에 넣는다 (시간 한도 기준). 같은 프로세스 안에서는 인스턴스 순으로 돌려 읽기를 줄인다."""
    bins = [[] for _ in range(parts)]
    load_s = [0.0] * parts
    for job in sorted(all_jobs, key=lambda j: (-j["time_limit"], key(j))):
        i = min(range(parts), key=lambda b: (load_s[b], b))
        bins[i].append(job)
        load_s[i] += job["time_limit"]
    order = {inst: n for n, inst in enumerate(INSTANCES)}
    return [sorted(b, key=lambda j: (order[(j["horizon_h"], j["start_h"])], j["time_limit"], key(j))) for b in bins]


def run(job, inst, scale: float) -> dict:
    from aeos.lrdp import solve

    T = max(2.0, job["time_limit"] * scale)
    t0 = time.time()
    r = solve(inst, time_limit=T, threads=1, **{**DEFAULT, **PARTS[job["variant"]]})
    H = r.history
    ref = REFERENCE[(job["horizon_h"], job["start_h"])]
    mask = lambda d: {t: (v if float(t) <= T else None) for t, v in d.items()}  # noqa: E731
    return dict(
        key=key(job), **job, scale=scale, time_limit_s=T, reference_ub=ref,
        best=r.best_profit, upper_bound=r.upper_bound, feasible=r.evaluation.feasible, iterations=r.iterations,
        gap=100 * (ref - r.best_profit) / ref, ub_gap=100 * (r.upper_bound - ref) / ref,
        deflect_rule=H["deflect_rule"], first_theta=H["first_theta"], params={**DEFAULT, **PARTS[job["variant"]]}, n_nonpos=H["n_nonpos"], stopped_early=H["stopped_early"],
        best_at=mask(best_at(H["time"], H["lower"])), ub_at=mask(min_at(H["time"], H["upper"])),
        build_s=round(H["build_s"], 1), dp_s=round(H["dp_s"], 1), primal_s=round(H["primal_s"], 1),
        wall_s=round(time.time() - t0, 1), max_rss_gb=max_rss_gb(),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--scale", type=float, default=1.0, help="시간 한도에 곱한다 (짧은 확인용)")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    mine = split(jobs(), args.parts)[args.part]
    if args.list:
        for i, b in enumerate(split(jobs(), args.parts)):
            print(i, sum(j["time_limit"] for j in b), [key(j) for j in b])
        return
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / f"step_p{args.part}.jsonl"
    done = set()
    if out.exists():
        done = {json.loads(line)["key"] for line in out.read_text().splitlines() if line}
    cache = {}
    with out.open("a") as stream:
        for job in mine:
            if key(job) in done:
                continue
            inst_key = (job["horizon_h"], job["start_h"])
            if inst_key not in cache:
                cache.clear()
                cache[inst_key] = load(*inst_key, sats="S16")
            inst = cache[inst_key]
            row = run(job, inst, args.scale)
            row.update(stats(inst))
            print(json.dumps(row, ensure_ascii=False), file=stream, flush=True)
            print(row["key"], {k: row[k] for k in ("best", "upper_bound", "iterations", "gap", "ub_gap")},
                  flush=True)


if __name__ == "__main__":
    main()
