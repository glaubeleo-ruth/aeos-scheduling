"""E24 판정 (experiment.md의 미리 정한 기준). 사용: python experiments/summarize_e24.py experiments/results/E24"""
import json, sys
from pathlib import Path
from statistics import mean
R = [json.loads(l) for p in sorted(Path(sys.argv[1]).glob("step_p*.jsonl")) for l in p.read_text().splitlines() if l]
get = {(r["horizon_h"], r["start_h"], r["variant"], r["rep"], r["time_limit"]): r for r in R}
print(f"rows {len(R)}/36, 모두 가능: {all(r['feasible'] for r in R)}")
INST = ((24, 0), (24, 24), (48, 0))
VARIANTS = (("base", 0), ("base", 1), ("d09", 0), ("d09t05", 0), ("first05", 0), ("cfm", 0))
NAME = {"d09": "굴절 0.9", "d09t05": "굴절 0.9 + θ0 0.5", "first05": "첫 보폭 0.5배", "cfm": "CFM 굴절"}
f = lambda r, x, fmt="{:.3f}": fmt.format(r[x]) if r else "-"  # noqa: E731
print("인스턴스 | 변형 | 이익 60 / 300 | 갭 60 / 300 | 상한 (기준 대비 %) 60 / 300 | 반복 60 / 300")
for h, s in INST:
    for v, k in VARIANTS:
        a, b = get.get((h, s, v, k, 60)), get.get((h, s, v, k, 300))
        print(f"{h}h {s}시 | {v}_r{k} | {f(a,'best','{:.0f}')} / {f(b,'best','{:.0f}')} | {f(a,'gap')} / {f(b,'gap')} | "
              f"{f(a,'ub_gap','{:.2f}')} / {f(b,'ub_gap','{:.2f}')} | {f(a,'iterations','{}')} / {f(b,'iterations','{}')}")


def g(s, v, k, T, x):
    r = get.get((24, s, v, k, T))
    return r[x] if r else None


for T in (60, 300):
    for x, floor, label in (("gap", 0.05, "해 (갭)"), ("ub_gap", 0.10, "상한")):
        b0, b1 = [g(s, "base", 0, T, x) for s in (0, 24)], [g(s, "base", 1, T, x) for s in (0, 24)]
        if None in b0 + b1:
            print(f"{T}초 {label}: 기준 행이 아직 다 없다")
            continue
        noise = mean(abs(p - q) for p, q in zip(b0, b1))
        base = mean((p + q) / 2 for p, q in zip(b0, b1))
        th = max(floor, 2 * noise)
        print(f"\n{T}초 {label} (24h 두 인스턴스 평균): 기본 {base:.3f} (반복 {mean(b0):.3f} / {mean(b1):.3f}, 잡음 {noise:.3f}), "
              f"판정 폭 max({floor}, 2×잡음) = {th:.3f}%p")
        for v in ("d09", "d09t05", "first05", "cfm"):
            gv = [g(s, v, 0, T, x) for s in (0, 24)]
            if None in gv:
                print(f"  {NAME[v]}: 행이 아직 없다")
                continue
            d = mean(gv) - base
            verdict = "더 나쁘다" if d >= th else "더 낫다" if d <= -th else "차이 없음"
            print(f"  {NAME[v]}: {mean(gv):.3f} ({d:+.3f}%p) → {verdict}")
