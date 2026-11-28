"""E23 판정 (experiment.md의 미리 정한 기준). 사용: python experiments/summarize_e23.py experiments/results/E23"""
import json, sys
from pathlib import Path
from statistics import mean
R = [json.loads(l) for p in sorted(Path(sys.argv[1]).glob("dt_p*.jsonl")) for l in p.read_text().splitlines() if l]
get = {(r["horizon_h"], r["start_h"], r["variant"], r["rep"], r["time_limit"]): r for r in R}
print(f"rows {len(R)}/30, 모두 가능: {all(r['feasible'] for r in R)}")
INST = ((24, 0), (24, 24), (48, 0))
VARIANTS = (("dt5", 0), ("dt10", 0), ("dt10", 1), ("dt20", 0), ("dt30", 0))
f = lambda r, x, fmt="{:.3f}": fmt.format(r[x]) if r else "-"  # noqa: E731
print("인스턴스 | 변형 | 노드 | 이익 60 / 300 | 갭 60 / 300 | 상한 (기준 대비 %) 60 / 300 | 반복 60 / 300 | DP 초 60 / 300 | 메모리 GB")
for h, s in INST:
    for v, k in VARIANTS:
        a, b = get.get((h, s, v, k, 60)), get.get((h, s, v, k, 300))
        print(f"{h}h {s}시 | {v}_r{k} | {f(a or b,'n_nodes','{}')} | {f(a,'best','{:.0f}')} / {f(b,'best','{:.0f}')} | "
              f"{f(a,'gap')} / {f(b,'gap')} | {f(a,'ub_gap','{:.2f}')} / {f(b,'ub_gap','{:.2f}')} | "
              f"{f(a,'iterations','{}')} / {f(b,'iterations','{}')} | {f(a,'dp_s','{:.1f}')} / {f(b,'dp_s','{:.1f}')} | "
              f"{f(b or a,'max_rss_gb','{:.1f}')}")


def g(s, v, k, T, x="gap"):
    r = get.get((24, s, v, k, T))
    return r[x] if r else None


better = []
for T in (60, 300):
    b0, b1 = [g(s, "dt10", 0, T) for s in (0, 24)], [g(s, "dt10", 1, T) for s in (0, 24)]
    if None in b0 + b1:
        print(f"{T}초: 기준 행이 아직 다 없다")
        continue
    noise = mean(abs(x - y) for x, y in zip(b0, b1))
    base = mean((x + y) / 2 for x, y in zip(b0, b1))
    th = max(0.05, 2 * noise)
    print(f"\n{T}초 (24h 두 인스턴스 평균): Δt 10초 갭 {base:.3f} (반복 {mean(b0):.3f} / {mean(b1):.3f}, 잡음 {noise:.3f}), "
          f"판정 폭 max(0.05, 2×잡음) = {th:.3f}%p")
    for v in ("dt5", "dt20", "dt30"):
        gv = [g(s, v, 0, T) for s in (0, 24)]
        if None in gv:
            print(f"  {v}: 행이 아직 없다")
            continue
        d = mean(gv) - base
        verdict = "더 나쁘다" if d >= th else "더 낫다" if d <= -th else "차이 없음"
        if verdict == "더 낫다":
            better.append(f"{v} {T}초")
        print(f"  Δt {v[2:]}초: 갭 {mean(gv):.3f} ({d:+.3f}%p) → {verdict}")
if len(R) == 30:
    print("\n종합:", "10초가 적절하다" if not better else "10초보다 나은 Δt가 있다: " + ", ".join(better))
