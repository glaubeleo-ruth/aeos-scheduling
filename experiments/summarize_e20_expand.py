"""E20 확대 진단 판정 (experiment.md의 미리 정한 기준). 사용: python experiments/summarize_e20_expand.py experiments/results/E20"""
import json, sys
from pathlib import Path
from statistics import mean
D = Path(sys.argv[1]); TH = 0.05; EPS = 1e-6
def rows(mode):
    p = D / f"expand_{mode}.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines() if l] if p.exists() else []
pct = lambda x, r: 100 * x / r["initial"]
for mode in ("update", "fixed"):
    R = rows(mode)
    if not R: continue
    print(f"\n######## target={mode}  rows={len(R)}")
    get = {(r["start_h"], r["deflect"], r["rule"], r["scale"]): r for r in R}
    starts = sorted({r["start_h"] for r in R})
    # Q1
    print("Q1 기회 (초기 상한 대비 %), 배율 1 궤적의 분기 상태")
    win_hit = {}
    for s in starts:
        for d in (0.5, 0.9):
            r = get.get((s, d, "fixed", 1.0))
            if not r: continue
            ops = {c: pct(p["opportunity"], r) for c, p in r["probes"].items()}
            later = any(v >= TH for c, v in ops.items() if int(c) >= 5)
            win_hit[s] = win_hit.get(s, False) or later
            print(f"  {s}시 d{d}: " + "  ".join(f"#{c} {v:.3f}" for c, v in ops.items()), "| 5번째 이후 ≥0.05%:", later)
    n = sum(win_hit.values())
    verdict = ("반복 중 보폭 선택이 중요하다" if n >= 3 else "이득은 첫 갱신에 몰려 있다") if mode == "update" else "(참고: 판정은 갱신 목표로만)"
    print(f"  → 5번째 이후 기준을 넘은 구간 {n}/{len(win_hit)}:", verdict, "(4구간 모두 있어야 최종)" if len(win_hit) < 4 else "")
    # Q2
    for rule, scale, name in (("fixed", 0.5, "배율 0.5"), ("fixed", 2.0, "배율 2"), ("first", 0.5, "첫 보폭 0.5")):
        lower, diffs = 0, []
        for s in starts:
            for d in (0.5, 0.9):
                a, b = get.get((s, d, rule, scale)), get.get((s, d, "fixed", 1.0))
                if not (a and b) or "100" not in a["bounds"]: continue
                diff = pct(b["bounds"]["100"] - a["bounds"]["100"], b)
                diffs.append(diff); lower += diff > EPS
        if diffs:
            verdict = ""
            if name == "배율 0.5" and mode == "update":  # 판정은 갱신 목표로만 한다
                verdict = ("목표를 갱신해도 작은 보폭이 낫다" if lower >= 6 and mean(diffs) >= TH else
                           "파일럿의 결론은 고정 목표 때문이다" if lower <= 2 else "판정 보류")
            print(f"Q2 100호출: {name}가 배율 1보다 낮은 조합 {lower}/{len(diffs)}, 평균 차이 {mean(diffs):+.3f}% (양수 = 더 낮음) {verdict}")
    # 상한·목표 표
    print("상한 (초기 대비 %) 100 / 600호출, 목표")
    for s in starts:
        for d in (0.5, 0.9):
            cells, last = [], None
            for rule, scale in (("fixed", 0.5), ("fixed", 1.0), ("fixed", 2.0), ("first", 0.5)):
                r = get.get((s, d, rule, scale))
                if r:
                    last = r
                    b = r["bounds"]; cells.append(f"{rule[0]}{scale}: {pct(b.get('100', float('nan')), r):.2f}/{pct(b.get('600', float('nan')), r):.2f} t{r['targets'].get('600', r['targets'].get('100'))}")
            if not cells:
                continue
            r = last
            print(f"  {s}시 d{d} init {r['initial']:.0f} start_t {r['start_target']:.0f} | " + " | ".join(cells))
    # Q3
    tie_u = tie_v = tot = 0
    for r in R:
        for p in r["probes"].values():
            u, v = list(p["immediate"].values()), list(p["immediate_value"].values())
            tot += 1; tie_u += max(u) - min(u) <= EPS; tie_v += max(v) - min(v) <= EPS
    print(f"Q3 분기 상태 {tot}개: 최고 상한 감소가 세 행동 모두 같음 {tie_u}, DP 값 L이 세 행동 모두 같음 {tie_v}")
