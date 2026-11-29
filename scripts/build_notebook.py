"""보고서 마크다운 (report/report_AB.md)을 제출용 노트북 (report/report_AB.ipynb)으로 바꾼다.

본문은 소절마다 마크다운 셀 하나로 옮기고, 소절 끝에 코드 셀을 넣는다. 코드 셀은 두 종류다.
- 작은 인스턴스 (12시간, 위성 3대, D.3에서 Gurobi가 최적을 증명한 칸)를 이 노트북에서 직접 푼다
- 주 실험 (Colab에서 잰 것)은 experiments/results/의 기록을 읽어 표로 다시 만든다

    python scripts/build_notebook.py                  # 노트북을 만든다 (실행 전)
    jupyter nbconvert --to notebook --execute --inplace report/report_AB.ipynb
    python scripts/build_notebook.py --html           # 실행한 노트북을 보고서 모양의 HTML로 (report/report_AB_notebook.html)

HTML은 pandoc의 ipynb 리더로 노트북을 읽어, 보고서 (report/build.sh)와 같은 스타일·표지·목차·캡션 필터에 notebook.lua
(코드 셀 접기)와 notebook.css를 더해 만든다. 코드는 "코드 보기"로 접혀 있고 출력 (표, 그림)은 펼쳐져 있다.
"""
from __future__ import annotations

import argparse
import base64
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "report" / "report_AB.md"
OUT = ROOT / "report" / "report_AB.ipynb"

# ---------------------------------------------------------------- 코드 셀 (소절 제목 -> 그 소절 끝에 넣을 셀들)

SETUP = r'''# 실행 환경. 해법은 저장소의 src/aeos, 실험 스크립트와 기록은 experiments/에 있다.
import sys, os, json, time, inspect
from pathlib import Path

ROOT = Path.cwd().resolve()
ROOT = ROOT.parent if ROOT.name in ("report", "notebooks") else ROOT
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments")]
os.environ.setdefault("AEOS_CITIES", "fixed")  # 도시 시간창을 다시 계산한 데이터 (E17부터의 모든 결과)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

plt.rcParams.update({"font.family": "AppleGothic", "axes.unicode_minus": False, "figure.dpi": 110})
pd.set_option("display.precision", 3)
RES = ROOT / "experiments" / "results"


def rows(path):
    """실험 기록 (jsonl) 한 파일을 읽는다."""
    return [json.loads(line) for line in open(path) if line.strip()]


def show_source(obj, first=None, last=None):
    """해법 코드의 일부를 보여 준다 (줄 범위를 주면 그 부분만)."""
    lines = inspect.getsource(obj).splitlines()
    print("\n".join(lines[first:last]))


E17_REF = {f"{d['k'][0]}h {d['k'][1]}시": d["ub"] for d in json.loads((RES / "E17" / "summary.json").read_text())}
print("Python", sys.version.split()[0], "| numpy", np.__version__, "| pandas", pd.__version__)'''

CELLS: dict[str, list[str]] = {
    "A.4 데이터셋": [r'''# 작은 인스턴스 (12시간, 위성 3대)를 EOS-Bench 파일에서 직접 읽는다. D.3에서 Gurobi가 최적 (2,289)을 증명한 칸이다.
from run_e18 import load, drop_satellite
from aeos.instance import satellite_of

t0 = time.time()
small = load(12, 0, sats="S3")
print(f"읽은 시간 {time.time() - t0:.1f}초")
print(f"요청 {small.n_tasks:,}건, 시간창 {small.n_windows:,}개, 계획 기간 {small.horizon / 3600:.0f}시간")
sats = sorted({satellite_of(w) for t in small.tasks for w in t.windows})
print("위성 번호:", sats)

# 요청 하나의 실제 값 (우선순위, 촬영 시간, 시간창과 그 안의 자세 각도)
t = max(small.tasks, key=lambda t: len(t.windows))
w = t.windows[0]
print(f"\n요청 {t.id}: 우선순위 {t.priority:g}, 촬영 시간 {t.duration:g}초, 시간창 {len(t.windows)}개")
print(f"  첫 시간창: 위성 {satellite_of(w)}, 궤도 {w.orbit}, {w.start:.0f}~{w.end:.0f}초, "
      f"시작 자세 (roll, pitch, yaw) = {tuple(round(a, 1) for a in w.attitude(w.start))}")''',
                     r'''# 주 실험의 인스턴스 9개 (B.1의 표). 규모는 실험 기록 (E17, Colab)에서 읽는다.
e17 = rows(RES / "E17" / "results.jsonl")
inst = (pd.DataFrame([r for r in e17 if r["method"] == "greedy"])
        .assign(인스턴스=lambda d: d.horizon_h.astype(str) + "h " + d.start_h.astype(str) + "시")
        [["인스턴스", "n_tasks", "n_windows", "n_orbits", "supply_shots", "demand_ratio"]]
        .rename(columns={"n_tasks": "요청", "n_windows": "시간창", "n_orbits": "궤도", "supply_shots": "찍을 수 있는 장수",
                         "demand_ratio": "수요/공급"}))
display(inst.set_index("인스턴스"))'''],
    "A.6 네트워크로 표현하기": [r'''# 촬영 기회 네트워크를 만든다. 노드 = (요청, 시간창, 시작 시각), 시작 시각은 시간창 안에서 Δt = 10초 간격.
from aeos.network import build_network

t0 = time.time()
net = build_network(small, dt=10.0)
print(f"노드 {net.n_nodes:,}개 ({time.time() - t0:.1f}초), 전환 시간의 상한 τ_max = {net.tau_max:.1f}초")
# 간선은 따로 만들지 않는다. 노드 u 다음에 올 수 있는 노드는 "가까운" 후보만 전환 시간을 계산하고,
# τ_max보다 멀리 떨어진 노드는 언제나 이을 수 있다 (C.3).
u = int(np.argmax(net.profit))
near = net.near_successors(u)
lo, far = net._split(u)
print(f"노드 {u}: 요청 {small.tasks[net.task[u]].id}, {net.start[u]:.0f}~{net.end[u]:.0f}초, 이익 {net.profit[u]:g}")
print(f"  전환 시간을 계산한 가까운 후보 {far - lo}개 중 이을 수 있는 것 {near.size}개, 그 뒤 {net.n_nodes - far:,}개는 언제나 이을 수 있다")''',
                                 r'''# 네트워크를 만드는 코드 (src/aeos/network.py)
from aeos import network
show_source(network.build_network)'''],
    "A.7 수리 모형": [r'''# 수리 모형의 제약을 그대로 검사하는 평가기 (src/aeos/evaluate.py). 이 프로젝트의 모든 해는 이 함수로 다시 검사한 뒤 보고한다.
from aeos import evaluate as ev_mod
show_source(ev_mod.evaluate)'''],
    "B.4 규모를 키우면 시간 예산 안에 해를 내지 못한다": [r'''# 규모 사다리 (E12·E13, Colab): 위성 수 × 계획 기간 9칸에서 Gurobi와 ALNS의 300초 해를 비교한 기록
e12 = rows(RES / "E12" / "results.jsonl")
size = (pd.DataFrame([r for r in e12 if r["method"] == "greedy"])
        [["horizon_h", "sats", "n_tasks", "n_windows", "n_nodes", "n_conflicts", "demand_ratio"]]
        .rename(columns={"horizon_h": "기간 (h)", "sats": "위성", "n_tasks": "요청", "n_windows": "시간창", "n_nodes": "노드",
                         "n_conflicts": "충돌 쌍", "demand_ratio": "수요/공급"}))
display(size.set_index(["기간 (h)", "위성"]))'''],
    "B.5 주 문제에서 Gurobi가 시간을 쓰는 곳": [r'''# 주 문제 (24시간, 위성 16대)에서 Gurobi가 시간을 쓴 곳 (E17 기록, 8스레드, 1200초)
g = pd.DataFrame([r for r in e17 if r["method"] == "GRB" and r["horizon_h"] == 24])
g["인스턴스"] = "24h " + g.start_h.astype(str) + "시"
g["모형 만들기+전처리 (초)"] = g.model_build_s + g.presolve_s
display(g.set_index("인스턴스")[["n_constrs", "모형 만들기+전처리 (초)", "first_incumbent_s", "max_rss_gb", "best", "bound", "mip_gap_pct"]]
        .rename(columns={"n_constrs": "제약 수", "first_incumbent_s": "첫 해 (초)", "max_rss_gb": "메모리 (GB)",
                         "best": "1200초 해", "bound": "상한", "mip_gap_pct": "MIP 갭 (%)"}))''',
                                          r'''# Gurobi 로그에 찍힌 갭의 변화 (E17 gurobi_logs). 로그 시각에 모형 구성까지의 시간 (first_incumbent_s)을 더해 벽시계로 바꾼다
import re
LINE = re.compile(r"\s(\d+\.\d+|-)\s+(\d+\.\d+)\s+(\d+\.\d+)%\s+\S+\s+(\d+)s$")  # ... 최선해  상한  갭%  ...  시각s

def log_gap(start_h):
    f = RES / "E17" / "gurobi_logs" / f"24h_s{start_h}_S16_M3000_Px1_dt10_clique_start.log"
    off = g.set_index("start_h").first_incumbent_s[start_h]
    out = []
    for line in open(f):
        m = LINE.search(line)
        if m:
            out.append((int(m.group(4)) + off, float(m.group(1)), float(m.group(2)), float(m.group(3))))
    return pd.DataFrame(out, columns=["시각 (초)", "최선해", "Gurobi 상한", "로그 갭 (%)"])

summ = []
for s in sorted(g.start_h):
    L = log_gap(s)
    below = L[L["로그 갭 (%)"] < 1].iloc[0]
    summ.append({"인스턴스": f"24h {s}시", "첫 갭이 찍힌 시각 (초)": L.iloc[0]["시각 (초)"], "첫 갭 (%)": L.iloc[0]["로그 갭 (%)"],
                 "1% 안에 든 시각 (초)": below["시각 (초)"], "끝의 갭 (%)": L.iloc[-1]["로그 갭 (%)"]})
display(pd.DataFrame(summ).set_index("인스턴스").round(2))
print("24h 0시 로그 (갭이 바뀐 줄만):")
L0 = log_gap(0)
display(L0[L0["로그 갭 (%)"].diff() != 0].round(2).set_index("시각 (초)"))'''],
    "C.2 전체 구조": [r'''# LR-DP 본체 (src/aeos/lrdp.py의 solve). 가격 반복 부분만 보인다
from aeos import lrdp
src = inspect.getsource(lrdp.solve).splitlines()
a = next(i for i, s in enumerate(src) if "while time.time() < lag_end" in s)
b = next(i for i, s in enumerate(src) if "finally:" in s)
print("\n".join(src[a:b]))'''],
    "C.3 연산자와 이동": [r'''# 연산자 1: 위성별 경로 DP의 핵심 (src/aeos/path_dp.py, numba로 컴파일). 상태는 (노드, 그 궤도에서 몇 번째 촬영인가)
from aeos import path_dp
print(inspect.getsource(path_dp._dp.py_func))''',
                           r'''# 연산자 2: DP 해의 평균 x̄를 실제 일정으로 바꾸는 삽입 이동과 탐욕 채우기 (src/aeos/lrdp.py)
show_source(lrdp._place)
print()
show_source(lrdp.round_average)'''],
    "C.4 파라미터와 종료 조건": [r'''# 파라미터를 하나씩 바꾼 60초 갭 (E18 A, Colab 1스레드). C.4 표와 같은 기록
ab = pd.DataFrame(rows(RES / "E18" / "ablation.jsonl"))
ab["60초 해"] = [r["60"] for r in ab.best_at]  # 기본값 줄은 300초 실행에서 60초 시점을 읽는다 (보고서와 같음)
ab["갭 (%)"] = [100 * (E17_REF[i.replace("_s", " ") + "시"] - b) / E17_REF[i.replace("_s", " ") + "시"] for i, b in zip(ab.instance, ab["60초 해"])]
display(ab.pivot_table(index="config", columns="instance", values="갭 (%)").assign(평균=lambda d: d.mean(axis=1)).sort_values("평균"))'''],
    "D.1 탐색 과정": [r'''# 작은 인스턴스를 LR-DP (기본값, 1스레드)로 20초 동안 직접 풀고, 반복마다 상한과 가능해를 그린다 (그림 13의 작은 판)
from aeos.lrdp import solve
from run_e18 import DEFAULT

res = solve(small, time_limit=20, threads=1, network=net, **DEFAULT)
H = res.history
print(f"반복 {res.iterations}번, 가능해 {res.best_profit:,.0f}, 상한 {res.upper_bound:,.1f}, 자체 갭 {100 * res.gap:.2f}%, "
      f"평가기 확인: {'가능' if res.evaluation.feasible else '불가능'}")

it = np.arange(len(H["time"]))
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
L = np.array([np.nan if v is None else v for v in H["L"]], dtype=float)
ax[0].plot(it, L, color="#bbb", lw=1, label="그 반복의 L (DP 값)")
ax[0].plot(it, np.array([np.nan if v is None else v for v in H["upper"]], dtype=float), lw=2, label="상한 (가장 낮은 L)")
ax[0].plot(it, H["lower"], lw=2, label="최선 가능해")
ax[0].axhline(2289, color="k", ls="--", lw=1, label="Gurobi 최적 2,289 (E18 B)")
ax[0].set_ylim(2200, 2600); ax[0].set_xlabel("반복"); ax[0].set_ylabel("이익"); ax[0].legend(fontsize=8)
ax[1].plot(it[1:], H["dup_tasks"][1:], label="두 번 이상 찍힌 요청")
ax[1].plot(it[1:], H["over_orbits"][1:], label="10장을 넘긴 궤도")
ax[1].set_xlabel("반복"); ax[1].set_ylabel("DP 해의 위반 수"); ax[1].legend(fontsize=8)
fig.tight_layout(); plt.show()'''],
    "D.2 정확해법, ALNS와의 비교 (주 문제)": [r'''# 주 비교 (E17, Colab): 인스턴스 9개, 60·300초 갭 (기준 상한 대비 %). 48시간은 기준 상한이 약해 값으로 비교한다
def at(r, T):
    v = (r.get("best_at") or {}).get(str(T)) if r else None  # 48시간 Gurobi는 메모리 초과로 기록이 없다
    return np.nan if v is None else v

table = []
for k, ref in E17_REF.items():
    h, s = k.split("h ")
    rs = [r for r in e17 if r["horizon_h"] == int(h) and r["start_h"] == int(s[:-1])]
    alns = [r for r in rs if r["method"].startswith("ALNS")]
    lr = next(r for r in rs if r["method"] == "LRDP-1")
    grb = next((r for r in rs if r["method"] == "GRB"), None)
    row = {"인스턴스": k}
    for T in (60, 300):
        row[f"ALNS {T}"] = np.mean([at(r, T) for r in alns])
        row[f"LR-DP {T}"] = at(lr, T)
        row[f"Gurobi {T}"] = at(grb, T)
    row["기준 상한"] = ref
    table.append(row)
t = pd.DataFrame(table).set_index("인스턴스")
gap = t.drop(columns="기준 상한").apply(lambda c: 100 * (t["기준 상한"] - c) / t["기준 상한"])
print("24시간 6개 평균 갭 (%):")
g24 = gap[gap.index.str.startswith("24h")]
display(g24.mean().to_frame("평균 갭 (%)").T)
print(f"Gurobi는 60초에 해가 있는 인스턴스가 {g24['Gurobi 60'].notna().sum()}/6개라, 60초 평균은 그 하나의 값이다")
print("인스턴스별 해 (값):")
display(t.round(1))'''],
    "D.3 정확해법으로 풀리는 규모에서 최적해와 비교": [r'''# 최적이 증명된 작은 칸 6개 (E18 B, Colab). 위에서 직접 푼 12h S3 20초 해도 함께 비교한다
ex = pd.DataFrame(rows(RES / "E18" / "exact.jsonl"))
opt = ex[ex.method == "GRB"].set_index("cell")[["n_nodes", "best", "solve_s", "status"]]
for T in (60, 300):
    lr = ex[(ex.method == "LRDP-1") & (ex.time_limit == T)].set_index("cell")["best"]
    opt[f"LR-DP {T}초 갭 (%)"] = 100 * (opt.best - lr) / opt.best
display(opt.rename(columns={"n_nodes": "노드", "best": "Gurobi 최적", "solve_s": "증명 시간 (초)", "status": "상태"}))''',
                                         r'''# D.1에서 이 노트북이 직접 푼 12h S3 해를 Gurobi가 증명한 최적 (2,289)과 비교한다
print(f"이 노트북에서 푼 12h S3 (LR-DP 20초, 이 컴퓨터): {res.best_profit:,.0f}, 최적 2,289 대비 갭 {100 * (2289 - res.best_profit) / 2289:.2f}%. "
      f"자체 상한 {res.upper_bound:,.1f}: 이익이 정수이므로 Gurobi 없이도 최적은 {int(res.upper_bound):,} 이하임을 안다")'''''],
    "D.4 해 분석: 이 일정은 합리적인가": [r'''# 직접 푼 작은 인스턴스의 해를 뜯어본다: 위성·궤도별 촬영 수, 찍은 요청과 버린 요청의 우선순위
sol = res.solution
by_task = {t.id: t for t in small.tasks}
taken = {o.task_id for o in sol.observations}
win = {(o.task_id, o.window): by_task[o.task_id].windows[o.window] for o in sol.observations}
df = pd.DataFrame([dict(위성=satellite_of(win[o.task_id, o.window]), 궤도=win[o.task_id, o.window].orbit,
                        우선순위=by_task[o.task_id].priority, 시작=o.start) for o in sol.observations])
per_orbit = df.groupby(["위성", "궤도"]).size()
print(f"촬영 {len(df)}장, 궤도당 촬영 수 최대 {per_orbit.max()}장 (한도 10장), 10장을 다 쓴 궤도 {int((per_orbit == 10).sum())}/{per_orbit.size}개")
pri = pd.DataFrame({"찍음": pd.Series([t.priority for t in small.tasks if t.id in taken]).value_counts(),
                    "버림": pd.Series([t.priority for t in small.tasks if t.id not in taken]).value_counts()}).fillna(0).astype(int)
pri.index.name = "우선순위"
display(pri.sort_index(ascending=False).T)
e = res.evaluation
print(f"평가기: 가능 {e.feasible}, 이익 {e.profit:,.0f}, 찍은 요청 {e.n_observed}/{small.n_tasks} (TCR {100 * e.completion_rate:.1f}%), 위반 {len(e.violations)}건")'''],
    "D.5 시나리오 분석": [r'''# 작은 인스턴스에서 시나리오 하나를 직접 돌린다: 위성 하나 (가장 많이 찍은 위성)가 계획 시작부터 고장
fail = int(df["위성"].value_counts().idxmax())
small_fail = drop_satellite(small, fail)
from aeos.evaluate import evaluate
from aeos.instance import Solution
keep = Solution([o for o in sol.observations if satellite_of(win[o.task_id, o.window]) != fail])
# 남은 촬영은 시간창 번호를 고장 뒤 인스턴스에 맞춰 다시 붙인다
remap = {}
for t_new in small_fail.tasks:
    old = by_task[t_new.id]
    for i, w in enumerate(t_new.windows):
        j = next(j for j, w0 in enumerate(old.windows) if w0.start == w.start and w0.orbit == w.orbit)
        remap[(t_new.id, j)] = i
keep = Solution([type(o)(o.start, o.task_id, remap[(o.task_id, o.window)]) for o in keep.observations])
ev_keep = evaluate(small_fail, keep)
re = solve(small_fail, time_limit=10, threads=1, **DEFAULT)
print(f"고장 위성 {fail}: 기존 계획 {res.best_profit:,.0f}")
print(f"  그 위성의 촬영만 빼기: {ev_keep.profit:,.0f} ({ev_keep.profit - res.best_profit:+,.0f}), 가능: {ev_keep.feasible}")
print(f"  10초 재계획 (LR-DP):  {re.best_profit:,.0f} ({re.best_profit - res.best_profit:+,.0f}), "
      f"잃은 이익 중 {100 * (re.best_profit - ev_keep.profit) / max(1e-9, res.best_profit - ev_keep.profit):.0f}% 회복")
print(f"작은 인스턴스는 요청이 찍을 수 있는 장수의 {small.n_tasks / 240:.1f}배이고 남은 두 위성의 궤도도 이미 거의 다 차 있어 "
      "(위 D.4: 24개 중 23개가 10장), 고장 위성의 요청을 옮길 자리가 없다. 수요/공급이 1.13인 주 문제에서는 같은 재계획이 잃은 이익의 52%를 되찾았다 (아래 표)")''',
                          r'''# 주 문제 (24h 0시)의 시나리오 세 가지 (E18 C, Colab, LR-DP 60초)
sc = pd.DataFrame(rows(RES / "E18" / "scenario.jsonl"))
display(sc[["scenario", "method", "time_limit", "best", "shots", "n_tasks", "demand_ratio"]]
        .rename(columns={"scenario": "시나리오", "method": "비교", "time_limit": "시간 (초)", "best": "이익", "shots": "촬영",
                         "n_tasks": "요청", "demand_ratio": "수요/공급"}))'''],
    "D.6 휴리스틱과 MIP를 함께 쓰기": [r'''# E19 (Colab): LR-DP 해를 Gurobi 시작해로 (warm), 60초 뒤 구간 MIP (fix-and-optimize)
warm = pd.DataFrame(rows(RES / "E19" / "warm.jsonl"))
display(warm[["instance", "method", "start_value", "best", "bound", "status", "solve_s"]])
fo = pd.DataFrame(rows(RES / "E19" / "fixopt.jsonl"))
fo["갭 (%)"] = [100 * (E17_REF[i.replace("_s", " ") + "시"] - b) / E17_REF[i.replace("_s", " ") + "시"] for i, b in zip(fo.instance, fo.best)]
display(fo.pivot_table(index="instance", columns="arm", values="갭 (%)").round(3))'''],
}

INTRO = """**이 노트북의 구성.** 보고서 본문 (마크다운 셀) 사이에 코드 셀을 넣었다. 코드 셀은 두 가지다.

- **직접 실행:** 정확해법으로 최적이 증명되는 작은 인스턴스 (12시간, 위성 3대, 요청 2,065건)를 이 노트북에서 읽고, 네트워크를 만들고, LR-DP로 풀고 (D.1), 해를 분석하고 (D.4), 위성 고장 시나리오를 돌린다 (D.5). 해법 코드의 핵심 (네트워크, 위성별 경로 DP, LR-DP 반복, 반올림, 평가기)도 셀에 보인다.
- **기록 읽기:** 보고서의 비교 수치는 Google Colab CPU 세션 (8코어, 50GB)에서 `experiments/run_*.py`로 잰 것이다. 주 문제 (24시간, 위성 16대)는 Gurobi가 36GB 넘는 메모리와 20분을 쓰므로, 그 기록 (`experiments/results/`)을 읽어 표로 다시 만든다.

HTML 판에서는 코드가 "코드 보기"로 접혀 있고 실행 결과 (표, 그림, 짧은 출력)만 펼쳐져 있다. 해법 코드는 `src/aeos/`, 실험마다 미리 정한 판정 기준과 결과는 `experiment.md`에 있다."""


# ---------------------------------------------------------------- 마크다운 변환

# HTML·PDF 판 (pandoc)을 가리키는 문장을 노트북에 맞게 바꾼다 (원문 report_AB.md는 그대로)
NOTEBOOK_TEXT = [
    ("\nPDF 판에는 마지막 장면을 싣는다.", ""),
    (" HTML 판은 애니메이션이고, PDF 판에는 시간창 장면을 싣는다.", ""),
    (" HTML 판은 애니메이션이고, PDF 판에는 마지막 반복을 싣는다.", ""),
    (" HTML 판은 애니메이션이고, PDF 판에는 하루가 끝난 장면을 싣는다.", ""),
    ("탐색 과정 그림 (그림 12, 13)만 노트북에서 기록했다", "탐색 과정 그림 (그림 12, 13)만 맥북에서 기록했다"),
    ("- 보고서는 `bash report/build.sh`로 만든다 (HTML과 PDF). HTML 판의 그림 2~4, 12는 애니메이션이고, PDF 판에는 그중 한 장면을 싣는다",
     "- 이 노트북은 보고서 원문 (`report/report_AB.md`)에서 `python scripts/build_notebook.py`로 만들고, `jupyter nbconvert`로 실행한 뒤 HTML로 바꾼다. "
     "그림 2~4, 12는 애니메이션이다"),
]

def convert(md: str) -> str:
    """pandoc 전용 문법을 주피터 마크다운으로 바꾼다."""
    md = re.sub(r"\s*\{\.[^}]*\}", "", md)  # {.photo}, {.no-toc .summary}
    md = re.sub(r'<img class="print-only[^>]*>\n?', "", md)  # PDF용 정지 그림은 뺀다 (노트북은 애니메이션)
    md = re.sub(r'<img class="screen-only[^"]*" src="([^"]+)" alt="([^"]+)">', r"![\2](\1)", md)
    md = re.sub(r"^(그림|사진) (\d+)\.", r"**\1 \2.**", md, flags=re.M)  # 캡션 문단의 머리
    return md.strip()


MIME = {".png": "image/png", ".gif": "image/gif", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}


def md_cell(md: str):
    """마크다운 셀. 본문의 그림은 셀 첨부로 넣어 .ipynb 하나만으로 그림이 보이게 한다."""
    att = {}

    def attach(m):
        alt, path = m.group(1), m.group(2)
        f = (SRC.parent / path).resolve()
        name = f.name
        att[name] = {MIME[f.suffix.lower()]: base64.b64encode(f.read_bytes()).decode()}
        return f"![{alt}](attachment:{name})"

    md = re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", attach, md)
    cell = nbf.v4.new_markdown_cell(md)
    if att:
        cell.attachments = att
    return cell


def main():
    text = SRC.read_text()
    front, body = re.match(r"^---\n(.*?)\n---\n(.*)$", text, re.S).groups()
    for old, new in NOTEBOOK_TEXT:
        if body.count(old) != 1:
            raise SystemExit(f"바꿀 문장을 찾지 못함: {old[:40]}")
        body = body.replace(old, new)
    meta = dict(re.findall(r'^([\w-]+): "([^"]*)"', front, re.M))
    title = (f"# {meta['report-title']}\n\n**{meta['subtitle']}**\n\n"
             f"{meta['kind']} · {meta['course']} · {meta['author']} ({meta['student-id']}) · {meta['date']}")

    nb = nbf.v4.new_notebook()
    nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}}
    cells = [nbf.v4.new_markdown_cell(title)]
    used = set()
    # ## 또는 ### 제목에서 나눈다 (코드 블록 안의 #은 제목이 아니다)
    parts, cur, in_code = [], [], False
    for line in body.splitlines():
        if line.startswith("```"):
            in_code = not in_code
        if not in_code and re.match(r"^#{2,3} ", line) and cur:
            parts.append("\n".join(cur))
            cur = []
        cur.append(line)
    parts.append("\n".join(cur))
    for part in parts:
        md = convert(part)
        if not md:
            continue
        cells.append(md_cell(md))
        head = re.match(r"^#{2,3} (.*)", md)
        key = head.group(1).strip() if head else None
        if key == "요약":  # 요약 다음에 노트북 구성 설명과 실행 환경 셀
            cells += [nbf.v4.new_markdown_cell(INTRO), nbf.v4.new_code_cell(SETUP)]
        for code in CELLS.get(key, []):
            cells.append(nbf.v4.new_code_cell(code))
            used.add(key)
    missing = set(CELLS) - used
    if missing:
        raise SystemExit(f"제목을 찾지 못한 코드 셀: {missing}")
    nb.cells = cells
    nbf.write(nb, OUT)
    print(f"만듦: {OUT.relative_to(ROOT)} (셀 {len(cells)}개, 코드 셀 {sum(c.cell_type == 'code' for c in cells)}개)")


def html():
    """실행한 노트북을 보고서와 같은 모양의 HTML로 바꾼다 (pandoc 3 이상)."""
    rep = ROOT / "report"
    front = re.match(r"^---\n(.*?)\n---\n", SRC.read_text(), re.S).group(1)
    title = re.search(r'^report-title: "([^"]*)"', front, re.M).group(1)
    with tempfile.TemporaryDirectory() as tmp:
        meta = Path(tmp) / "meta.yaml"
        meta.write_text(front + "\n")
        web = Path(tmp) / "web.html"
        web.write_text("<script>\n" + (rep / "web.js").read_text() + "\n</script>\n")
        cmd = ["pandoc", OUT.name, "--from", "ipynb-implicit_figures", "--to", "html5", "--standalone", "--embed-resources",
               "--mathml", "--lua-filter", "notebook.lua", "--lua-filter", "caption.lua", "--lua-filter", "cover.lua",
               "--css", "report.css", "--css", "notebook.css", "--include-after-body", str(web),
               "--metadata-file", str(meta), "--metadata", f"pagetitle={title}", "--metadata", "lang=ko",
               "-o", "report_AB_notebook.html"]
        subprocess.run(cmd, cwd=rep, check=True)
    print("만듦: report/report_AB_notebook.html")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--html", action="store_true", help="실행한 노트북을 HTML로 바꾼다 (노트북은 다시 만들지 않는다)")
    if ap.parse_args().html:
        html()
    else:
        main()
