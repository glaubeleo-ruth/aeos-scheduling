"""보고서 A·B절 그림 (주 문제 24h 0시, 위성 16대, 실제 EOS-Bench 데이터).

사용 (저장소 루트에서):
    python experiments/fig_report.py solve      # LR-DP 60초로 해를 구해 캐시에 저장 (메모리 약 4GB)
    python experiments/fig_report.py figures    # 캐시와 E12·E13·E17 결과로 그림을 그린다
결과: figures/fig1_context.png ~ fig13_gurobi.png (보고서 그림 번호와 같음. 그림 4, 6, 7은 fig_orbit.py)

A절 그림은 같은 인스턴스, 같은 해를 쓴다. 그림 2 (왜 최적화)와 그림 10 (네트워크)은 같은 위성의 같은 궤도 구간이다.
B절 그림은 experiments/results/E12, E13, E17의 기록을 그대로 읽는다 (새로 재지 않음).
"""
from __future__ import annotations

import argparse
import os
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

CACHE = ROOT / "experiments" / "results" / "fig_report"
# 보고서는 도시 요청 시간창을 바로잡은 데이터 (E17, scripts/regen_windows.py)를 쓴다
os.environ.setdefault("AEOS_CITIES", "fixed")
OUT = ROOT / "figures"
JOB = dict(horizon_h=24, start_h=0, sats="S16", M=3000, power_factor=1, dt=10.0)

# 색: 해법마다 고정 (dataviz 기본 팔레트 순서)
C_LRDP, C_ALNS, C_GRB = "#2a78d6", "#eb6834", "#1baf7a"
C_GREEDY, C_INK, C_MUTED, C_GRID = "#8a8985", "#0b0b0b", "#52514e", "#e4e3df"
C_BAD = "#e34948"


def load_instance():
    from run_e12 import LADDER, POOL, make
    from aeos.instance import load_eosbench_multi
    pool = load_eosbench_multi(POOL, satellites=LADDER["S16"], start_h=JOB["start_h"],
                               end_h=JOB["start_h"] + JOB["horizon_h"])
    return make(pool, JOB)


def cmd_solve(args):
    from aeos.lrdp import solve
    inst = load_instance()
    r = solve(inst, time_limit=args.time_limit, threads=args.threads)
    assert r.evaluation.feasible
    CACHE.mkdir(parents=True, exist_ok=True)
    out = CACHE / "lrdp_24h_s0_fixed.json"
    out.write_text(json.dumps(dict(
        profit=r.best_profit, upper_bound=r.upper_bound, time_limit=args.time_limit, threads=args.threads,
        observations=[[o.start, o.task_id, o.window] for o in r.solution.observations])))
    print(f"{inst.name}: tasks={inst.n_tasks} profit={r.best_profit:.0f} ub={r.upper_bound:.1f} "
          f"shots={len(r.solution.observations)} -> {out}")


# ---------------------------------------------------------------- 공통

def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "AppleGothic", "axes.unicode_minus": False, "font.size": 10.5,
        "axes.edgecolor": C_MUTED, "axes.labelcolor": C_INK, "xtick.color": C_MUTED, "ytick.color": C_MUTED,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": C_GRID,
        "grid.linewidth": 0.6, "axes.axisbelow": True, "figure.facecolor": "white", "savefig.facecolor": "white",
        "legend.frameon": False,
        # 보고서 그림 기준: 폭 약 8인치로 그려 PDF 본문 폭 (7.3인치)에 거의 그대로 들어가게 하고, 250dpi로 저장한다
        "savefig.dpi": 250, "axes.titlesize": 12, "axes.labelsize": 11, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
        "legend.fontsize": 9.5, "lines.linewidth": 1.6,
    })
    return plt


def margins(fig, left, right, top, bottom, **kw):
    """여백을 인치로 지정 (그림 크기가 바뀌어도 글자가 잘리지 않게)."""
    W, H = fig.get_size_inches()
    fig.subplots_adjust(left=left / W, right=1 - right / W, top=1 - top / H, bottom=bottom / H, **kw)


def load_solution(inst):
    from aeos.instance import Observation, Solution
    d = json.loads((CACHE / "lrdp_24h_s0_fixed.json").read_text())
    obs = [Observation(float(s), tid, int(w)) for s, tid, w in d["observations"]]
    return d, Solution(obs)


def coords():
    """요청 id → (위도, 경도). 로더와 같은 'dist0:12', 'cities_01:Seoul' 꼴의 id."""
    from run_e12 import POOL
    out = {}
    for p in POOL:
        raw = json.loads(Path(p).read_text())
        tag = "_".join(Path(p).stem.split("_")[3:])
        for m in raw["missions"]:
            loc = m["target_location"]
            out[f"{tag}:{m['id']}"] = (loc["latitude"], loc["longitude"])
        del raw
    return out


def shots_by_sat(inst, sol):
    from aeos.instance import local_time, satellite_of
    shots: dict[int, list] = {}
    for o in sol.observations:
        w = inst.task(o.task_id).windows[o.window]
        shots.setdefault(satellite_of(w), []).append((o.start, local_time(w, o.start), o.task_id, w.orbit))
    for s in shots:
        shots[s].sort()
    return shots


def best_segment(lst, gap=600.0):
    """같은 궤도에서 gap초 안에 이어지는 촬영 구간 중 가장 긴 것."""
    segs = []
    for item in lst:
        if segs and item[3] == segs[-1][-1][3] and item[0] - segs[-1][-1][0] <= gap:
            segs[-1].append(item)
        else:
            segs.append([item])
    return max(segs, key=len)


def pick_pass(inst, sol):
    """그림 2·10에 쓸 구간: 한 바퀴에 10장을 다 찍은 구간 중 가장 짧은 시간에 찍은 구간 (한 화면에 읽히도록)."""
    shots = shots_by_sat(inst, sol)
    cands = []
    for s, lst in shots.items():
        segs = []
        for item in lst:
            if segs and item[3] == segs[-1][-1][3] and item[0] - segs[-1][-1][0] <= 600:
                segs[-1].append(item)
            else:
                segs.append([item])
        cands += [(g[-1][0] - g[0][0], s, g) for g in segs if len(g) == 10]
    _, sat, seg = min(cands, key=lambda c: (c[0], c[1]))
    return sat, seg, shots




# ---------------------------------------------------------------- A.1 왜 지금 이 문제인가 (수치 카드)

def fig_context(plt):
    """출처가 있는 수치 여섯 개를 카드로. 숫자는 report/report_AB.md의 참고문헌과 같다."""
    from matplotlib.patches import FancyBboxPatch
    cards = [
        ("6,500기+", "2035년까지 발사될 지구관측위성", "한 해 전 보고서는 2034년까지\n5,770기로 내다봤다", "Novaspace, 2025·2026 [1, 2]", C_LRDP),
        ("10기", "2026~2027년 누리호로 쏘는\n한국 초소형 군집위성", "한반도와 주변 해역을\n자주, 정밀하게 보려는 목적", "우주항공청 계획 보도, 2025 [3]", C_LRDP),
        ("85회", "2024년 국제 재난 차터 발동", "52개국. 2007년 이후\n연평균 46회의 두 배에 가깝다", "International Charter, 2025 [4]", C_ALNS),
        ("약 4시간", "튀르키예 지진에서 차터 발동까지", "2023-02-06 04:17 지진,\n같은 날 08:25 발동 (현지 시각)", "International Charter, 활성화 797 [5]", C_ALNS),
        ("70~80%", "상용 운영사가 밝힌\n촬영 주문 성공률", "위성을 늘린 뒤에도\n주문의 일부는 찍지 못한다", "Vantor, 2025 [7]", "#3f7a52"),
        ("NP-hard", "위성 촬영 일정 문제의 계산 난도", "최근 벤치마크는 위성 1,000대,\n요청 10,000건까지 다룬다", "EOS-Bench, 2026 [10]", "#3f7a52"),
    ]
    # 2열 × 3행 (행마다 같은 색: 위성 수 / 재난 / 운영·계산). 좌표 단위 0.1인치
    fig = plt.figure(figsize=(8, 6.45))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 80)
    ax.set_ylim(0, 64.5)
    ax.axis("off")
    for k, (big, label, sub, src, col) in enumerate(cards):
        r, c = divmod(k, 2)
        x, y = 1 + c * 39.5, 1 + (2 - r) * 21.5
        ax.add_patch(FancyBboxPatch((x, y), 38, 20, boxstyle="round,pad=0,rounding_size=1.2", fc=col, ec="none", alpha=0.07))
        ax.add_patch(FancyBboxPatch((x, y), 38, 20, boxstyle="round,pad=0,rounding_size=1.2", fc="none", ec=col, lw=1.5))
        ax.text(x + 1.8, y + 16.4, big, fontsize=22, color=col, va="center", weight="bold")
        ax.text(x + 1.8, y + 11.3, label, fontsize=11.5, color=C_INK, va="center", linespacing=1.3)
        ax.text(x + 1.8, y + 6.0, sub, fontsize=9.5, color=C_MUTED, va="center", linespacing=1.3)
        ax.text(x + 1.8, y + 1.9, src, fontsize=9, color=C_MUTED, va="center")
    fig.savefig(OUT / "fig1_context.png", dpi=250)
    plt.close(fig)
    print("context done")

# ---------------------------------------------------------------- 왜 최적화가 필요한가 (애니메이션)

def why_plans(inst, net, sat, seg):
    """실제 궤도 구간 하나에서 세 가지 방법으로 찍을 요청을 고른다. 노드는 Δt=10초 격자, 전환 시간은 실제 계산."""
    from aeos.instance import ORBIT_OFFSET
    t_lo, t_hi = seg[0][0] - 40, seg[-1][0] + 40
    idx = np.flatnonzero((net.orbit // ORBIT_OFFSET == sat) & (net.start >= t_lo) & (net.start <= t_hi))
    idx = idx[np.argsort(net.start[idx], kind="stable")]
    n = len(idx)
    pri = [int(net.profit[i]) for i in idx]
    tk = [int(net.task[i]) for i in idx]
    E = np.zeros((n, n), bool)
    for a in range(n):
        for b in range(n):
            if net.start[idx[b]] >= net.end[idx[a]] - 1e-6:
                E[a, b] = net.has_edge(int(idx[a]), int(idx[b]))

    def rule(key):
        path, used, cur = [], set(), None
        while len(path) < 10:
            cand = [b for b in range(n) if tk[b] not in used and (cur is None or E[cur, b])]
            if not cand:
                break
            b = min(cand, key=key)
            path.append(b)
            used.add(tk[b])
            cur = b
        return path

    early = rule(lambda b: (net.start[idx[b]], -pri[b]))
    prio = rule(lambda b: (-pri[b], net.start[idx[b]]))
    succ = [[b for b in range(n) if E[a, b]] for a in range(n)]
    best = [0, []]

    def bound(used, left, after):
        vals = sorted({tk[b]: pri[b] for b in range(after, n) if tk[b] not in used}.values(), reverse=True)
        return sum(vals[:left])

    def dfs(cur, used, val, path):  # 분기 한정: 요청은 한 번만, 궤도당 10장
        if val > best[0]:
            best[0], best[1] = val, path[:]
        if len(path) == 10:
            return
        after = cur + 1 if cur is not None else 0
        if val + bound(used, 10 - len(path), after) <= best[0]:
            return
        for b in sorted(succ[cur] if cur is not None else range(n), key=lambda b: -pri[b]):
            if tk[b] in used:
                continue
            used.add(tk[b])
            path.append(b)
            dfs(b, used, val + pri[b], path)
            path.pop()
            used.discard(tk[b])

    dfs(None, set(), 0, [])
    # 길이 10 이하 경로 수 (같은 요청을 두 번 넣는 경로도 센다)
    c = np.zeros((n, 10))
    for b in range(n):
        c[b, 0] = 1
        for a in range(b):
            if E[a, b]:
                c[b, 1:] += c[a, :-1]
    return idx, tk, pri, {"먼저 오는 요청부터": early, "가장 중요한 요청부터": prio, "최적화": best[1]}, float(c.sum())


def fig_why(plt, inst, sol, sat, seg):
    import io
    from PIL import Image
    from aeos.network import build_network
    from aeos.transition import transition_time

    net = build_network(inst, JOB["dt"])
    idx, tk, pri, plans, n_paths = why_plans(inst, net, sat, seg)
    x0 = seg[0][0]
    rows_t = sorted(set(tk), key=lambda t: net.start[idx[[k for k in range(len(idx)) if tk[k] == t][0]]])
    row = {t: r for r, t in enumerate(rows_t)}
    prio_of = {t: p for t, p in zip(tk, pri)}
    span = (t_lo, t_hi) = (float(net.start[idx].min() - x0) - 5, float(net.end[idx].max() - x0) + 5)
    colors = {"먼저 오는 요청부터": C_GREEDY, "가장 중요한 요청부터": C_ALNS, "최적화": C_LRDP}
    # 계획마다 촬영과 전환 구간
    info = {}
    for name, path in plans.items():
        shots = []
        for k, b in enumerate(path):
            i = idx[b]
            s0, s1 = float(net.start[i] - x0), float(net.end[i] - x0)
            turn = None
            if k + 1 < len(path):
                j = idx[path[k + 1]]
                need = transition_time(float(np.abs(net.att_start[j] - net.att_end[i]).sum()), inst.agility)
                turn = (s1, s1 + need)
            shots.append((s0, s1, tk[b], pri[b], turn))
        info[name] = shots
        print("why", name, len(shots), sum(x[3] for x in shots))
    total = sum(prio_of.values())
    print("why paths", f"{n_paths:.3e}", "requests", len(rows_t), "sum", total)

    times = list(np.arange(t_lo, t_hi + 0.1, 5.0))
    frames = []
    for fi, t in enumerate(times + [t_hi] * 14):
        fig = plt.figure(figsize=(11, 8.2), dpi=100)
        fig.text(0.02, 0.965, f"같은 위성 (GAOFEN-10R), 같은 약 {(t_hi - t_lo) / 60:.0f}분, 같은 요청 {len(rows_t)}건 (우선순위 합 {total})을 "
                 "세 가지 방법으로 찍으면", fontsize=13, color=C_INK, va="center")
        fig.text(0.02, 0.935, "회색 막대 = 요청을 볼 수 있는 시간창 (행 하나 = 요청 하나, 왼쪽 숫자 = 우선순위), "
                 "● = 찍은 촬영, 주황 띠 = 자세를 돌리는 동안 (아무것도 못 찍음), 궤도당 최대 10장",
                 fontsize=8.5, color=C_MUTED, va="center")
        for li, (name, shots) in enumerate(info.items()):
            Y = 0.665 - li * 0.285
            ax = fig.add_axes([0.25, Y, 0.58, 0.225])
            ax.set_xlim(t_lo, t_hi)
            ax.set_ylim(len(rows_t) - 0.3, -1.6)
            ax.grid(False)
            for sp in ("left", "right", "top"):
                ax.spines[sp].set_visible(False)
            ax.set_yticks([])
            if li < 2:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("시각 (초)", fontsize=9)
            done = [x for x in shots if x[0] <= t]
            taken = {x[2] for x in done}
            for tt in rows_t:
                ks = [k for k in range(len(idx)) if tk[k] == tt]
                a_, b_ = float(net.start[idx[ks[0]]] - x0), float(net.start[idx[ks[-1]]] - x0)
                missed = b_ < t and tt not in taken
                ax.plot([a_, b_ + 0.1], [row[tt]] * 2, color="#f2c4c4" if missed and prio_of[tt] >= 9 else "#dcdbd6",
                        lw=3.2, solid_capstyle="round", zorder=1)
                ax.text(t_lo - 4, row[tt], f"{prio_of[tt]}", fontsize=6.5, ha="right", va="center",
                        color=C_BAD if missed and prio_of[tt] >= 9 else C_MUTED)
            # 전환 중 띠 (맨 위 줄)
            for s0, s1, tt, p, turn in done:
                ax.add_patch(plt.Rectangle((s0, -1.45), s1 - s0, 0.9, color=C_INK, lw=0, zorder=2))
                if turn and turn[0] <= t:
                    ax.add_patch(plt.Rectangle((turn[0], -1.45), min(turn[1], t) - turn[0], 0.9, color=C_ALNS, alpha=0.55,
                                               lw=0, zorder=2))
            xs = [x[0] for x in done]
            ys = [row[x[2]] for x in done]
            ax.plot(xs, ys, color=colors[name], lw=1.8, zorder=3)
            ax.scatter(xs, ys, s=[18 + 4 * x[3] for x in done], color=colors[name], edgecolor="white", lw=0.8, zorder=4)
            ax.axvline(min(t, t_hi), color=C_INK, lw=0.8, alpha=0.5)
            score = sum(x[3] for x in done)
            fig.text(0.02, Y + 0.19, name, fontsize=11.5, color=colors[name] if name != "먼저 오는 요청부터" else C_INK,
                     va="center", weight="bold")
            fig.text(0.85, Y + 0.13, f"{len(done)}장", fontsize=16, color=C_INK, va="center")
            fig.text(0.85, Y + 0.07, f"{score}점", fontsize=22, color=colors[name], va="center")
            missed_hi = sum(1 for tt in rows_t if prio_of[tt] >= 9 and tt not in taken
                            and float(net.start[idx[[k for k in range(len(idx)) if tk[k] == tt][-1]]] - x0) < t)
            fig.text(0.85, Y + 0.02, f"놓친 9~10점 요청 {missed_hi}건", fontsize=8.5, color=C_BAD, va="center")
            desc = {"먼저 오는 요청부터": "다음에 찍을 수 있는 요청 중\n가장 이른 것을 찍는다",
                    "가장 중요한 요청부터": "다음에 찍을 수 있는 요청 중\n우선순위가 가장 높은 것을 찍는다",
                    "최적화": "구간 전체를 보고 우선순위\n합이 가장 큰 순서를 고른다"}[name]
            fig.text(0.02, Y + 0.13, desc, fontsize=8.5, color=C_MUTED, va="center", linespacing=1.5)
        if fi >= len(times):
            fig.text(0.5, 0.008, f"이 구간에서 고를 수 있는 촬영 순서는 수백억 가지다. "
                     "하나를 찍으면 자세를 돌리는 동안 다른 요청을 놓치므로, 눈앞의 규칙 하나로 고르면 손해를 본다.",
                     fontsize=9.5, color=C_INK, ha="center", va="bottom",
                     bbox=dict(boxstyle="round,pad=0.4", fc="#fff4ec", ec=C_ALNS, lw=1))
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=100)
        plt.close(fig)
        buf.seek(0)
        frames.append(Image.open(buf).convert("RGB"))
    frames[-1].save(OUT / "fig2_why.png")
    pal = [f.quantize(colors=64, method=Image.Quantize.MEDIANCUT) for f in frames]
    pal[0].save(OUT / "fig2_why.gif", save_all=True, append_images=pal[1:], duration=[150] * (len(pal) - 1) + [2500],
                loop=0, optimize=True)
    print("why frames", len(frames))


def fig_why_map(plt, inst, sol, sat, seg):
    """그림 1: 같은 궤도 구간을 세 가지 방법으로 찍는 모습을 지도 위에서. 위성은 실제 지상 궤적을 따라 움직인다."""
    import io
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from datetime import datetime, timezone
    from PIL import Image
    from aeos.instance import SATELLITE_OFFSET
    from aeos.network import build_network
    from aeos.transition import transition_time
    sys.path.insert(0, str(ROOT / "scripts"))
    import orbit as orb
    from regen_windows import START as T0, SatTrack

    net = build_network(inst, JOB["dt"])
    idx, tk, pri, plans, n_paths = why_plans(inst, net, sat, seg)
    del net
    xy = coords()
    x0 = seg[0][0]
    loc0 = x0 - sat * SATELLITE_OFFSET  # 시나리오 시작 후 초
    tasks = sorted(set(tk))
    tid = {t: inst.tasks[t].id for t in tasks}
    prio_of = {t: p for t, p in zip(tk, pri)}
    t_lo = -45.0
    t_hi = max(float(x) for x in [0]) + 0
    # 노드 시각 (구간 첫 촬영 기준)
    net_start = {}
    net2 = build_network(inst, JOB["dt"])
    for k, i in enumerate(idx):
        net_start.setdefault(tk[k], []).append(float(net2.start[i] - x0))
    info = {}
    for name, path in plans.items():
        shots = []
        for k, b in enumerate(path):
            i = idx[b]
            s0, s1 = float(net2.start[i] - x0), float(net2.end[i] - x0)
            turn = None
            if k + 1 < len(path):
                j = idx[path[k + 1]]
                need = transition_time(float(np.abs(net2.att_start[j] - net2.att_end[i]).sum()), inst.agility)
                turn = (s1, s1 + need)
            shots.append((s0, s1, tk[b], pri[b], turn))
        info[name] = shots
    t_hi = max(max(v) for v in net_start.values()) + 20
    del net2
    # 위성 지상 궤적 (파일의 궤도 요소, 이 구간의 요청은 모두 분포 요청이라 시간창과 일치)
    r = json.loads((ROOT / "data" / "processed" / "output_s20" / "Sats20_M1000_T7d_dist0.json").read_text())
    sat_raw = r["satellites"][sat]
    del r
    secs = np.arange(int(loc0 + t_lo - 120), int(loc0 + t_hi + 121), 1).astype(float)
    mats = orb.eci_to_ecef_matrices(T0, secs)
    trk = SatTrack(sat_raw, mats, secs)
    la_s, lo_s, _ = orb.ecef_to_latlon(trk.r_ecef)
    sub = lambda t: (la_s[int(round(loc0 + t - secs[0]))], lo_s[int(round(loc0 + t - secs[0]))])  # noqa: E731
    pts = np.array([xy[tid[t]] for t in tasks])
    # 지역 좌표: x = 위성 진행 방향 거리 (km), y = 진행 방향 왼쪽으로의 거리 (km). 접평면 투영
    def unit(la, lo):
        la, lo = np.radians(la), np.radians(lo)
        return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1)
    U = unit(la_s, lo_s)
    cvec = U[len(U) // 2]
    fwd = U[-1] - U[0]
    fwd = fwd - (fwd @ cvec) * cvec
    fwd /= np.linalg.norm(fwd)
    left = np.cross(cvec, fwd)
    RE = 6371.0

    def to_xy(la, lo):
        v = unit(np.asarray(la, float), np.asarray(lo, float))
        d = v @ cvec
        return RE * (v @ fwd) / d, RE * (v @ left) / d

    sx_all, sy_all = to_xy(la_s, lo_s)
    px0, py0 = to_xy(pts[:, 0], pts[:, 1])  # 실제 위치 (km)
    # 가까운 요청끼리 원이 겹치지 않게 표시 위치를 벌린다 (실제 위치에는 작은 점과 가는 선을 남김)
    W_in, MAP_L, MAP_W = 8.0, 0.1, 5.55  # 그림 폭, 지도 왼쪽 여백과 폭 (인치)
    circ = lambda p_: 105 + 11 * p_  # noqa: E731  원 면적 (pt²), 숫자 9pt가 들어가게

    def spread(min_d):
        px, py = px0.copy(), py0.copy()
        for _ in range(600):
            moved = False
            for i_ in range(len(px)):
                for j_ in range(i_ + 1, len(px)):
                    dx, dy = px[j_] - px[i_], py[j_] - py[i_]
                    d = np.hypot(dx, dy)
                    if d < min_d:
                        if d < 1e-6:
                            dx, dy, d = 1.0, 0.0, 1.0
                        push = (min_d - d) / 2 * 0.6
                        px[i_] -= dx / d * push
                        py[i_] -= dy / d * push
                        px[j_] += dx / d * push
                        py[j_] += dy / d * push
                        moved = True
            px += (px0 - px) * 0.02  # 실제 위치 쪽으로 약하게 당긴다
            py += (py0 - py) * 0.02
            if not moved:
                break
        return px, py

    # 최소 간격 (km)은 지도 축척에서 가장 큰 원의 지름보다 넉넉하게 (축척이 간격에 따라 조금 바뀌므로 몇 번 맞춘다)
    MIN_D = 180.0
    for _ in range(4):
        px, py = spread(MIN_D)
        xmin, xmax = min(px.min(), sx_all[int(round(loc0 + t_lo - secs[0]))]) - 150, max(px.max(), sx_all[int(round(loc0 + t_hi - secs[0]))]) + 150
        ymin, ymax = min(py.min(), sy_all.min()) - 220, max(py.max(), sy_all.max()) + 220
        need = 1.2 * np.sqrt(circ(10)) * (xmax - xmin) / (MAP_W * 72)
        if need <= MIN_D * 1.02:
            break
        MIN_D = need
    print("why map min_d", round(MIN_D), "km, km/pt", round((xmax - xmin) / (MAP_W * 72), 2))
    # 해안선과 육지 (Natural Earth 50m)를 같은 좌표로
    from shapely.geometry import box as sbox
    region = sbox(lo_s.min() - 25, min(la_s.min(), pts[:, 0].min()) - 15, lo_s.max() + 25, max(la_s.max(), pts[:, 0].max()) + 15)
    land_polys = []
    for g in cfeature.LAND.with_scale("50m").geometries():
        g = g.intersection(region)
        if g.is_empty:
            continue
        for poly in getattr(g, "geoms", [g]):
            if poly.geom_type != "Polygon":
                continue
            lo_, la_ = np.array(poly.exterior.coords).T
            land_polys.append(np.column_stack(to_xy(la_, lo_)))
    colors = {"먼저 오는 요청부터": C_GREEDY, "가장 중요한 요청부터": C_ALNS, "최적화": C_LRDP}
    desc = {"먼저 오는 요청부터": "다음에 찍을 수 있는 요청 중\n가장 이른 것을 찍는다", "가장 중요한 요청부터": "다음에 찍을 수 있는 요청 중\n우선순위가 가장 높은\n것을 찍는다",
            "최적화": "구간 전체를 보고 우선순위\n합이 가장 큰 순서를 고른다"}
    total = sum(prio_of.values())
    times = list(np.arange(t_lo, t_hi + 0.1, 4.0))
    frames = []
    aspect = (ymax - ymin) / (xmax - xmin)
    row_h_in = MAP_W * aspect
    TOP, BOT = 1.3, 0.8  # 위 설명, 아래 맺음 상자 (인치)
    H_in = TOP + 3 * row_h_in + BOT
    fy = lambda inch: 1 - inch / H_in  # noqa: E731  위에서 잰 인치 → 그림 좌표
    GIF_DPI = 160  # GIF 폭 약 1280px. 인쇄용 마지막 장면은 따로 250dpi로 저장
    sat_name = sat_label(inst.meta['satellites'][inst.meta['satellite_index'].index(sat)])
    all_t = times + [times[-1]] * 15
    # 지도를 위성 진행 방향으로 돌렸으므로 지명과 북쪽 화살표를 넣는다. 지명은 원과 궤적에서 떨어진 가까운 자리에 둔다
    import matplotlib.patheffects as pe
    place_labels = []
    for nm, la_, lo_ in (("한반도", 37.5, 127.8), ("일본", 34.5, 133.5), ("중국", 31.0, 116.0), ("대만", 23.7, 121.0),
                         ("필리핀", 16.0, 121.0), ("오키나와", 26.4, 127.9), ("제주", 33.4, 126.5)):
        X0, Y0 = to_xy(la_, lo_)
        best_ = None
        for dx in np.arange(-450, 451, 50):
            for dy in np.arange(-450, 451, 50):
                X_, Y_ = X0 + dx, Y0 + dy
                if not (xmin + 150 < X_ < xmax - 150 and ymin + 80 < Y_ < ymax - 80):
                    continue
                clear = min(np.min(np.hypot(px - X_, py - Y_)), np.min(np.hypot(sx_all - X_, sy_all - Y_)) + 40)
                score = clear - 0.25 * np.hypot(dx, dy)
                if clear > 170 and (best_ is None or score > best_[0]):
                    best_ = (score, X_, Y_)
        if best_ is not None:
            place_labels.append((nm, best_[1], best_[2]))
    mid = len(la_s) // 2
    c0 = np.array(to_xy(la_s[mid], lo_s[mid]), float)
    nv = np.array(to_xy(la_s[mid] + 1.0, lo_s[mid]), float) - c0
    nv /= np.linalg.norm(nv)
    L_ = 0.06 * (xmax - xmin)
    north_base = (xmax - 0.06 * (xmax - xmin), ymin + 0.14 * (ymax - ymin))
    north_tip = (north_base[0] + nv[0] * L_, north_base[1] + nv[1] * L_)
    north_lab = (north_base[0] + nv[0] * L_ * 1.45, north_base[1] + nv[1] * L_ * 1.45)
    print("why map labels", [x[0] for x in place_labels], "north", np.round(nv, 2))
    for fi, t in enumerate(all_t):
        fig = plt.figure(figsize=(W_in, H_in), dpi=GIF_DPI)
        x_l = MAP_L / W_in
        fig.text(x_l, fy(0.25), f"위성 {sat_name}이 약 {(t_hi - t_lo) / 60:.0f}분 동안 지나가며 요청 {len(tasks)}건 "
                 f"(우선순위 합 {total}) 가운데 무엇을 찍을까", fontsize=12.5, color=C_INK, va="center")
        fig.text(x_l, fy(0.57), "위성은 왼쪽에서 오른쪽으로 간다. 원 = 요청 (숫자 = 우선순위),", fontsize=9.5, color=C_MUTED, va="center")
        fig.text(x_l, fy(0.83), "파란 점 = 위성 바로 아래 지점, 주황 선 = 방금 찍은 요청, 주황 고리 = 자세를 돌리는 중 (이때는 못 찍음)",
                 fontsize=9.5, color=C_MUTED, va="center")
        fig.text(x_l, fy(1.09), "가까운 요청은 원이 겹치지 않게 벌려 그렸고, 작은 검은 점이 실제 위치다. 한 바퀴에 최대 10장",
                 fontsize=9.5, color=C_MUTED, va="center")
        for li, (name, shots) in enumerate(info.items()):
            y_top = TOP + li * row_h_in
            ax = fig.add_axes([x_l, fy(y_top + row_h_in - 0.03), MAP_W / W_in, (row_h_in - 0.06) / H_in])
            ax.set_xlim(xmin, xmax)
            ax.set_ylim(ymin, ymax)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_facecolor("#eef2f6")
            for sp in ax.spines.values():
                sp.set_edgecolor("#b9b8b3")
            for poly in land_polys:
                ax.fill(poly[:, 0], poly[:, 1], color="#f3f2ec", ec="#9a9a9a", lw=0.5, zorder=1)
            ax.plot(sx_all, sy_all, color=C_LRDP, lw=1.0, alpha=0.35, zorder=2)
            for nm, X_, Y_ in place_labels:
                ax.text(X_, Y_, nm, fontsize=9.5, color="#55544f", ha="center", va="center", zorder=9,
                        path_effects=[pe.withStroke(linewidth=2.6, foreground="white")])
            if li == 0:
                ax.annotate("", xy=north_tip, xytext=north_base, arrowprops=dict(arrowstyle="-|>", color=C_INK, lw=1.4),
                            zorder=9, annotation_clip=False)
                ax.text(*north_lab, "북", fontsize=10, color=C_INK, ha="center", va="center", zorder=9,
                        path_effects=[pe.withStroke(linewidth=2.6, foreground="white")])
            done =[x for x in shots if x[0] <= t]
            taken = {x[2] for x in done}
            if len(done) > 1:
                ax.plot([px[tasks.index(x[2])] for x in done], [py[tasks.index(x[2])] for x in done], color=colors[name],
                        lw=1.0, alpha=0.55, zorder=3)
            for k in range(len(tasks)):
                if np.hypot(px[k] - px0[k], py[k] - py0[k]) > 15:
                    ax.plot([px0[k], px[k]], [py0[k], py[k]], color="#9a9a9a", lw=0.6, zorder=3)
                ax.scatter([px0[k]], [py0[k]], s=6, color=C_INK, zorder=3)
            for k, tt in enumerate(tasks):
                passed = max(net_start[tt]) < t and tt not in taken
                if tt in taken:
                    fc, ec, tc = colors[name], "white", "white"
                elif passed:
                    fc, ec, tc = "#e6e5e1", (C_BAD if prio_of[tt] >= 9 else "#bdbcb7"), (C_BAD if prio_of[tt] >= 9 else C_MUTED)
                else:
                    fc, ec, tc = "white", C_INK, C_INK
                ax.scatter([px[k]], [py[k]], s=circ(prio_of[tt]), color=fc, edgecolor=ec, lw=1.1, zorder=4)
                ax.text(px[k], py[k], f"{prio_of[tt]}", fontsize=9, ha="center", va="center", color=tc, zorder=5)
            k_t = int(round(loc0 + min(t, t_hi) - secs[0]))
            sxx, syy = sx_all[k_t], sy_all[k_t]
            for x in [x for x in done if x[0] <= t <= x[1] + 12]:
                k = tasks.index(x[2])
                ax.plot([sxx, px0[k]], [syy, py0[k]], color=C_ALNS, lw=2.2, zorder=6)
            if [x for x in done if x[4] and x[4][0] <= t <= x[4][1]]:
                ax.scatter([sxx], [syy], s=340, facecolor="none", edgecolor=C_ALNS, lw=2.4, zorder=6)
            ax.scatter([sxx], [syy], s=85, color=C_LRDP, edgecolor="white", lw=1.3, zorder=7)
            if li == 2:
                ax.plot([xmax - 560, xmax - 60], [ymin + 90, ymin + 90], color=C_INK, lw=1.5, zorder=8)
                ax.text(xmax - 310, ymin + 120, "500km", fontsize=9.5, ha="center", va="bottom", color=C_INK, zorder=8)
            score = sum(x[3] for x in done)
            missed = sum(1 for tt in tasks if prio_of[tt] >= 9 and tt not in taken and max(net_start[tt]) < t)
            xr = (MAP_L + MAP_W + 0.18) / W_in
            yc = y_top + row_h_in / 2  # 이 행 가운데 (위에서 잰 인치)
            fig.text(xr, fy(yc - 0.85), name, fontsize=12.5, color=colors[name] if li else C_INK, va="center", weight="bold")
            fig.text(xr, fy(yc - 0.42), desc[name], fontsize=9.5, color=C_MUTED, va="center", linespacing=1.35)
            fig.text(xr, fy(yc + 0.2), f"{len(done)}장", fontsize=14, color=C_INK, va="center")
            fig.text(xr + 0.62 / W_in, fy(yc + 0.2), f"{score}점", fontsize=22, color=colors[name], va="center")
            fig.text(xr, fy(yc + 0.6), f"놓친 9~10점 {missed}건", fontsize=9.5, color=C_BAD, va="center")
        utc = T0.timestamp() + loc0 + t
        kst = datetime.fromtimestamp(utc, tz=timezone.utc).astimezone(__import__("datetime").timezone(__import__("datetime").timedelta(hours=9)))
        fig.text(1 - 0.12 / W_in, fy(0.57), f"{kst:%m월 %d일 %H:%M:%S} (한국 시각)", fontsize=10.5, color=C_INK, ha="right", va="center")
        if fi >= len(times):
            fig.text(0.5, (BOT / 2) / H_in, "같은 위성, 같은 요청, 같은 규칙인데 고르는 방법에 따라 결과가 크게 다르다.\n하나를 찍으면 자세를 돌리는 동안 "
                     "다른 요청을 놓치므로, 눈앞의 규칙 하나로 고르면 손해를 본다.", fontsize=10, color=C_INK, ha="center", va="center",
                     linespacing=1.5, bbox=dict(boxstyle="round,pad=0.45", fc="#fff4ec", ec=C_ALNS, lw=1))
        if fi == len(all_t) - 1:  # 인쇄용 정지 화면 (마지막 장면)
            fig.savefig(OUT / "fig2_why.png", dpi=250)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=GIF_DPI)
        plt.close(fig)
        buf.seek(0)
        frames.append(Image.open(buf).convert("RGB"))
    # GIF 용량: 모든 장면에 같은 팔레트 (마지막 장면에 모든 색이 나온다)를 쓰고, 앞 장면과 같은 픽셀은 투명으로 둔다
    NC = 96
    ref = frames[-1].quantize(colors=NC, method=Image.Quantize.MEDIANCUT)
    palette = ref.getpalette()[:3 * NC] + [255, 0, 255]  # 마지막 번호 NC = 투명
    pal, prev = [], None
    for f in frames:
        a_ = np.array(f.quantize(palette=ref, dither=Image.Dither.NONE))
        b_ = a_.copy()
        if prev is not None:
            b_[a_ == prev] = NC
        prev = a_
        im = Image.fromarray(b_.astype(np.uint8), "P")
        im.putpalette(palette)
        pal.append(im)
    pal[0].save(OUT / "fig2_why.gif", save_all=True, append_images=pal[1:], duration=[160] * (len(pal) - 1) + [2500],
                loop=0, transparency=NC, disposal=1, optimize=False)
    print("why map frames", len(frames), "span", t_lo, t_hi, {k: (len(v), sum(x[3] for x in v)) for k, v in info.items()})

# ---------------------------------------------------------------- A1 네트워크

def fig_network(plt, inst, sol, sat, seg):
    from aeos.network import build_network
    from aeos.instance import ORBIT_OFFSET, SATELLITE_OFFSET
    from aeos.transition import transition_time

    net = build_network(inst, JOB["dt"])
    off = sat * SATELLITE_OFFSET
    seg = seg[:4]  # 한 화면에 읽히도록 구간의 앞 네 장만 (그림 2와 같은 구간의 앞부분)
    t_lo, t_hi = seg[0][0] - 40, seg[-1][0] + 40
    on_sat = (net.orbit // ORBIT_OFFSET == sat) & (net.start >= t_lo) & (net.start <= t_hi)
    idx = np.flatnonzero(on_sat)
    tasks_here = sorted(set(net.task[idx].tolist()), key=lambda i: net.start[idx[net.task[idx] == i]].min())
    row = {ti: r for r, ti in enumerate(tasks_here)}
    tid2i = {t.id: i for i, t in enumerate(inst.tasks)}
    chosen = [tid2i[tid] for _, _, tid, _ in seg]
    x0 = seg[0][0]
    m = lambda t: (t - x0)  # noqa: E731  구간 첫 촬영 기준 초

    H = 0.235 * len(tasks_here) + 2.45
    fig, ax = plt.subplots(figsize=(8, H))
    ax.grid(axis="y", visible=False)
    # 노드 (Δt=10초 격자의 촬영 기회)
    xs = m(net.start[idx])
    ys = [row[t] for t in net.task[idx]]
    is_ch = np.isin(net.task[idx], chosen)
    ax.scatter(xs[~is_ch], np.array(ys)[~is_ch], s=13, color="#b9b8b3", zorder=2, label="촬영 기회 (노드, Δt=10초)")
    ax.scatter(xs[is_ch], np.array(ys)[is_ch], s=13, color="#9cc3ef", zorder=2)
    # 시간창 막대
    for ti in tasks_here:
        sel = idx[net.task[idx] == ti]
        ax.plot([m(net.start[sel].min()), m(net.start[sel].max())], [row[ti]] * 2, color="#d9d8d3", lw=5.5,
                solid_capstyle="round", zorder=1)

    # 한 노드에서 나가는 가까운 간선 (가능 = 실선, 전환 시간이 모자람 = 붉은 x)
    k = 2
    u_t, _, u_tid, _ = seg[k]
    ui = tid2i[u_tid]
    w = inst.task(u_tid).windows[[o.window for o in sol.observations if o.task_id == u_tid][0]]
    a_end = w.attitude(u_t + inst.tasks[ui].duration)
    u_end = u_t + inst.tasks[ui].duration
    near = idx[(net.start[idx] >= u_end) & (net.start[idx] < u_end + net.tau_max) & (net.task[idx] != ui)]
    n_ok = n_bad = 0
    for v in near:
        need = transition_time(float(np.abs(net.att_start[v] - np.array(a_end)).sum()), inst.agility)
        ok = u_end + need <= net.start[v] + 1e-6
        if ok:
            ax.plot([m(u_t), m(net.start[v])], [row[ui], row[net.task[v]]], color="#7fb08f", lw=0.8, alpha=0.75,
                    zorder=3)
            n_ok += 1
        else:
            ax.scatter(m(net.start[v]), row[net.task[v]], marker="x", s=28, color=C_BAD, lw=1.2, zorder=4)
            n_bad += 1
    ax.plot([], [], color="#7fb08f", lw=1.2, label=f"간선: 촬영 {k + 1}에서 갈 수 있는 노드 ({n_ok}개, 가까운 것만)")
    ax.scatter([], [], marker="x", s=28, lw=1.2, color=C_BAD, label=f"자세 전환이 늦어 갈 수 없는 노드 ({n_bad}개)")

    # 해의 경로
    px = [m(t) for t, *_ in seg]
    py = [row[tid2i[tid]] for _, _, tid, _ in seg]
    ax.plot(px, py, color=C_LRDP, lw=2.2, zorder=5, label="해의 경로 (LR-DP, 1초 격자 시각)")
    ax.scatter(px, py, s=[34 + 8 * inst.task(tid).priority for _, _, tid, _ in seg], color=C_LRDP,
               edgecolor="white", lw=1.2, zorder=6)
    for n, (x, y) in enumerate(zip(px, py), 1):
        ax.annotate(f"{n}", (x, y), xytext=(0, 7.5), textcoords="offset points", ha="center", fontsize=10,
                    path_effects=[__import__("matplotlib.patheffects", fromlist=["x"]).withStroke(linewidth=2.5, foreground="white")],
                    weight="bold", color=C_INK, zorder=7)

    labels = [f"{task_label(inst.tasks[ti].id)}  (p={inst.tasks[ti].priority:g}, {inst.tasks[ti].duration:g}초)"
              for ti in tasks_here]
    ax.set_yticks(range(len(tasks_here)), labels)
    ax.invert_yaxis()
    ax.set_xlabel("시각 (구간의 첫 촬영 기준, 초)")
    sat_name = inst.meta["satellites"][inst.meta["satellite_index"].index(sat)]
    orbit = seg[0][3] % ORBIT_OFFSET
    fig.text(0.012, 1 - 0.22 / H, f"촬영 기회 네트워크: 위성 {sat_label(sat_name)}, 궤도 {orbit}의 {m(t_hi) - m(t_lo):.0f}초 구간 "
             f"(요청 {len(tasks_here)}건, 노드 {len(idx)}개)", fontsize=12, color=C_INK, va="center")
    fig.legend(loc="lower center", bbox_to_anchor=(0.5, 0.42 / H), ncol=2, columnspacing=1.2, handlelength=1.6)
    fig.text(0.012, 0.01, "자료: EOS-Bench output_s20·output_re_s20 (도시 시간창 재계산), 24시간 0시 인스턴스.\n행 = 요청, 회색 막대 = 시간창, "
             "점 = Δt=10초 촬영 시작 후보. 원 크기 = 우선순위.", fontsize=9, color=C_MUTED, linespacing=1.45)
    margins(fig, 2.2, 0.12, 0.42, 1.75)
    fig.savefig(OUT / "fig10_network.png", dpi=250)
    plt.close(fig)
    print("a1", sat_name, "orbit", orbit, "rows", len(tasks_here), "nodes", len(idx), "ok", n_ok, "bad", n_bad)


# ---------------------------------------------------------------- A2 위성 16대 시간축

def fig_timeline(plt, inst, sol, shots):
    from aeos.instance import ORBIT_OFFSET, local_time, satellite_of

    sats = inst.meta["satellite_index"]
    names = inst.meta["satellites"]
    # 여러 위성에서 볼 수 있는 높은 우선순위 요청 하나 (보기 쉬운 예)
    chosen_w = {o.task_id: o for o in sol.observations}
    cand = [t for t in inst.tasks if t.priority >= 9 and t.id in chosen_w
            and 4 <= len({satellite_of(w) for w in t.windows}) <= 6]
    ex = max(cand, key=lambda t: len(t.windows))

    W, H = 8, 8.6
    # 위: 위성 16대 (위성 이름 눈금 때문에 왼쪽 여백이 넓다), 아래: 두 분포 (여백을 따로 잡아 폭을 넓힌다)
    fig = plt.figure(figsize=(W, H))
    gt = fig.add_gridspec(1, 1, left=1.62 / W, right=1 - 0.12 / W, top=1 - 0.95 / H, bottom=3.55 / H)
    gb = fig.add_gridspec(1, 2, left=0.72 / W, right=1 - 0.12 / W, top=1 - 6.1 / H, bottom=0.88 / H, wspace=0.3)
    ax = fig.add_subplot(gt[0, 0])
    ax.grid(axis="y", visible=False)
    for r, s in enumerate(sats):
        lst = shots.get(s, [])
        ts = np.array([lt for _, lt, _, _ in lst]) / 3600
        ax.scatter(ts, np.full(len(ts), r), marker="|", s=45, color=C_LRDP, lw=0.9, alpha=0.55)
        # 궤도 경계 (그 위성의 시간창이 속한 궤도의 첫 시간창 시각)
    for w in ex.windows:
        r = sats.index(satellite_of(w))
        a, b = local_time(w, w.start) / 3600, local_time(w, w.end) / 3600
        ax.plot([a, b], [r, r], color=C_ALNS, lw=8, solid_capstyle="butt", zorder=4)
    o = chosen_w[ex.id]
    w = ex.windows[o.window]
    ax.scatter([local_time(w, o.start) / 3600], [sats.index(satellite_of(w)) - 0.5], s=90, marker="v", color=C_INK,
               zorder=5)
    ax.set_yticks(range(len(sats)), [f"{sat_label(names[i])} ({len(shots.get(s, []))})"
                                     for i, s in enumerate(sats)])
    ax.invert_yaxis()
    fig.text(0.012, 1 - 0.22 / H, f"위성 16대의 하루 경로: 촬영 {len(sol.observations):,}장 (세로 눈금 = 촬영 하나, 괄호 = 위성별 장수)",
             fontsize=12, color=C_INK, va="center")
    n_ex = len({satellite_of(w2) for w2 in ex.windows})
    ax.plot([], [], color=C_ALNS, lw=7, label=f"요청 '{task_label(ex.id)}' (p={ex.priority:g})의 시간창 {len(ex.windows)}개 "
            f"(위성 {n_ex}대)")
    ax.scatter([], [], s=90, marker="v", color=C_INK, label="실제로 찍은 곳 (한 번만)")
    fig.legend(loc="center left", bbox_to_anchor=(0.012, 1 - 0.6 / H), ncol=2, columnspacing=1.5)

    # 아래: 궤도마다 찍은 장수 분포 (한도 10)
    per_orbit: dict[int, int] = {}
    for o2 in sol.observations:
        orb = inst.task(o2.task_id).windows[o2.window].orbit
        per_orbit[orb] = per_orbit.get(orb, 0) + 1
    orbits = {w2.orbit for t in inst.tasks for w2 in t.windows}
    counts = np.array([per_orbit.get(k, 0) for k in orbits])
    axc = fig.add_subplot(gb[0, 1])
    vals, freq = np.unique(counts, return_counts=True)
    axc.bar(vals, freq, color=C_LRDP, width=0.8)
    axc.set_xticks(range(0, 11))
    axc.set_xlabel("궤도 한 바퀴에서 찍은 장수 (한도 10)")
    axc.set_ylabel("궤도 수")
    axc.set_title(f"궤도 {len(orbits)}개 중 {int((counts == 10).sum())}개가\n한도에 닿음", loc="left", fontsize=11.5)
    for a_ in (axc,):
        a_.grid(axis="x", visible=False)
    # 아래 왼쪽: 요청 하나를 볼 수 있는 위성 수
    axs = fig.add_subplot(gb[0, 0])
    nsat = np.array([len({satellite_of(w2) for w2 in t.windows}) for t in inst.tasks])
    v2, f2 = np.unique(nsat, return_counts=True)
    axs.bar(v2, f2, color=C_ALNS, width=0.8)
    axs.set_xlabel("요청 하나를 볼 수 있는 위성 수")
    axs.set_ylabel("요청 수")
    axs.set_title(f"요청의 {100 * (nsat >= 2).mean():.0f}%가 위성 2대 이상에서 보인다\n(중앙값 {np.median(nsat):.0f}대)",
                  loc="left", fontsize=11.5)
    axs.grid(axis="x", visible=False)
    ax.set_xlabel("시각 (계획 시작 후 시간)")
    ax.set_xticks(range(0, 25, 3))
    print("a2 sats per task", dict(zip(v2.tolist(), f2.tolist())))
    fig.text(0.012, 0.012, f"자료: EOS-Bench, 24시간 0시 인스턴스 (요청 {len(inst.tasks):,}건). 해: LR-DP 60초 (맥북 8스레드).", fontsize=9,
             color=C_MUTED)
    fig.savefig(OUT / "fig11_timeline.png", dpi=250)
    plt.close(fig)
    print("a2 example", ex.id, len(ex.windows), "full orbits", int((counts == 10).sum()), len(orbits))


# ---------------------------------------------------------------- A3 지도

def fig_map(plt, inst, sol, sat, seg, shots):
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from aeos.instance import ORBIT_OFFSET

    xy = coords()
    chosen = {o.task_id for o in sol.observations}
    fig = plt.figure(figsize=(8, 5.25))
    ax = fig.add_axes([0.01, 0.92 / 5.25, 0.98, 3.95 / 5.25], projection=ccrs.PlateCarree())
    ax.set_global()
    ax.add_feature(cfeature.LAND, facecolor="#f1f1ee")
    ax.add_feature(cfeature.OCEAN, facecolor="#eef2f6")
    ax.add_feature(cfeature.COASTLINE, linewidth=0.45, edgecolor="#9a9a9a")
    miss = np.array([xy[t.id] for t in inst.tasks if t.id not in chosen])
    got = [t for t in inst.tasks if t.id in chosen]
    pts = np.array([xy[t.id] for t in got])
    ax.scatter(miss[:, 1], miss[:, 0], s=7, marker="x", color="#9a9a9a", lw=0.6, transform=ccrs.PlateCarree(),
               label=f"못 찍은 요청 ({len(miss):,})")
    ax.scatter(pts[:, 1], pts[:, 0], s=[2.5 + 1.4 * t.priority for t in got], color=C_LRDP, alpha=0.75, lw=0,
               transform=ccrs.PlateCarree(), label=f"찍은 요청 ({len(got):,}, 크기 = 우선순위)")
    fig.legend(loc="center", bbox_to_anchor=(0.5, 0.7 / 5.25), ncol=2, markerscale=1.6, columnspacing=2.5)
    ax.set_title(f"요청 {inst.n_tasks:,}건의 위치와 하루 동안 찍은 요청 (위성 16대)", loc="left", fontsize=12)
    fig.text(0.012, 0.012, "자료: EOS-Bench output_s20 (분포 요청 2,000건) + output_re_s20 (도시 요청 1,000건, 시간창 재계산),\n"
             "24시간 0시. 해: LR-DP 60초 (맥북 8스레드).", fontsize=9, color=C_MUTED, linespacing=1.45)
    fig.savefig(OUT / "fig3_map.png", dpi=250)
    plt.close(fig)
    print("a3", len(got), len(miss))



def sat_label(name: str) -> str:
    """'GAOFEN_10R_44622' → 'GAOFEN-10R' (NORAD 번호를 떼고 밑줄을 줄표로)."""
    return name.rsplit("_", 1)[0].replace("_", "-")


# 데이터 파일에서 로마자 발음 기호가 "?"로 깨진 도시 이름 (그림에 나오는 한반도 도시만 고친다)
_NAME_FIX = {"Hamh?ng": "Hamhung", "Sin?iju": "Sinuiju", "Sariw?n-si": "Sariwon-si"}


def task_label(tid) -> str:
    """'dist0:M0517' → '분포0 M0517', 'cities_03:Seoul' → '도시 Seoul'."""
    tag, name = str(tid).split(":", 1)
    tag = {"dist0": "분포0", "dist1": "분포1"}.get(tag, "도시")
    name = _NAME_FIX.get(name, name)
    name = name if len(name) <= 12 else name[:11] + "…"
    return f"{tag} {name}"


def repel(ax, xy_px, start, n_iter=200, min_d=16.0):
    """라벨 위치 (픽셀)를 서로, 그리고 점들에서 min_d 이상 떨어뜨린다. 간단한 반발 반복."""
    lab = np.array(start, dtype=float)
    pts = np.array(xy_px, dtype=float)
    for _ in range(n_iter):
        moved = False
        for i in range(len(lab)):
            for other in list(lab[:i]) + list(lab[i + 1:]) + list(pts):
                d = lab[i] - other
                dist = np.hypot(*d)
                if dist < min_d:
                    lab[i] += (d / dist if dist > 1e-6 else np.array([1.0, 0.0])) * (min_d - dist) * 0.5
                    moved = True
        if not moved:
            break
    return lab



# ---------------------------------------------------------------- 자세와 전환 시간

EXAMPLE = "cities_01:Seoul"


def fig_attitude(plt, inst, sol):
    """실제 요청 하나 (서울)의 시간창에서 시각에 따라 자세가 바뀌는 모습과 전환 시간 함수."""
    from aeos.instance import local_time, satellite_of
    from aeos.transition import transition_time

    t = inst.task(EXAMPLE)
    names = inst.meta["satellites"]
    idx = inst.meta["satellite_index"]
    shot = next((o for o in sol.observations if o.task_id == EXAMPLE), None)
    print("example", t.id, "p", t.priority, "d", t.duration, "windows", len(t.windows))
    for w in t.windows:
        s_ = satellite_of(w)
        a0, a1 = w.attitude(w.start), w.attitude(w.end)
        print(f"  {sat_label(names[idx.index(s_)]):14s} orbit {w.orbit % 100000:3d} "
              f"{local_time(w, w.start) / 3600:6.2f}h  {w.end - w.start:5.0f}s  "
              f"roll {a0[0]:6.1f}->{a1[0]:6.1f} pitch {a0[1]:6.1f}->{a1[1]:6.1f} yaw {a0[2]:6.1f}->{a1[2]:6.1f}"
              + ("   <== shot at +%.0fs" % (shot.start - w.start) if shot and shot.window == w.index else ""))
    w = t.windows[shot.window] if shot else max(t.windows, key=lambda w_: w_.end - w_.start)

    fig, (a, b) = plt.subplots(1, 2, figsize=(8, 4.5), width_ratios=[1.12, 1])
    tt = np.arange(w.start, w.end + 0.5, 1.0)
    att = np.array([w.attitude(x) for x in tt])
    x = tt - w.start
    for k, (lab, c) in enumerate((("roll", C_LRDP), ("pitch", C_ALNS), ("yaw", C_GREEDY))):
        a.plot(x, att[:, k], color=c, lw=2.2, label=lab)
    # 두 설명은 roll 곡선과 yaw 곡선 사이의 빈 곳에, 위아래로 엇갈리게 둔다 (폭이 좁아 같은 높이면 겹침)
    for xx, txt, yy in ((0, "일찍 찍으면", 17), (x[-1] - t.duration, "늦게 찍으면", -5)):
        at = w.attitude(w.start + xx)
        a.axvline(xx, color=C_MUTED, lw=1.1, ls="--")
        a.text(xx + (2 if xx == 0 else -2), yy, f"{txt}\nroll {at[0]:.0f}, pitch {at[1]:.0f}, yaw {at[2]:.0f} (도)",
               fontsize=9, color=C_INK, ha="left" if xx == 0 else "right", va="top", linespacing=1.3,
               bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.85))
    a.set_ylim(-64, 52)
    a.axhline(0, color=C_MUTED, lw=0.6)
    a.set_xlabel("시간창 시작 후 (초)")
    a.set_ylabel("목표를 보기 위한 자세 (도)")
    sat = sat_label(names[idx.index(satellite_of(w))])
    a.set_title(f"서울을 {sat}에서 볼 때:\n찍는 시각에 따라 자세가 다르다", loc="left", fontsize=11.5)
    a.legend(loc="lower center", ncol=3, handlelength=1.4, columnspacing=1.2, borderaxespad=0.2)

    dg = np.linspace(0, 150, 601)
    b.plot(dg, [transition_time(v, inst.agility) for v in dg], color=C_LRDP, lw=2.2)
    for v, lab in ((8, "작은 기동"), (60, "왼쪽 30° → 오른쪽 30°"), (120, "큰 기동")):
        tv = transition_time(v, inst.agility)
        b.scatter([v], [tv], s=40, color=C_INK, zorder=4)
        # 곡선이 오른쪽 위로 올라가므로 설명은 곡선의 왼쪽 위나 오른쪽 아래에 둔다
        dx, dy, ha, va = {8: (9, -3, "left", "top"), 60: (7, -5, "left", "top"), 120: (-8, 4, "right", "bottom")}[v]
        b.annotate(f"{lab}\n{v}° → {tv:.0f}초", (v, tv), xytext=(dx, dy), textcoords="offset points",
                   fontsize=9, color=C_INK, ha=ha, va=va, linespacing=1.3)
    for e in (10, 30, 60, 90):
        b.axvline(e, color=C_GRID, lw=1)
    b.set_xlabel("자세 변화량\nΔg = |Δroll| + |Δpitch| + |Δyaw| (도)")
    b.set_ylabel("자세 전환 시간 (초)")
    b.set_title("자세를 많이 바꿀수록\n다음 촬영까지 오래 기다린다", loc="left", fontsize=11.5)
    b.set_ylim(0, 75)
    fig.text(0.01, 0.012, f"자료: EOS-Bench 시간창의 1초 간격 자세 각도 (요청 '서울', 24시간 0시 인스턴스),\n전환 시간 식은 EOS-Bench의 "
             f"Standard-Agility 모델.", fontsize=9, color=C_MUTED, linespacing=1.45)
    margins(fig, 0.62, 0.12, 0.6, 1.25, wspace=0.3)
    fig.savefig(OUT / "fig5_attitude.png", dpi=250)
    plt.close(fig)


# ---------------------------------------------------------------- 개념도

def fig_concept(plt):
    """손으로 만든 작은 예: 위성 2대, 요청 6건. 네트워크와 해, 두 묶음 제약을 한 그림에."""
    from matplotlib.patches import FancyArrowPatch

    C_A, C_B, C_OK = C_LRDP, C_ALNS, "#3f7a52"
    fig, ax = plt.subplots(figsize=(8, 5.3))
    ax.set_axis_off()
    ax.set_xlim(-1.2, 10.6)
    ax.set_ylim(-1.0, 6.6)
    lanes = {  # 위성: (띠 아래 y, 띠 높이, 색, [(요청, y, 노드 시각들)])
        "A": (2.55, 3.1, C_A, [("요청 1", 5.0, [1.0, 1.5, 2.0]), ("요청 2", 4.3, [2.4, 2.9, 3.4]),
                               ("요청 3", 3.6, [3.4, 3.9, 4.4]), ("요청 4", 2.9, [6.6, 7.1, 7.6])]),
        "B": (-0.35, 2.15, C_B, [("요청 5", 1.4, [4.3, 4.8, 5.3]), ("요청 2", 0.7, [5.7, 6.2, 6.7]),
                                 ("요청 6", 0.0, [7.8, 8.3, 8.8])]),
    }
    pos = {}
    for sat, (yb, h, col, rows_) in lanes.items():
        ax.add_patch(plt.Rectangle((-1.1, yb), 11.6, h, color=col, alpha=0.06, lw=0))
        ax.text(-1.0, yb + h - 0.08, f"위성 {sat}", fontsize=12.5, color=col, va="top")
        for name, y, ts in rows_:
            ax.plot([ts[0] - 0.15, ts[-1] + 0.15], [y, y], color="#d9d8d3", lw=8, solid_capstyle="round", zorder=1)
            star = "★ " if name == "요청 2" else ""
            ax.text(ts[0] - 0.32, y, star + name, ha="right", va="center", fontsize=10, color=C_INK)
            for k, t in enumerate(ts):
                ax.scatter([t], [y], s=34, color="#b9b8b3", zorder=3)
                pos[(sat, name, k)] = (t, y)
        ymid = yb + h / 2 - 0.1
        pos[(sat, "s")] = (-0.1, ymid)
        pos[(sat, "f")] = (10.0, ymid)
        for key, lab in (("s", "시작"), ("f", "끝")):
            x, y = pos[(sat, key)]
            ax.scatter([x], [y], s=620, color="white", edgecolor=col, lw=1.6, zorder=4)
            ax.text(x, y, lab, ha="center", va="center", fontsize=9, color=col, zorder=5)

    def arrow(a, b, color, lw, alpha=1.0, z=2, shrink=7):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=10, color=color, lw=lw,
                                     alpha=alpha, shrinkA=shrink, shrinkB=shrink, zorder=z))

    # 요청 1 가운데 노드에서 나가는 간선 (가능한 것만 그림)
    u = pos[("A", "요청 1", 1)]
    for key in [("A", "요청 2", 1), ("A", "요청 2", 2), ("A", "요청 3", 0), ("A", "요청 3", 1)]:
        arrow(u, pos[key], "#9fbfa8", 1.1)
    # 갈 수 없는 쌍: 요청 1 마지막 노드 → 요청 2 첫 노드
    a, b = pos[("A", "요청 1", 2)], pos[("A", "요청 2", 0)]
    ax.plot([a[0], b[0]], [a[1], b[1]], color=C_BAD, lw=1.4, ls="--", zorder=2)
    mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
    ax.scatter([mx], [my], marker="x", s=60, color=C_BAD, lw=1.6, zorder=5)
    ax.annotate("간선 없음: 요청 1을 늦게 찍으면\n자세를 바꾸는 사이 요청 2의 시작이 지난다", (mx, my), xytext=(2.9, 6.2),
                fontsize=9.5, color=C_BAD, va="center", arrowprops=dict(arrowstyle="-", color=C_BAD, lw=0.8))
    v3 = pos[("A", "요청 3", 1)]
    g = (u[0] + 0.85 * (v3[0] - u[0]), u[1] + 0.85 * (v3[1] - u[1]))
    ax.annotate("간선: 앞 촬영 끝 + 전환 시간 ≤ 다음 촬영 시작", g, xytext=(-0.3, 2.75), fontsize=9.5, color=C_OK,
                va="center", arrowprops=dict(arrowstyle="-", color=C_OK, lw=0.8))

    # 해의 경로
    pathA = [("A", "s"), ("A", "요청 1", 1), ("A", "요청 3", 2), ("A", "요청 4", 1), ("A", "f")]
    pathB = [("B", "s"), ("B", "요청 5", 1), ("B", "요청 2", 1), ("B", "요청 6", 2), ("B", "f")]
    for path, c in ((pathA, C_A), (pathB, C_B)):
        for a_, b_ in zip(path, path[1:]):
            arrow(pos[a_], pos[b_], c, 2.4, z=6, shrink=13 if "s" in a_ or "f" in b_ else 7)
        for n_ in path[1:-1]:
            ax.scatter(*pos[n_], s=120, color=c, edgecolor="white", lw=1.5, zorder=7)

    # 궤도 경계 (위성 A)
    xb = 5.6
    ax.plot([xb, xb], [2.6, 5.55], color=C_MUTED, lw=1.1, ls="--")
    ax.text(xb - 0.12, 5.45, "궤도 k", ha="right", fontsize=9.5, color=C_MUTED)
    ax.text(xb + 0.12, 5.45, "궤도 k+1", ha="left", fontsize=9.5, color=C_MUTED)
    ax.text(8.0, 4.6, "궤도마다 최대 10장\n(위성 A의 경로가 궤도 하나에서\n지날 수 있는 노드 수)", fontsize=9.5,
            color=C_MUTED, ha="center", va="center")
    # 두 위성을 묶는 제약
    ax.text(5.0, 2.2, "★ 요청 2는 위성 A, B 모두에서 보이지만 모든 위성을 통틀어 한 번만 찍는다 (여기서는 B가 찍음)",
            ha="center", va="center", fontsize=9.5, color=C_INK)

    ax.annotate("", xy=(10.4, -0.75), xytext=(-0.1, -0.75), arrowprops=dict(arrowstyle="-|>", color=C_MUTED, lw=1.1))
    ax.text(10.4, -0.9, "시간", ha="right", va="top", fontsize=9.5, color=C_MUTED)
    fig.text(0.012, 1 - 0.22 / 5.3, "촬영 기회 네트워크와 해 (작은 예: 위성 2대, 요청 6건)", fontsize=12, color=C_INK, va="center")
    fig.text(0.012, 0.012, "회색 막대 = 시간창, 회색 점 = 촬영 시작 후보 (노드), 굵은 선 = 위성마다 고른 경로 (해).\n"
             "간선은 같은 위성 안에서, 시간이 앞으로 가는 방향으로만 있다.", fontsize=9, color=C_MUTED, linespacing=1.45)
    margins(fig, 0.05, 0.05, 0.4, 0.5)
    fig.savefig(OUT / "fig9_concept.png", dpi=250)
    plt.close(fig)
    print("concept done")


# ---------------------------------------------------------------- A.2 위성이 사진을 찍는 방식 (설명 그림)

def fig_shooting(plt):
    """처음 보는 사람을 위한 설명 그림: 위에서 내려다본 위성 한 번의 통과. 몸을 기울여 옆의 목표를 보고 (볼 수 있는 범위),
    목표마다 볼 수 있는 시간이 짧고 (시간창), 다음 목표로 몸을 돌리는 데 시간이 들며 (그동안 지나친 목표는 놓침),
    한 바퀴에 10장까지만 찍는다. 그래서 요청이 몰린 곳에서는 무엇을 찍을지 골라야 한다."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

    fig, ax = plt.subplots(figsize=(8.2, 4.5))
    ax.set_axis_off()
    ax.set_xlim(-0.3, 10.3)
    ax.set_ylim(-2.35, 1.95)
    ax.set_aspect("equal")
    # 땅과 볼 수 있는 범위
    ax.add_patch(Rectangle((-0.3, -1.9), 10.6, 3.8, color="#f3f2ec", lw=0, zorder=0))
    ax.add_patch(Rectangle((-0.3, -1.25), 10.6, 2.5, color=C_LRDP, alpha=0.07, lw=0, zorder=1))
    for y in (-1.25, 1.25):
        ax.plot([-0.3, 10.3], [y, y], color=C_LRDP, lw=0.8, ls=":", alpha=0.7, zorder=1)
    ax.text(10.25, -1.32, "몸을 기울여 볼 수 있는 범위 (좌우·앞뒤 각 45°)", ha="right", va="top", fontsize=9.5, color=C_LRDP)
    ax.plot([-0.3, 10.3], [0, 0], color=C_MUTED, lw=1.0, ls="--", zorder=2)
    ax.text(-0.25, -0.12, "위성 바로 아래 지점이 지나는 길", ha="left", va="top", fontsize=9, color=C_MUTED)

    def sat_icon(x, y=0.0, alpha=1.0):
        ax.add_patch(Rectangle((x - 0.13, y - 0.11), 0.26, 0.22, color=C_INK, alpha=alpha, zorder=8))
        for dy in (-0.42, 0.2):
            ax.add_patch(Rectangle((x - 0.07, y + dy), 0.14, 0.22, color=C_LRDP, alpha=0.85 * alpha, zorder=8))

    tg = {"A": (1.9, 0.75, 9), "B": (3.0, -0.95, 10), "C": (4.6, 0.35, 5), "D": (6.4, -0.6, 8), "E": (6.9, 0.85, 3),
          "F": (8.7, -0.75, 9)}
    shot = {"A": 1.2, "C": 4.0, "D": 5.9, "F": 8.4}  # 찍는 순간의 위성 위치
    for k, (x, y, p_) in tg.items():
        missed = k in ("B", "E")
        col = C_BAD if k == "B" else ("#9a9a9a" if missed else C_ALNS)
        ax.scatter([x], [y], s=430, color="white", edgecolor=col, lw=2.0, zorder=6)
        ax.text(x, y, str(p_), ha="center", va="center", fontsize=11, color=col, zorder=7)
        ax.text(x + 0.3, y + 0.2 if k != "E" else y + 0.28, f"요청 {k}", fontsize=9, color=C_INK, zorder=7)
    for k, sx in shot.items():
        x, y, _ = tg[k]
        ax.plot([sx, x], [0, y], color=C_ALNS, lw=2.0, zorder=5)
        sat_icon(sx, alpha=0.35)
    sat_icon(9.7)
    ax.add_patch(FancyArrowPatch((9.85, 0), (10.3, 0), arrowstyle="-|>", mutation_scale=14, color=C_INK, lw=1.5, zorder=8))
    ax.text(9.7, 0.55, "지금 위성\n(초속 약 7km)", ha="center", va="bottom", fontsize=9, color=C_INK)
    # A를 찍은 뒤 B 쪽으로 몸을 돌리는 동안 B를 지나친다
    ax.add_patch(FancyArrowPatch((1.35, 0.25), (2.95, 0.22), connectionstyle="arc3,rad=-0.45", arrowstyle="-|>",
                                 mutation_scale=11, color=C_BAD, lw=1.4, ls="--", zorder=6))
    ax.annotate("A를 찍고 반대쪽 B로 몸을 돌리는 데 약 40초.\n그동안 280km를 지나 B를 놓친다 (자세 전환 시간)",
                (3.0, -0.95), xytext=(0.0, -2.2), fontsize=9.5, color=C_BAD, va="center",
                arrowprops=dict(arrowstyle="-", color=C_BAD, lw=0.8))
    # 시간창: 위성이 이 구간에 있을 때만 D를 볼 수 있다
    ax.annotate("", xy=(7.6, -1.6), xytext=(5.2, -1.6), arrowprops=dict(arrowstyle="<->", color=C_GRB, lw=1.4))
    ax.text(6.4, -1.75, "D의 시간창: 위성이 이 구간을 지나는 몇 분 동안만 D를 볼 수 있다", ha="center", va="top", fontsize=9.5,
            color=C_GRB)
    ax.plot([6.4, 6.4], [-0.8, -1.55], color=C_GRB, lw=0.8, ls=":")
    # 한 바퀴 10장
    bx, by = 0.0, 1.45
    ax.text(bx, by + 0.12, "이번 바퀴에 남은 장수 (전력 때문에 한 바퀴 10장)", fontsize=9.5, color=C_INK, va="bottom")
    for i in range(10):
        used = i < 4
        ax.add_patch(FancyBboxPatch((bx + 4.3 + i * 0.33, by + 0.05), 0.26, 0.22, boxstyle="round,pad=0.01",
                                    color=C_ALNS if used else "white", ec=C_ALNS, lw=1.0, zorder=8))
    ax.text(bx + 4.3 + 10 * 0.33 + 0.1, by + 0.16, "4장 사용", fontsize=9.5, color=C_ALNS, va="center")
    ax.text(7.28, 0.78, "← 장수를 아끼려고 버림", ha="left", va="center", fontsize=9, color="#7a7a7a")
    fig.text(0.012, 0.975, "위성이 사진을 찍는 방식: 위에서 내려다본 한 번의 통과", fontsize=12.5, color=C_INK, va="top")
    fig.text(0.012, 0.012, "원 안의 숫자 = 우선순위 (클수록 중요). 주황 선 = 찍은 순간 위성이 목표를 보는 방향, 흐린 위성 = 그때 위성의 위치.\n"
             "요청이 몰린 곳을 지날 때는 다 찍을 수 없어서, 무엇을 어느 위성이 언제 찍을지 골라야 한다. 이것을 위성 16대가 하루 내내 한다.",
             fontsize=9, color=C_MUTED, linespacing=1.5)
    margins(fig, 0.1, 0.1, 0.45, 0.55)
    fig.savefig(OUT / "fig0_shooting.png", dpi=250)
    plt.close(fig)
    print("shooting done")


# ---------------------------------------------------------------- B.1 요청 특성

def fig_requests(plt, inst):
    from aeos.instance import satellite_of
    pr = np.array([t.priority for t in inst.tasks])
    du = np.array([t.duration for t in inst.tasks])
    nw = np.array([len(t.windows) for t in inst.tasks])
    city = np.array([not str(t.id).startswith("dist") for t in inst.tasks])
    fig = plt.figure(figsize=(8, 5.6))
    gs = fig.add_gridspec(2, 2, hspace=0.62, wspace=0.22)
    axs = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])]
    for ax, vals, lab in ((axs[0], pr, "우선순위 (이익)"), (axs[1], du, "촬영 시간 (초)")):
        bins = np.arange(vals.min(), vals.max() + 1)
        a = [np.sum((vals == b) & ~city) for b in bins]
        c = [np.sum((vals == b) & city) for b in bins]
        ax.bar(bins, a, color=C_LRDP, width=0.8, label="분포 요청")
        ax.bar(bins, c, bottom=a, color=C_ALNS, width=0.8, label="도시 요청", edgecolor="white", lw=0.8)
        ax.set_xlabel(lab)
        ax.set_xticks(bins)
        ax.grid(axis="x", visible=False)
    axs[0].set_ylabel("요청 수")
    axs[2].set_ylabel("요청 수")
    for a_ in axs[:2]:
        a_.set_ylim(0, a_.get_ylim()[1] * 1.3)
    axs[0].legend(loc="upper left", ncol=2, handlelength=1.2, columnspacing=1.0)
    axs[0].set_title(f"우선순위: 1~10 고르게 (평균 {pr.mean():.1f})", loc="left", fontsize=11.5)
    axs[1].set_title(f"촬영 시간: 5~15초 (평균 {du.mean():.1f}초)", loc="left", fontsize=11.5)
    ax = axs[2]
    ax.hist(nw, bins=np.arange(0, nw.max() + 2) - 0.5, color=C_LRDP)
    ax.set_xlabel("요청 하나의 시간창 수 (위성 16대 합)")
    ax.set_title(f"시간창: 요청당 평균 {nw.mean():.1f}개", loc="left", fontsize=11.5)
    ax.grid(axis="x", visible=False)
    fig.text(0.01, 0.012, f"자료: EOS-Bench, 24시간 0시 인스턴스 (시간창이 있는 요청 {inst.n_tasks:,}건: 분포 {int((~city).sum()):,}, "
             f"도시 {int(city.sum()):,}).", fontsize=9, color=C_MUTED)
    margins(fig, 0.75, 0.15, 0.35, 0.95, hspace=0.62, wspace=0.25)
    fig.savefig(OUT / "fig8_requests.png", dpi=250)
    plt.close(fig)
    print("requests: prio mean", pr.mean(), "dur", du.min(), du.max(), du.mean(), "nw", nw.mean(), np.median(nw),
          "city", int(city.sum()), "dist", int((~city).sum()))


# ---------------------------------------------------------------- B절

def rows(exp):
    return [json.loads(l) for l in open(ROOT / "experiments" / "results" / exp / "results.jsonl")]


def fig_scale(plt):
    """E12·E13: 규모가 커질수록 Gurobi가 첫 쓸 만한 해 (갭 1%)에 닿는 시각."""
    e12 = rows("E12")
    cells = {}
    for r in e12:
        k = (r["horizon_h"], r["sats"])
        c = cells.setdefault(k, dict(nodes=r.get("n_nodes"), cons=r.get("n_conflicts")))
        if r["method"] == "MIP" or r["method"].startswith("GRB") or r["method"] == "mip":
            c["mip"] = r
    # 표 (experiment.md E12 기록의 'Gurobi 1% 도달' 열과 E13 프리솔브 열을 그대로 쓴다)
    reach = {(12, "S3"): 36, (12, "S7"): 105, (12, "S16"): 283, (24, "S3"): 75, (24, "S7"): 135,
             (24, "S16"): 367, (48, "S3"): 128, (48, "S7"): 298, (48, "S16"): None}
    gap60 = {  # E13: 세 Gurobi 판 중 가장 좋은 값, ALNS 시드 평균 (%)
        (12, "S3"): (0, 0.35), (12, "S7"): (6.36, 1.28), (12, "S16"): (5.54, 1.81), (24, "S3"): (2.69, 0.65),
        (24, "S7"): (6.27, 1.78), (24, "S16"): (5.41, 1.61), (48, "S3"): (3.21, 1.06), (48, "S7"): (8.82, 1.74),
        (48, "S16"): (None, 0.39)}
    gap300 = {
        (12, "S3"): (0, 0.13), (12, "S7"): (0, 0.95), (12, "S16"): (0.02, 1.12), (24, "S3"): (0, 0.36),
        (24, "S7"): (0, 1.00), (24, "S16"): (5.41, 1.20), (48, "S3"): (0, 0.82), (48, "S7"): (0.07, 0.83),
        (48, "S16"): (1.70, 0.34)}
    order = [(12, "S3"), (24, "S3"), (12, "S7"), (48, "S3"), (24, "S7"), (12, "S16"), (48, "S7"), (24, "S16"),
             (48, "S16")]
    order.sort(key=lambda k: cells[k]["nodes"])

    # 위: 규모와 Gurobi 1% 도달 시각, 아래: 같은 예산에서의 갭 (폭 8인치에 읽히도록 위아래로)
    fig, (a, b) = plt.subplots(2, 1, figsize=(8, 7.9), height_ratios=[1, 1])
    nodes = np.array([cells[k]["nodes"] for k in order])
    for k in order:
        x = cells[k]["nodes"]
        y = reach[k]
        lab = f"{k[0]}h {k[1]}"
        if y is None:
            a.scatter([x], [900], marker="^", s=70, color=C_BAD, zorder=4)
            a.annotate(f"{lab}\n600초 안에 못 닿음", (x, 900), xytext=(-9, -24), textcoords="offset points",
                       ha="right", fontsize=9.5, color=C_INK)
        else:
            a.scatter([x], [y], s=55, color=C_GRB, edgecolor="white", lw=1.2, zorder=4)
            dx, dy = {(48, "S3"): (6, -12), (24, "S7"): (6, 2), (48, "S7"): (6, -12), (12, "S16"): (-6, 6)}.get(
                k, (6, -3))
            a.annotate(lab, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=9.5, color=C_INK,
                       ha="right" if dx < 0 else "left")
    for T, txt in ((60, "60초 (긴급 재계획)"), (300, "300초 (정규 계획)")):
        a.axhline(T, color=C_MUTED, lw=1, ls="--")
        a.text(nodes.min() * 0.9, T * 1.06, txt, fontsize=9.5, color=C_MUTED)
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_ylim(20, 1300)
    a.set_xlabel("네트워크 노드 수 (Δt=10초)")
    a.set_ylabel("Gurobi가 갭 1% 안의 해를\n처음 낸 시각 (초)")
    a.set_title("규모가 커지면 Gurobi의 첫 쓸 만한 해가 늦어진다 (E12)", loc="left", fontsize=12)

    xs = np.arange(len(order))
    wdt = 0.2
    for j, (gd, T) in enumerate(((gap60, 60), (gap300, 300))):
        g = [gd[k][0] for k in order]
        al = [gd[k][1] for k in order]
        gx = xs + (j - 0.5) * 2 * wdt - wdt / 2
        gv = [v if v is not None else 0 for v in g]
        b.bar(gx, gv, width=wdt * 0.92, color=C_GRB if T == 300 else "#8fd6bc",
              label=f"Gurobi {T}초 (세 판 중 최선)")
        b.bar(gx + wdt, al, width=wdt * 0.92, color=C_ALNS if T == 300 else "#f5b394", label=f"ALNS {T}초")
        for x, v in zip(gx, g):
            if v is None:
                b.text(x, 0.12, "해 없음", ha="center", va="bottom", rotation=90, fontsize=9, color=C_BAD)
            elif v < 0.05:  # 막대 폭이 좁아 두 자 이상은 세로로
                b.text(x, 0.08, f"{v:g}", ha="center", va="bottom", rotation=90 if len(f"{v:g}") > 1 else 0,
                       fontsize=9, color=C_MUTED)
    b.set_xticks(xs, [f"{k[0]}h {k[1]}" for k in order])
    b.set_ylabel("상한 대비 갭 (%)")
    b.set_title("같은 시간 예산에서 해의 질 (E13, 9칸)", loc="left", fontsize=12)
    b.set_ylim(0, 11.2)
    b.legend(ncol=2, loc="upper left")
    b.grid(axis="x", visible=False)
    fig.text(0.01, 0.008, "자료: experiments/results/E12, E13. 위성 3·7·16대 × 12·24·48시간, 요청 3,000건.\n"
             "Gurobi 8스레드 (충돌 쌍·클리크 모형, 탐욕 시작해), ALNS 1스레드 시드 3개 평균.\n"
             "아래 가로축은 노드 수 순서. 48h S16은 Gurobi 상한이 없어 자명한 상한 (우선순위 합 15,675) 대비 갭이다.",
             fontsize=9, color=C_MUTED, linespacing=1.45)
    margins(fig, 0.95, 0.15, 0.35, 1.08, hspace=0.42)
    fig.savefig(OUT / "fig12_scale.png", dpi=250)
    plt.close(fig)
    print("b1 done")


def e17_ub():
    """E17 기준 상한: 인스턴스마다 Gurobi 상한과 LR-DP 상한 중 작은 것 (summary.json)."""
    return {f"{d['k'][0]}h_s{d['k'][1]}": d["ub"] for d in json.loads((ROOT / "experiments/results/E17/summary.json").read_text())}


def fig_curve(plt):
    """E17 24h 0시: 시간에 따른 최선해 (상한 대비 갭)."""
    rs = [r for r in rows("E17") if r["key"].startswith("24h_s0_")]
    ub = e17_ub()["24h_s0"]
    gap = lambda v: 100 * (ub - v) / ub  # noqa: E731
    Ts = [10, 30, 60, 120, 300]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    grb = next(r for r in rs if r["method"] == "GRB")
    tr = np.array([[t, v] for t, v, _ in grb["trace"]])
    tt = np.concatenate([tr[:, 0], [grb["solve_s"] + grb["model_build_s"] + grb["net_build_s"] + grb["greedy_s"]]])
    vv = np.concatenate([tr[:, 1], [tr[-1, 1]]])
    ax.step(tt, gap(vv), where="post", color=C_GRB, lw=2.2, label="Gurobi (8스레드)")
    al = [r for r in rs if r["method"].startswith("ALNS")]
    am = [np.mean([r["best_at"][str(T)] for r in al]) for T in Ts]
    ax.plot(Ts, gap(np.array(am)), color=C_ALNS, lw=2.2, marker="o", ms=6, label="ALNS (1스레드, 시드 5개 평균)")
    for meth, lab, ls in (("LRDP-1", "LR-DP (1스레드)", "-"), ("LRDP-8", "LR-DP (8스레드)", ":")):
        r = next(x for x in rs if x["method"] == meth)
        ax.plot(Ts, gap(np.array([r["best_at"][str(T)] for T in Ts])), color=C_LRDP, lw=2.2, ls=ls, marker="o", ms=6,
                label=lab)
    g = next(r for r in rs if r["method"] == "greedy")
    ax.axhline(gap(g["best"]), color=C_GREEDY, lw=1.3, ls="--")
    ax.text(420, gap(g["best"]) + 0.15, f"탐욕 {gap(g['best']):.1f}%", fontsize=9.5, color=C_MUTED, ha="left")
    b0 = grb["net_build_s"] + grb["greedy_s"]
    b1 = b0 + grb["model_build_s"]
    b2 = b1 + grb["presolve_s"]
    ymax = max(7.2, gap(tr[0, 1]) + 0.8)
    for x0, x1, txt in ((b0, b1, "모형 구성"), (b1, b2, "Gurobi 전처리")):
        ax.axvspan(x0, x1, color="#8a8985", alpha=0.07 if txt == "모형 구성" else 0.12, lw=0)
        ax.text(np.sqrt(x0 * x1), ymax - 0.45, txt, ha="center", fontsize=9.5, color=C_MUTED)
    for T in (60, 300):
        ax.axvline(T, color=C_MUTED, lw=1.1, ls="--")
        ax.text(T * 1.04, 3.55, f"{T}초", fontsize=9.5, color=C_MUTED, va="center")
    ax.set_xscale("log")
    ax.set_xlim(8, 1400)
    ax.set_ylim(-0.1, ymax)
    ax.set_xlabel("벽시계 시간 (초, 네트워크·모형 구성 포함)")
    ax.set_ylabel("상한 대비 갭 (%)")
    fig.text(0.55 / 8, 1 - 0.22 / 4.5, f"24시간 0시 인스턴스: 시간에 따른 최선해 (기준 상한 {ub:,.0f})", fontsize=12,
             color=C_INK, va="center")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.87))
    t1 = next(t for t, v, _ in grb["trace"] if (ub - v) / ub <= 0.01)
    ax.annotate(f"뿌리 노드에서\n좋은 해가 나옴\n({t1:.0f}초)", (t1, 0.6), xytext=(-12, 22), textcoords="offset points",
                ha="right", fontsize=9.5, color=C_INK, arrowprops=dict(arrowstyle="-", color=C_MUTED, lw=0.9))
    fig.text(0.01, 0.012, f"자료: experiments/results/E17 (Colab CPU 8코어). Gurobi는 {tr[0, 0]:.0f}초에 탐욕 시작해 "
             f"({gap(tr[0, 1]):.1f}%)를 받고, {t1:.0f}초에 갭 1% 안으로 들어간다.", fontsize=9, color=C_MUTED)
    margins(fig, 0.75, 0.15, 0.45, 0.95)
    fig.savefig(OUT / "_curve.png", dpi=250)
    plt.close(fig)
    print("b2 done; grb first", tr[0].tolist(), "t1", t1, "greedy gap", gap(g["best"]), "build", b0, b1, b2)


def fig_gurobi_time(plt):
    """E17 9개 인스턴스: Gurobi 시간이 어디에 쓰이나 (48h는 메모리 초과로 죽음)."""
    rs = {f"{r['horizon_h']}h_s{r['start_h']}": r for r in rows("E17") if r["method"] == "GRB"}
    keys = [f"{h}h_s{s}" for h, s in [(24, 0), (24, 24), (24, 48), (24, 72), (24, 96), (24, 120), (48, 0), (48, 48), (48, 96)]]
    ubs = e17_ub()
    fig, ax = plt.subplots(figsize=(8, 5.2))
    ax.grid(axis="y", visible=False)
    labs = []
    out = []
    for i, k in enumerate(keys):
        r = rs.get(k)
        h, s0 = k.split("_s")
        if r is None or r.get("status") == "crashed":
            ax.barh(i, 1250, left=0, color="#f6e3e3", height=0.62, edgecolor="white", lw=1)
            ax.text(15, i, "모형을 만든 뒤 첫 LP를 푸는 중 메모리 (50GB) 초과로 프로세스가 죽음 (세 번 모두)", va="center",
                    fontsize=9, color=C_BAD, zorder=4, bbox=dict(boxstyle="square,pad=0.15", fc="#f6e3e3", ec="none"))
            labs.append(f"{h} {s0}시  (변수 약 100만)")
            out.append((k, "crashed"))
            continue
        ub = ubs[k]
        pre = r["net_build_s"] + r["greedy_s"]
        build = r["model_build_s"]
        ps = r["presolve_s"]
        t1 = next((t for t, v, _ in r["trace"] if (ub - v) / ub <= 0.01), None)
        for x0, wdt, c in [(0, pre, "#c9c8c3"), (pre, build, "#8fd6bc"), (pre + build, ps, C_GRB)]:
            ax.barh(i, wdt, left=x0, color=c, height=0.62, edgecolor="white", lw=1)
        if t1:
            ax.scatter([t1], [i], marker="D", s=36, color=C_INK, zorder=5)
        labs.append(f"{h} {s0}시  ({r['n_vars'] / 1e3:,.0f}k 변수, {r['n_constrs'] / 1e6:.1f}M 제약)")
        out.append((k, round(pre, 1), round(build, 1), round(ps, 1), t1, r.get("max_rss_gb"), r.get("root_lp"), r.get("best"), r.get("bound")))
    ax.set_yticks(range(len(keys)), labs)
    ax.invert_yaxis()
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    for T in (60, 300):
        ax.axvline(T, color=C_BAD, lw=1.2, ls="--")
        ax.text(T + 8, -0.42, f"{T}초", fontsize=9.5, color=C_BAD, va="bottom")
    ax.set_ylim(len(keys) - 0.5, -0.95)
    hs = [Patch(color="#c9c8c3", label="네트워크 + 탐욕 시작해"), Patch(color="#8fd6bc", label="모형 구성 (파이썬 → Gurobi)"),
          Patch(color=C_GRB, label="Gurobi 전처리 (presolve)"),
          Line2D([], [], marker="D", ls="", color=C_INK, label="갭 1% 안의 해가 처음 나온 시각")]
    fig.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.5, 0.2 / 5.2), ncol=2, columnspacing=2.0)
    ax.set_xlim(0, 1300)
    ax.set_xlabel("벽시계 시간 (초)")
    fig.text(0.55 / 8, 1 - 0.22 / 5.2, "주 문제 9개에서 Gurobi가 탐색을 시작하기 전까지 쓰는 시간 (E17, 8스레드)", fontsize=12,
             color=C_INK, va="center")
    fig.text(0.01, 0.012, "자료: experiments/results/E17. 클리크 모형, 탐욕 시작해, MIPFocus=1, 1200초 제한, 메모리 50GB 세션.",
             fontsize=9, color=C_MUTED)
    margins(fig, 2.6, 0.15, 0.45, 1.35)
    fig.savefig(OUT / "_gurobi_time.png", dpi=250)
    plt.close(fig)
    for o in out:
        print("b3", o)


def fig_gurobi_combo():
    """그림 (가) 24시간 0시의 시간에 따른 최선해와 (나) 9개 인스턴스의 Gurobi 시간 분해를 한 그림으로 합친다."""
    from PIL import Image, ImageDraw, ImageFont
    a = Image.open(OUT / "_curve.png").convert("RGB")
    b = Image.open(OUT / "_gurobi_time.png").convert("RGB")
    w = max(a.width, b.width)
    gap = 50  # 두 그림 모두 폭 8인치 · 250dpi라 같은 폭 (2000px)
    out = Image.new("RGB", (w, a.height + b.height + gap), "white")
    out.paste(a, ((w - a.width) // 2, 0))
    out.paste(b, ((w - b.width) // 2, a.height + gap))
    d = ImageDraw.Draw(out)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/AppleGothic.ttf", 44)  # 250dpi에서 약 12.5pt
    except OSError:
        font = ImageFont.load_default()
    d.text((14, 32), "(가)", fill=C_INK, font=font, anchor="lm")
    d.text((14, a.height + gap + 32), "(나)", fill=C_INK, font=font, anchor="lm")
    out.save(OUT / "fig13_gurobi.png")
    (OUT / "_curve.png").unlink()
    (OUT / "_gurobi_time.png").unlink()


def cmd_figures(args):
    plt = setup_mpl()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.only in (None, "b"):
        fig_scale(plt)
        fig_curve(plt)
        fig_gurobi_time(plt)
        fig_gurobi_combo()
    if args.only in (None, "context"):
        fig_context(plt)
        if args.only == "context":
            return
    if args.only == "why":
        inst = load_instance()
        d, sol = load_solution(inst)
        sat, seg, shots = pick_pass(inst, sol)
        fig_why_map(plt, inst, sol, sat, seg)
        return
    if args.only == "shooting":
        fig_shooting(plt)
        return
    if args.only in (None, "a", "concept"):
        fig_concept(plt)
    if args.only in (None, "a"):
        inst = load_instance()
        fig_requests(plt, inst)
        d, sol = load_solution(inst)
        fig_attitude(plt, inst, sol)
        sat, seg, shots = pick_pass(inst, sol)
        fig_network(plt, inst, sol, sat, seg)
        fig_timeline(plt, inst, sol, shots)
        fig_map(plt, inst, sol, sat, seg, shots)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("solve")
    s.add_argument("--time-limit", type=float, default=60.0)
    s.add_argument("--threads", type=int, default=8)
    f = sub.add_parser("figures")
    f.add_argument("--only", choices=["a", "b", "concept", "why", "context", "shooting"])
    args = ap.parse_args()
    {"solve": cmd_solve, "figures": cmd_figures}[args.cmd](args)


if __name__ == "__main__":
    main()
