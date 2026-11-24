"""보고서 A절의 설명 그림: 궤도를 도는 위성 (애니메이션), 데이터셋 구성, 파일 구조.

사용 (저장소 루트에서):
    python experiments/fig_orbit.py figures              # figures/fig6_dataset.png, fig7_data.png
    python experiments/fig_orbit.py figures --only orbit # figures/fig4_orbit.gif·png

위성 위치는 EOS-Bench와 같은 이체 (케플러) 궤도로, 파일에 적힌 궤도 요소 그대로 계산한다 (experiments/orbit.py,
scripts/regen_windows.py). 분포 요청 파일의 시간창은 이 계산으로 정확히 재현된다. 이 위치는 그림에만 쓴다.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

import orbit  # noqa: E402
from fig_report import (C_ALNS, C_GRID, C_INK, C_LRDP, C_MUTED, CACHE, OUT, coords, load_instance,  # noqa: E402
                        load_solution, sat_label, setup_mpl)

START = datetime(2025, 11, 18, 12, 0, 0, tzinfo=timezone.utc)  # 24시간 0시 인스턴스의 시작
RAW = ROOT / "data" / "processed" / "output_re_s20_fixed" / "Sats20_M100_T7d_cities_01.json"  # 시간창 재계산본 (E17)
KST = timezone(timedelta(hours=9))


def raw():
    return json.loads(RAW.read_text())


def used_satellites(r):
    from run_e12 import LADDER
    return [r["satellites"][i] for i in LADDER["S16"]]


# ---------------------------------------------------------------- 궤도를 도는 위성 (배경 지식 애니메이션)

def fig_orbit_anim(plt, sat_id="GAOFEN_10R_44622", target=("서울", 37.57, 126.98)):
    """위성 하나가 궤도를 도는 동안 지구가 돌아 지상 궤적이 서쪽으로 옮겨 가고, 목표가 볼 수 있는 범위에 들어오는 순간 (시간창)."""
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from PIL import Image
    sys.path.insert(0, str(ROOT / "scripts"))
    from regen_windows import SatTrack, geodetic_to_ecef, windows_for

    r = raw()
    sat = next(x for x in r["satellites"] if x["id"] == sat_id)
    name = sat_label(sat_id)
    seconds = np.arange(0.0, 8 * 3600 + 1, 1.0)
    mats = orbit.eci_to_ecef_matrices(START, seconds)
    tr = SatTrack(sat, mats, seconds)
    tgt, up = geodetic_to_ecef(target[1], target[2])
    win = windows_for(tr, mats, tgt, up, seconds)[0]
    w0, w1 = int(win[0]), int(win[1])
    P = tr.period
    t_start = int(w0 - 2.25 * P)
    t_end = int(w1 + 0.3 * P)
    times = sorted(set(list(range(t_start, w0 - 150, 90)) + list(range(w0 - 150, w1 + 150, 6)) + list(range(w1 + 150, t_end, 90))))
    lat, lon, alt = orbit.ecef_to_latlon(tr.r_ecef)
    R = orbit.R_EARTH
    # 보는 방향 (관성 좌표계에서 고정): 시간창 가운데의 위성 방향에서 조금 비켜서
    k_mid = (w0 + w1) // 2
    view_eci = tr.r_eci[k_mid] / np.linalg.norm(tr.r_eci[k_mid])
    view_eci = view_eci + 0.35 * np.cross([0, 0, 1.0], view_eci)
    view_eci /= np.linalg.norm(view_eci)
    ring = tr.r_eci[k_mid - int(P / 2):k_mid + int(P / 2):20]
    globe = ccrs.Globe(semimajor_axis=R, semiminor_axis=R, ellipse=None)
    orbit_no = lambda t: int((t - t_start + (P - ((w0 - t_start) % P)) * 0) // P)  # noqa: E731
    track_cols = ["#b9b8b3", "#8a8985", C_LRDP]
    frames = []
    for fi, t in enumerate(times + [times[-1]] * 12):
        M = mats[t]
        c = M @ view_eci  # 지구 고정 좌표에서 본 보는 방향 (지구가 돌면 바뀐다)
        lat0 = float(np.degrees(np.arcsin(c[2])))
        lon0 = float(np.degrees(np.arctan2(c[1], c[0])))
        e = np.array([-np.sin(np.radians(lon0)), np.cos(np.radians(lon0)), 0.0])
        n = np.cross(c, e)

        def pj(X):
            return X @ e, X @ n, (X @ c > 0) | ((X @ e) ** 2 + (X @ n) ** 2 > R**2)

        fig = plt.figure(figsize=(12, 5.6), dpi=100)
        a = fig.add_axes([0.01, 0.1, 0.4, 0.78],
                         projection=ccrs.Orthographic(central_longitude=lon0, central_latitude=lat0, globe=globe))
        a.set_global()
        a.add_feature(cfeature.OCEAN.with_scale("110m"), facecolor="#dfe8f2")
        a.add_feature(cfeature.LAND.with_scale("110m"), facecolor="#f3f2ec")
        a.add_feature(cfeature.COASTLINE.with_scale("110m"), linewidth=0.4, edgecolor="#9a9a9a")
        a.spines["geo"].set_edgecolor("#b9b8b3")
        a.set_xlim(-1.45 * R, 1.45 * R)
        a.set_ylim(-1.45 * R, 1.45 * R)
        proj = a.projection
        rx, ry, rv = pj(np.einsum("ij,nj->ni", M, ring))
        a.plot(np.where(rv, rx, np.nan), np.where(rv, ry, np.nan), color=C_INK, lw=1.0, alpha=0.6, transform=proj, zorder=5)
        a.plot(np.where(~rv, rx, np.nan), np.where(~rv, ry, np.nan), color=C_INK, lw=0.6, ls=":", alpha=0.4,
               transform=proj, zorder=2)
        sx, sy, sv = pj(tr.r_ecef[t][None, :])
        in_win = w0 <= t <= w1
        tx, ty, tv = pj(tgt[None, :])
        a.scatter(tx, ty, marker="v", s=40, color=C_ALNS if in_win else C_INK, zorder=7, transform=proj)
        if sv[0]:
            if in_win:
                a.plot([sx[0], tx[0]], [sy[0], ty[0]], color=C_ALNS, lw=1.8, transform=proj, zorder=6)
            a.scatter(sx, sy, s=70, color=C_LRDP, edgecolor="white", lw=1.2, zorder=8, transform=proj)
        a.set_title("우주에서 본 모습 (지구가 돈다)", fontsize=10.5, loc="left")

        b = fig.add_axes([0.44, 0.17, 0.55, 0.66], projection=ccrs.PlateCarree())
        b.set_global()
        b.add_feature(cfeature.OCEAN.with_scale("110m"), facecolor="#eef2f6")
        b.add_feature(cfeature.LAND.with_scale("110m"), facecolor="#f3f2ec")
        b.add_feature(cfeature.COASTLINE.with_scale("110m"), linewidth=0.4, edgecolor="#9a9a9a")
        k0 = t_start
        lap = 0
        while k0 < t:
            k1 = min(int(k0 + P), t)
            seg_lon, seg_lat = lon[k0:k1 + 1:20], lat[k0:k1 + 1:20]
            jump = np.flatnonzero(np.abs(np.diff(seg_lon)) > 180) + 1
            for la_, lo_ in zip(np.split(seg_lat, jump), np.split(seg_lon, jump)):
                b.plot(lo_, la_, color=track_cols[min(lap, 2)], lw=1.6 if lap >= 2 else 1.2, transform=ccrs.PlateCarree())
            # 라벨은 그 바퀴가 남반구에서 적도를 북쪽으로 넘는 곳 근처에 단다
            ks = np.arange(k0, min(int(k0 + P), t))
            band = -40 + 22 * lap  # 바퀴마다 다른 위도에 라벨을 달아 겹치지 않게
            asc = ks[(lat[ks] > band - 4) & (lat[ks] < band + 4) & (np.gradient(lat[ks]) > 0)] if len(ks) > 2 else []
            if len(asc):
                m_ = int(asc[0])
                b.text(lon[m_] + 2, lat[m_], f"{lap + 1}바퀴째", fontsize=8.5, color=track_cols[min(lap, 2)],
                       transform=ccrs.PlateCarree(), ha="left", va="center")
            k0 += int(P)
            lap += 1
        b.scatter([target[2]], [target[1]], marker="v", s=50, color=C_ALNS if in_win else C_INK, zorder=6,
                  transform=ccrs.PlateCarree())
        b.text(target[2] + 2.5, target[1] + 1.5, target[0], fontsize=9.5, color=C_INK, transform=ccrs.PlateCarree())
        b.scatter([lon[t]], [lat[t]], s=60, color=C_LRDP, edgecolor="white", lw=1.2, zorder=7, transform=ccrs.PlateCarree())
        if in_win:
            b.plot([lon[t], target[2]], [lat[t], target[1]], color=C_ALNS, lw=1.8, transform=ccrs.PlateCarree())
        b.set_title("지도 위의 지상 궤적: 위성 바로 아래 지점이 지나간 길 (회색 = 지난 바퀴, 파랑 = 지금 바퀴)", fontsize=10.5, loc="left")

        kst = (START + timedelta(seconds=float(t))).astimezone(KST)
        laps_done = (t - t_start) / P
        fig.text(0.01, 0.955, f"위성 {name}: 고도 약 {np.mean(alt) / 1e3:.0f}km, 한 바퀴 {P / 60:.0f}분", fontsize=13, color=C_INK,
                 va="center")
        fig.text(0.99, 0.955, f"{kst:%m월 %d일 %H:%M:%S} (한국 시각)", fontsize=11, color=C_INK, va="center", ha="right")
        if in_win:
            msg = (f"시간창: {target[0]}이 위성에서 볼 수 있는 범위에 들어왔다.\n"
                   f"이 {w1 - w0}초 동안 몸체를 기울여 찍을 수 있다 (지금 {t - w0}초째)")
            col = C_ALNS
        elif t < w0 - 150:
            msg = (f"위성은 약 {P / 60:.0f}분에 한 바퀴를 돈다. 그동안 지구가 동쪽으로 돌아,\n"
                   f"다음 바퀴의 지상 궤적은 서쪽으로 약 {360 * P / 86164:.0f}° 옮겨 간다")
            col = C_INK
        elif t < w0:
            msg = f"{target[0]}에 가까워진다. 아직은 볼 수 있는 범위 밖이다"
            col = C_INK
        else:
            msg = f"지나쳤다. 다음 기회는 다른 위성이나 다른 날이다\n(이 위성은 이 계산 기간 안에 서울을 다시 보지 못한다)"
            col = C_INK
        fig.text(0.44, 0.095, msg, fontsize=10, color=col, va="center", linespacing=1.4)
        fig.text(0.44, 0.025, "위성 위치는 EOS-Bench 파일의 궤도 요소로 계산 (A.4 데이터 메모), 시간창은 같은 계산으로 구한 값",
                 fontsize=7.5, color=C_MUTED, va="center")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=100)
        plt.close(fig)
        buf.seek(0)
        frames.append(Image.open(buf).convert("RGB"))
        if t == min(times, key=lambda x: abs(x - (w0 + w1) // 2)) and len(frames) - 1 < len(times):
            frames[-1].save(OUT / "fig4_orbit.png")
    durs = []
    for t in times + [times[-1]] * 12:
        durs.append(120 if w0 - 150 <= t <= w1 + 150 else 110)
    pal = [f.quantize(colors=80, method=Image.Quantize.MEDIANCUT) for f in frames]
    pal[0].save(OUT / "fig4_orbit.gif", save_all=True, append_images=pal[1:], duration=durs, loop=0, optimize=True)
    print("orbit anim frames", len(frames), "window", w0, w1, "period", round(P), "next windows", len(windows_for(tr, mats, tgt, up, seconds)))

# ---------------------------------------------------------------- 데이터셋 구성

def fig_compose(plt):
    """EOS-Bench 안에서 쓰는 묶음, 12개 파일을 합치는 과정, 7일을 인스턴스 9개로 자르는 과정."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    rows = [json.loads(l) for l in open(ROOT / "experiments" / "results" / "E17" / "results.jsonl")]
    size = {}
    for r in rows:
        if r["method"] == "greedy":
            k = (r["horizon_h"], r["start_h"])
            size[k] = (r["n_tasks"], r["n_windows"], size.get(k, (0, 0, None))[2])
    for r in rows:
        if r["method"] == "GRB" and r.get("n_vars"):
            k = (r["horizon_h"], r["start_h"])
            size[k] = (size[k][0], size[k][1], r["n_vars"])

    fig = plt.figure(figsize=(12.5, 7.6))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 76)
    ax.axis("off")
    GREY, BLUE, ORANGE, GREEN = "#8a8985", C_LRDP, C_ALNS, "#3f7a52"

    def box(x, y, w, h, title, sub, color, fill=0.12):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.9", fc=color, ec=color, lw=1.4,
                                    alpha=fill))
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.9", fc="none", ec=color, lw=1.4))
        ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="center", fontsize=10, color=C_INK)
        ax.text(x + w / 2, y + (h - 3.4) / 2, sub, ha="center", va="center", fontsize=8.2, color=C_MUTED, linespacing=1.5)

    def arrow(p, q, color=C_MUTED):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=13, color=color, lw=1.2,
                                     connectionstyle="arc3,rad=0"))

    ax.text(1, 73.5, "① 어디서 왔나: EOS-Bench 안에서 이 프로젝트가 쓰는 묶음", fontsize=12, color=C_INK, va="center")
    box(1, 52, 15, 17, "EOS-Bench", "인스턴스 13,900개\n위성 1~1,000대\n요청 10~10,000건", GREY)
    box(21, 61, 19, 9, "표준 인스턴스 11,040개", "무작위 분포의 목표", BLUE)
    box(21, 49, 19, 9, "특수 인스턴스 2,860개", "그중 실제 목표 (도시) 50개", ORANGE)
    arrow((16, 63), (20.6, 65))
    arrow((16, 57), (20.6, 53.5))
    box(45, 61, 22, 9, "위성 20대 · 7일 · 요청 1,000건", "dist0: 전 지구에 고르게\ndist1: 여러 지역에 몰림", BLUE)
    box(45, 49, 22, 9, "위성 20대 · 7일 · 도시 100곳", "cities_01 ~ cities_10\n(도시 1,000곳)", ORANGE)
    arrow((40.2, 65.5), (44.6, 65.5))
    arrow((40.2, 53.5), (44.6, 53.5))
    box(72, 52, 27, 17, "합친 원본 (12개 파일)", "요청 3,000건 (분포 2,000 + 도시 1,000)\n위성 20대 중 시간창이 있는 16대\n같은 위성, 같은 시작 시각\n(2025-11-18 12:00 UTC)", GREEN)
    arrow((67.2, 65.5), (71.6, 63))
    arrow((67.2, 53.5), (71.6, 56))

    # ② 시간축
    ax.text(1, 43.5, "② 어떻게 잘랐나: 7일 원본 (2025-11-18 12:00 UTC부터)에서 계획 기간을 잘라 인스턴스 9개를 만든다", fontsize=12, color=C_INK, va="center")
    x0, x1 = 10.0, 78.0
    X = lambda h: x0 + (x1 - x0) * h / 168.0  # noqa: E731
    yb = 33.0
    ax.plot([X(0), X(168)], [yb + 5.5, yb + 5.5], color=C_INK, lw=1)
    for h in range(0, 169, 24):
        ax.plot([X(h), X(h)], [yb + 5.0, yb + 6.0], color=C_INK, lw=1)
        ax.text(X(h), yb + 7.2, f"{h}시간", ha="center", fontsize=8, color=C_MUTED)
    ax.add_patch(plt.Rectangle((X(144), yb - 10.5), X(168) - X(144), 15.2, color="#e9e8e4", lw=0))
    ax.text((X(144) + X(168)) / 2, yb - 6, "쓰지\n않음", ha="center", va="center", fontsize=8, color=C_MUTED)
    ax.text(1, yb + 1.0, "24시간 × 6\n(주 실험)", fontsize=9, color=BLUE, va="center")
    for k, s0 in enumerate(range(0, 121, 24)):
        y = yb + 1.8 - 0.0 * k
        ax.add_patch(FancyBboxPatch((X(s0) + 0.25, yb - 0.6), X(24) - X(0) - 0.5, 3.4,
                                    boxstyle="round,pad=0,rounding_size=0.5", fc=BLUE, ec="none", alpha=0.85))
        ax.text(X(s0 + 12), yb + 1.1, f"{s0}시", ha="center", va="center", fontsize=8.5, color="white")
    ax.text(1, yb - 7.0, "48시간 × 3\n(보조)", fontsize=9, color=ORANGE, va="center")
    for s0 in (0, 48, 96):
        ax.add_patch(FancyBboxPatch((X(s0) + 0.25, yb - 8.6), X(48) - X(0) - 0.5, 3.4,
                                    boxstyle="round,pad=0,rounding_size=0.5", fc=ORANGE, ec="none", alpha=0.85))
        ax.text(X(s0 + 24), yb - 6.9, f"{s0}시", ha="center", va="center", fontsize=8.5, color="white")
    t24 = [v for (h, s0), v in size.items() if h == 24]
    t48 = [v for (h, s0), v in size.items() if h == 48]
    rng = lambda xs, i: f"{min(x[i] for x in xs):,}~{max(x[i] for x in xs):,}"  # noqa: E731
    box(81, 22, 18, 19, "인스턴스 하나의 크기", f"24시간: 요청 {rng(t24, 0)}\n시간창 {rng(t24, 1)}\n노드 {rng(t24, 2)}\n\n"
        f"48시간: 요청 {rng(t48, 0)}\n시간창 약 7.5만, 노드 약 104만", GREEN, fill=0.08)
    ax.text(1, 19.5, "자를 때: 계획 기간 안에 완전히 들어가는 시간창만 남기고, 그 기간에 시간창이 하나도 없는 요청은 뺀다. "
            "그래서 요청 수가 인스턴스마다 조금 다르다.", fontsize=8.5, color=C_MUTED, va="center")

    # ③ 인스턴스 하나가 담는 것
    ax.text(1, 14, "③ 인스턴스 하나 (예: 24시간 0시)를 이 프로젝트가 쓰는 형태로", fontsize=12, color=C_INK, va="center")
    steps = [("요청 2,773건", "우선순위 1~10, 촬영 5~15초"), ("시간창 38,005개", "위성 × 요청마다, 1초 간격 자세 각도"),
             ("노드 523,034개", "시간창 안 10초 간격 시작 후보"), ("궤도 249개", "궤도마다 최대 10장 = 2,490장"),
             ("위성 16대의 경로", "네트워크 위의 해 (A.6)")]
    for k, (a, b) in enumerate(steps):
        x = 1 + k * 20
        box(x, 1.5, 17.5, 9, a, b, GREEN if k == 4 else GREY, fill=0.1)
        if k < 4:
            arrow((x + 17.7, 6), (x + 19.8, 6))
    fig.savefig(OUT / "fig6_dataset.png", dpi=170)
    plt.close(fig)
    print("compose", size)

# ---------------------------------------------------------------- 데이터 구조

def fig_data(plt):
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    r = raw()
    srm = next(s for s in r["satellites"] if s["id"].startswith("GAOFEN_10R"))  # 제안 해법이 서울을 찍은 위성
    op = srm["orbital_params"]
    ow = next(o for o in r["observation_windows"] if o["mission_id"] == "Seoul" and o["satellite_id"] == srm["id"])
    tw = ow["time_windows"][0]
    t0, t1 = datetime.fromisoformat(tw["start_time"]), datetime.fromisoformat(tw["end_time"])
    n_ang = len(tw["agile_data"]["roll_angles"])
    dur = 6.0
    n_nodes = int(np.floor(((t1 - t0).total_seconds() - dur) / 10.0 + 1e-9)) + 1

    fig = plt.figure(figsize=(12.5, 6.0))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 60)
    ax.axis("off")
    mono = ["Menlo", "AppleGothic"]

    def box(x, y, w, h, title, lines, color, sub="", keyw=12.0):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.0", fc="white", ec=color, lw=1.6))
        ax.add_patch(FancyBboxPatch((x, y + h - 5.0), w, 5.0, boxstyle="round,pad=0,rounding_size=1.0", fc=color, ec="none",
                                    alpha=0.15))
        ax.text(x + 1.2, y + h - 2.5, title, fontsize=11, color=C_INK, va="center")
        if sub:
            ax.text(x + w - 1.0, y + h - 2.5, sub, fontsize=8, color=C_MUTED, va="center", ha="right")
        for k, (key, val) in enumerate(lines):
            yy = y + h - 8.0 - 3.3 * k
            if key:
                ax.text(x + 1.2, yy, key, fontsize=8.3, color=C_MUTED, va="center", family=mono)
            ax.text(x + 1.2 + keyw, yy, val, fontsize=8.8, color=C_INK, va="center")

    box(1, 29, 37, 27, "satellites  (위성)", [
        ("id", srm["id"]),
        ("orbital_params", f"고도 {op['semi_major_axis_km'] - 6378:.0f}km, 경사 {op['inclination_deg']:.1f}° 등"),
        ("max_power_W", "500  (궤도 한 바퀴에 쓸 수 있는 전력)"),
        ("power_consumption_W", "50  (촬영 한 장)"),
        ("slew_rate_deg_per_s", "1  (초당 기동 각도)"),
        ("max_roll_angle_deg", "45  (pitch, yaw도 45)"),
    ], C_MUTED, "20대 (16대 사용)", keyw=14.5)
    box(1, 3, 37, 22, "missions  (요청)", [
        ("id", "Seoul"),
        ("target_location", "북위 37.57°, 동경 126.98°"),
        ("priority", "5  (1~10, 클수록 중요)"),
        ("duration_s", "6  (5~15초)"),
    ], C_ALNS, "파일당 100건 또는 1,000건", keyw=14.5)
    a0, a1 = tw["agile_data"], tw["agile_data"]
    box(47, 10, 32, 46, "observation_windows  (시간창)", [
        ("satellite_id", srm["id"]),
        ("mission_id", "Seoul"),
        ("start_time", f"{t0:%m-%d %H:%M:%S} UTC"),
        ("end_time", f"{t1:%m-%d %H:%M:%S} UTC"),
        ("", f"({(t1 - t0).total_seconds():.0f}초 동안 볼 수 있음)"),
        ("orbit_number", str(tw["orbit_number"])),
        ("agile_data", f"1초마다 자세 각도 {n_ang}개씩"),
        ("", f"처음: roll {a0['roll_angles'][0]:.1f}, pitch {a0['pitch_angles'][0]:.1f}"),
        ("", f"끝:   roll {a0['roll_angles'][-1]:.1f}, pitch {a0['pitch_angles'][-1]:.1f}"),
    ], C_LRDP, "위성 × 요청마다", keyw=10.5)
    box(83, 18, 16.5, 38, "이 프로젝트가 만드는 것", [
        ("", f"노드 {n_nodes}개"),
        ("", "(10초 간격 촬영 시작 후보,"),
        ("", f" {(t1 - t0).total_seconds():.0f}초 창에 6초 촬영)"),
        ("", "노드 이익 = 우선순위 5"),
        ("", f"궤도 = GAOFEN-10R의 {tw['orbit_number']}번"),
        ("", "궤도당 한도 = 500 ÷ 50"),
        ("", "  = 10장"),
        ("", "간선 = 자세 각도로"),
        ("", "  전환 시간 계산"),
    ], "#3f7a52", keyw=0.0)

    def arrow(p, q, text, tx, ty):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=14, color=C_MUTED, lw=1.3))
        if text:
            ax.text(tx, ty, text, fontsize=8, color=C_MUTED, ha="center", family=mono)

    arrow((46.7, 47), (38.3, 47), "satellite_id", 42.5, 48.3)
    arrow((46.7, 14), (38.3, 14), "mission_id", 42.5, 15.3)
    arrow((79.3, 37), (82.7, 37), "", 0, 0)
    ax.text(1, 58.8, "EOS-Bench 파일 하나의 구조와 서울 요청의 실제 값 (cities_01 파일)", fontsize=12, color=C_INK, va="center")
    ax.text(1, 1.0, "궤도 요소는 EOS-Bench가 시간창을 계산할 때 이미 쓰였다. 이 프로젝트는 시간창과 자세 각도를 그대로 읽어 네트워크를 만든다.",
            fontsize=8, color=C_MUTED, va="center")
    fig.savefig(OUT / "fig7_data.png", dpi=170)
    plt.close(fig)
    print("data box nodes", n_nodes, "angles", n_ang)


def cmd_figures(args):
    plt = setup_mpl()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.only == "orbit":
        fig_orbit_anim(plt)
        return
    fig_compose(plt)
    fig_data(plt)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("figures")
    f.add_argument("--only", choices=["data", "orbit"])
    args = ap.parse_args()
    {"figures": cmd_figures}[args.cmd](args)


if __name__ == "__main__":
    main()
