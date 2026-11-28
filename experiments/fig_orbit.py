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
from fig_report import (C_ALNS, C_BAD, C_GREEDY, C_GRID, C_INK, C_LRDP, C_MUTED, CACHE, OUT, coords, load_instance,  # noqa: E402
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
    t_still = min(times, key=lambda x: abs(x - (w0 + w1) // 2))  # 인쇄용 정지 그림: 시간창 가운데에 가장 가까운 장면
    # 그림 크기는 인치 (폭 8.125인치 × 160dpi = GIF 폭 1300픽셀). 정지 그림은 같은 장면을 250dpi로 저장한다
    FW, FH, GIF_DPI = 8.125, 4.25, 160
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

        fig = plt.figure(figsize=(FW, FH), dpi=GIF_DPI)
        a = fig.add_axes([0.05 / FW, 0.42 / FH, 3.1 / FW, 3.1 / FH],
                         projection=ccrs.Orthographic(central_longitude=lon0, central_latitude=lat0, globe=globe))
        a.set_global()
        a.add_feature(cfeature.OCEAN.with_scale("110m"), facecolor="#dfe8f2")
        a.add_feature(cfeature.LAND.with_scale("110m"), facecolor="#f3f2ec")
        a.add_feature(cfeature.COASTLINE.with_scale("110m"), linewidth=0.5, edgecolor="#9a9a9a")
        a.spines["geo"].set_edgecolor("#b9b8b3")
        a.set_xlim(-1.45 * R, 1.45 * R)
        a.set_ylim(-1.45 * R, 1.45 * R)
        proj = a.projection
        rx, ry, rv = pj(np.einsum("ij,nj->ni", M, ring))
        a.plot(np.where(rv, rx, np.nan), np.where(rv, ry, np.nan), color=C_INK, lw=1.2, alpha=0.6, transform=proj, zorder=5)
        a.plot(np.where(~rv, rx, np.nan), np.where(~rv, ry, np.nan), color=C_INK, lw=0.8, ls=":", alpha=0.4,
               transform=proj, zorder=2)
        sx, sy, sv = pj(tr.r_ecef[t][None, :])
        in_win = w0 <= t <= w1
        tx, ty, tv = pj(tgt[None, :])
        a.scatter(tx, ty, marker="v", s=55, color=C_ALNS if in_win else C_INK, zorder=7, transform=proj)
        if sv[0]:
            if in_win:
                a.plot([sx[0], tx[0]], [sy[0], ty[0]], color=C_ALNS, lw=2.0, transform=proj, zorder=6)
            a.scatter(sx, sy, s=85, color=C_LRDP, edgecolor="white", lw=1.3, zorder=8, transform=proj)
        a.set_title("우주에서 본 모습 (지구가 돈다)", fontsize=11.5, loc="left")

        b = fig.add_axes([3.27 / FW, 0.88 / FH, 4.8 / FW, 2.4 / FH], projection=ccrs.PlateCarree())
        b.set_global()
        b.add_feature(cfeature.OCEAN.with_scale("110m"), facecolor="#eef2f6")
        b.add_feature(cfeature.LAND.with_scale("110m"), facecolor="#f3f2ec")
        b.add_feature(cfeature.COASTLINE.with_scale("110m"), linewidth=0.5, edgecolor="#9a9a9a")
        k0 = t_start
        lap = 0
        while k0 < t:
            k1 = min(int(k0 + P), t)
            seg_lon, seg_lat = lon[k0:k1 + 1:20], lat[k0:k1 + 1:20]
            jump = np.flatnonzero(np.abs(np.diff(seg_lon)) > 180) + 1
            for la_, lo_ in zip(np.split(seg_lat, jump), np.split(seg_lon, jump)):
                b.plot(lo_, la_, color=track_cols[min(lap, 2)], lw=1.9 if lap >= 2 else 1.4, transform=ccrs.PlateCarree())
            # 라벨은 그 바퀴가 남반구에서 적도를 북쪽으로 넘는 곳 근처에 단다
            ks = np.arange(k0, min(int(k0 + P), t))
            band = -40 + 22 * lap  # 바퀴마다 다른 위도에 라벨을 달아 겹치지 않게
            asc = ks[(lat[ks] > band - 4) & (lat[ks] < band + 4) & (np.gradient(lat[ks]) > 0)] if len(ks) > 2 else []
            if len(asc):
                m_ = int(asc[0])
                b.text(lon[m_] + 2, lat[m_], f"{lap + 1}바퀴째", fontsize=9.5, color=track_cols[min(lap, 2)],
                       transform=ccrs.PlateCarree(), ha="left", va="center")
            k0 += int(P)
            lap += 1
        b.scatter([target[2]], [target[1]], marker="v", s=60, color=C_ALNS if in_win else C_INK, zorder=6,
                  transform=ccrs.PlateCarree())
        b.text(target[2] - 6.5, target[1] + 2, target[0], fontsize=10.5, color=C_INK, ha="right", transform=ccrs.PlateCarree())
        b.scatter([lon[t]], [lat[t]], s=75, color=C_LRDP, edgecolor="white", lw=1.3, zorder=7, transform=ccrs.PlateCarree())
        if in_win:
            b.plot([lon[t], target[2]], [lat[t], target[1]], color=C_ALNS, lw=2.0, transform=ccrs.PlateCarree())
        b.set_title("지도 위의 지상 궤적: 위성 바로 아래 지점이 지나간 길\n(회색 = 지난 바퀴, 파랑 = 지금 바퀴)", fontsize=11.5, loc="left",
                    linespacing=1.3)

        kst = (START + timedelta(seconds=float(t))).astimezone(KST)
        laps_done = (t - t_start) / P
        fig.text(0.05 / FW, 1 - 0.22 / FH, f"위성 {name}: 고도 약 {np.mean(alt) / 1e3:.0f}km, 한 바퀴 {P / 60:.0f}분", fontsize=13, color=C_INK,
                 va="center")
        fig.text(1 - 0.05 / FW, 1 - 0.22 / FH, f"{kst:%m월 %d일 %H:%M:%S} (한국 시각)", fontsize=11, color=C_INK, va="center", ha="right")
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
        fig.text(3.27 / FW, 0.55 / FH, msg, fontsize=10.5, color=col, va="center", linespacing=1.35)
        fig.text(0.05 / FW, 0.13 / FH, "위성 위치는 EOS-Bench 파일의 궤도 요소로 계산 (A.4 데이터 메모), 시간창은 같은 계산으로 구한 값",
                 fontsize=9, color=C_MUTED, va="center")
        if t == t_still and fi < len(times):
            fig.savefig(OUT / "fig4_orbit.png", dpi=250)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=GIF_DPI)
        plt.close(fig)
        buf.seek(0)
        frames.append(Image.open(buf).convert("RGB"))
    durs = []
    for t in times + [times[-1]] * 12:
        durs.append(120 if w0 - 150 <= t <= w1 + 150 else 110)
    save_gif(frames, durs, OUT / "fig4_orbit.gif", keep=[C_ALNS, C_LRDP, C_INK, C_MUTED, "#b9b8b3", "#8a8985"])
    print("orbit anim frames", len(frames), "window", w0, w1, "period", round(P), "next windows", len(windows_for(tr, mats, tgt, up, seconds)))


def save_gif(frames, durs, path, colors=96, keep=()):
    """모든 장면에 같은 팔레트를 쓰고, 앞 장면과 같은 픽셀은 투명으로 두어 GIF를 작게 저장한다 (보이는 그림은 같다).
    keep: 드물게 나오지만 팔레트에 꼭 있어야 하는 색 (예: 시간창 동안만 나오는 주황)."""
    from PIL import Image
    step = max(1, len(frames) // 24)
    sample = frames[::step]
    w, h = sample[0].size
    sheet = Image.new("RGB", (w, h * len(sample) + 200 * len(keep)), "white")
    for k, f in enumerate(sample):
        sheet.paste(f, (0, h * k))
    for k, c in enumerate(keep):  # 꼭 필요한 색을 큰 색 띠로 넣어 팔레트에 자리를 만든다
        sheet.paste(c, (0, h * len(sample) + 200 * k, w, h * len(sample) + 200 * (k + 1)))
    pal_img = sheet.quantize(colors=colors, method=Image.Quantize.MEDIANCUT)
    pal = pal_img.getpalette()[:3 * colors]
    T = colors  # 투명 색 번호
    out, prev = [], None
    for f in frames:
        idx = np.asarray(f.quantize(palette=pal_img, dither=Image.Dither.NONE))
        cur = idx.copy()
        if prev is not None:
            cur[idx == prev] = T
        prev = idx
        im = Image.fromarray(cur.astype(np.uint8), mode="P")
        im.putpalette(pal + [255, 0, 255])
        im.info["transparency"] = T
        out.append(im)
    out[0].save(path, save_all=True, append_images=out[1:], duration=durs, loop=0, optimize=False, disposal=1,
                transparency=T)

# ---------------------------------------------------------------- 그림 2: 두 계획으로 본 하루 (위성 16대 타임랩스)

def plans_data():
    """그림 2에 쓰는 자료: 요청 위치·우선순위, 두 계획 (탐욕 4종 중 최선, LR-DP 60초)의 촬영, 위성 16대의 지상 위치."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from regen_windows import SatTrack
    from aeos.greedy import KEYS, greedy_schedule
    from aeos.instance import local_time, satellite_of

    inst = load_instance()
    _, lr = load_solution(inst)
    greedy = max((greedy_schedule(inst, k) for k in KEYS), key=lambda s: s.profit).solution()
    xy = coords()
    tasks = inst.tasks
    k_of = {t.id: k for k, t in enumerate(tasks)}
    lat = np.array([xy[t.id][0] for t in tasks])
    lon = np.array([xy[t.id][1] for t in tasks])
    pri = np.array([t.priority for t in tasks])
    last_end = np.array([max(local_time(w, w.end) for w in t.windows) for t in tasks])  # 마지막 기회가 지나는 시각

    def shots(sol):
        out = [(local_time(inst.task(o.task_id).windows[o.window], o.start), k_of[o.task_id],
                satellite_of(inst.task(o.task_id).windows[o.window])) for o in sol.observations]
        return np.array(sorted(out))

    sats = raw()["satellites"]
    ids = sorted({satellite_of(w) for t in tasks for w in t.windows})
    step = 20.0
    secs = np.arange(0.0, 86400.0 + step, step)
    mats = orbit.eci_to_ecef_matrices(START, secs)
    track = {}
    for s in ids:
        la, lo, _ = orbit.ecef_to_latlon(SatTrack(sats[s], mats, secs).r_ecef)
        track[s] = (la, lo)
    return dict(lat=lat, lon=lon, pri=pri, last_end=last_end, step=step, track=track,
                plans=[("단순 규칙 (탐욕, 우선순위 순으로 넣을 수 있는 자리에)", shots(greedy)),
                       ("LR-DP (제안 해법, 60초)", shots(lr))])


def fig_plans_anim(plt, frame_s=900.0, hold=14, miss_p=3):
    """같은 위성 16대가 같은 하루를 두 계획으로 찍을 때. 위성이 돌며 요청을 찍고 (파랑), 우선순위 miss_p 이상인 요청을
    마지막 기회가 지나도록 못 찍으면 빨간 ×로 남는다. 아래 곡선은 기회가 지난 요청의 우선순위 합 (잃은 값)이 쌓이는 모습.
    궤도당 10장이라는 병목에서 무엇을 찍느냐가 둘을 가른다."""
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    import matplotlib.lines as mlines
    from PIL import Image

    from matplotlib.path import Path as MPath

    D = plans_data()
    lat, lon, pri, last_end, step, track = D["lat"], D["lon"], D["pri"], D["last_end"], D["step"], D["track"]
    names = ["단순 규칙 (탐욕)", "LR-DP (제안 해법, 60초)"]
    HALF_ORBIT = 2850.0  # 한 바퀴 약 95분의 절반 (위성 16대의 주기는 93~102분)
    VIEW_KM = 2300.0  # 볼 수 있는 대략의 범위: 찍은 순간 위성 아래 지점과 목표 사이 거리의 95% 분위 (두 계획 모두 약 2,300km)

    def view_circle(la0, lo0, n=72):
        """위성 바로 아래 지점에서 VIEW_KM 떨어진 점들 (지도 위 원). 날짜변경선에서 끊는다."""
        d = VIEW_KM / 6371.0
        b = np.linspace(0, 2 * np.pi, n)
        p1, l1 = np.radians(la0), np.radians(lo0)
        p2 = np.arcsin(np.sin(p1) * np.cos(d) + np.cos(p1) * np.sin(d) * np.cos(b))
        l2 = l1 + np.arctan2(np.sin(b) * np.sin(d) * np.cos(p1), np.cos(d) - np.sin(p1) * np.sin(p2))
        la2, lo2 = np.degrees(p2), (np.degrees(l2) + 180) % 360 - 180
        lo2[np.where(np.abs(np.diff(lo2)) > 180)[0]] = np.nan
        return lo2, la2

    # 위성 모양 표식: 가운데 몸체와 양옆 태양 전지판
    rect = lambda x0, x1, y0, y1: [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]  # noqa: E731
    verts, codes = [], []
    for r_ in (rect(-1.0, -0.38, -0.22, 0.22), rect(-0.3, 0.3, -0.36, 0.36), rect(0.38, 1.0, -0.22, 0.22)):
        verts += r_
        codes += [MPath.MOVETO] + [MPath.LINETO] * 3 + [MPath.CLOSEPOLY]
    SAT_MARKER = MPath(verts, codes)
    cols = [C_GREEDY, C_LRDP]
    final = []
    for _, S in D["plans"]:
        f_ = np.zeros(len(pri), bool)
        f_[S[:, 1].astype(int)] = True
        final.append(f_)
    # 잃은 값 곡선: 기회가 지난 시각마다 못 찍은 요청의 우선순위를 더한다
    grid = np.arange(0.0, 86400.0 + 1, 300.0)
    lost = [np.array([pri[~f_ & (last_end <= g)].sum() for g in grid]) for f_ in final]
    pc = ccrs.PlateCarree()
    FW, FH, GIF_DPI = 8.125, 9.8, 130
    fig = plt.figure(figsize=(FW, FH), dpi=GIF_DPI)
    maps = []
    for k in range(2):
        m = fig.add_axes([0.012, 0.58 - 0.35 * k, 0.976, 0.32], projection=pc)  # 지도 높이 = 폭 × 142/360
        m.set_extent([-180, 180, -82, 60], crs=pc)
        m.add_feature(cfeature.OCEAN.with_scale("110m"), facecolor="#eef2f6")
        m.add_feature(cfeature.LAND.with_scale("110m"), facecolor="#f3f2ec")
        m.add_feature(cfeature.COASTLINE.with_scale("110m"), linewidth=0.4, edgecolor="#a3a29e")
        m.spines["geo"].set_edgecolor("#c9c8c3")
        m.text(0.0, 1.03, names[k], transform=m.transAxes, fontsize=12, color=cols[k], ha="left", va="bottom")
        maps.append(m)
    c = fig.add_axes([0.09, 0.07, 0.55, 0.12])
    for k in range(2):
        c.plot(grid / 3600, lost[k], color=cols[k], lw=2.0, label=names[k])
    c.set_xlim(0, 24)
    c.set_xticks(range(0, 25, 3))
    c.set_ylim(0, max(l[-1] for l in lost) * 1.12)
    c.set_xlabel("경과 시간 (시간)", fontsize=9.5)
    c.set_ylabel("잃은 우선순위 합", fontsize=9.5)
    c.tick_params(labelsize=9)
    c.set_title("기회가 지난 요청의 우선순위 합 (못 찍어 잃은 값)", loc="left", fontsize=10.5)
    handles = [mlines.Line2D([], [], ls="", marker="o", ms=3.5, color="#c4c3be", label="아직 안 찍은 요청"),
               mlines.Line2D([], [], ls="", marker="o", ms=5, color=C_LRDP, label="찍은 요청 (크기 = 우선순위)"),
               mlines.Line2D([], [], ls="", marker="x", ms=7, mew=1.8, color=C_BAD,
                             label=f"놓친 요청 (우선순위 {miss_p} 이상,\n마지막 기회가 지남)"),
               mlines.Line2D([], [], ls="-", lw=0.8, color="#b9b8b3", marker=SAT_MARKER, ms=13, mfc=C_INK, mec="white",
                             label="위성 16대와 한 바퀴 궤적"),
               mlines.Line2D([], [], ls="", marker="o", ms=11, mfc="none", mec=C_LRDP, alpha=0.6,
                             label="지금 볼 수 있는 범위\n(반경 약 2,300km)"),
               mlines.Line2D([], [], color=C_ALNS, lw=1.4, label="지난 15분의 촬영 (위성 → 목표)")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.675, 0.04), frameon=False, fontsize=8.8,
               labelspacing=0.55, handletextpad=0.5)
    fig.text(0.012, 0.984, "같은 위성 16대, 같은 하루: 무엇을 찍을지에 따라 결과가 갈린다", fontsize=13.5, color=C_INK, va="center")
    fig.text(0.012, 0.012, "자료: EOS-Bench 24h 0시 인스턴스 (요청 2,783건, 위성 16대). 위성 위치는 파일의 궤도 요소로 계산. "
             "탐욕은 정렬 기준 4종 중 가장 좋은 해.", fontsize=8.3, color=C_MUTED)
    times = list(np.arange(0.0, 86400.0 + 1, frame_s))
    seq = times + [times[-1]] * hold
    frames, durs, dyn = [], [], []
    t_kst0 = START.astimezone(KST)
    for fi, t in enumerate(seq):
        for art in dyn:
            art.remove()
        dyn = []
        kt = int(round(t / step))
        when = t_kst0 + timedelta(seconds=float(t))
        dyn.append(fig.text(0.012, 0.962, f"{when.month}월 {when.day}일 {when:%H:%M} (한국 시각), 시작 후 {t / 3600:.1f}시간",
                            fontsize=11, color=C_MUTED, va="center"))
        dyn += c.plot([t / 3600] * 2, c.get_ylim(), color=C_MUTED, lw=1.0, ls="--")
        for k, (m, (_, S)) in enumerate(zip(maps, D["plans"])):
            done = S[S[:, 0] <= t]
            took = np.zeros(len(pri), bool)
            took[done[:, 1].astype(int)] = True
            gone = ~final[k] & (last_end <= t)
            missed = gone & (pri >= miss_p)
            wait = ~took & ~missed
            dyn.append(m.scatter(lon[wait], lat[wait], s=2.2, color="#c4c3be", lw=0, transform=pc, zorder=2))
            dyn.append(m.scatter(lon[took], lat[took], s=1.2 + 0.95 * pri[took], color=C_LRDP, alpha=0.8, lw=0,
                                 transform=pc, zorder=3))
            dyn.append(m.scatter(lon[missed], lat[missed], s=10 + 3.2 * pri[missed], marker="x", color=C_BAD, lw=1.5,
                                 transform=pc, zorder=6))
            recent = S[(S[:, 0] > t - frame_s) & (S[:, 0] <= t)]
            sx, sy = [], []
            for ts, kk, sat in recent:
                j = int(round(ts / step))
                sla, slo = track[int(sat)][0][j], track[int(sat)][1][j]
                if abs(slo - lon[int(kk)]) < 90:
                    sx += [slo, lon[int(kk)], np.nan]
                    sy += [sla, lat[int(kk)], np.nan]
            dyn += m.plot(sx, sy, color=C_ALNS, lw=0.8, alpha=0.6, transform=pc, zorder=4)
            for sat, (la, lo) in track.items():
                # 지금 바퀴의 지상 궤적 (앞뒤 반 바퀴씩): 위성이 지구를 감아 도는 길
                j_a, j_b = max(0, kt - int(HALF_ORBIT / step)), min(len(lo) - 1, kt + int(HALF_ORBIT / step))
                gl, gn = lo[j_a:j_b + 1].copy(), la[j_a:j_b + 1].copy()
                gl[np.where(np.abs(np.diff(gl)) > 180)[0]] = np.nan
                dyn += m.plot(gl, gn, color=C_INK, lw=0.6, alpha=0.22, transform=pc, zorder=4)
                j0 = max(0, kt - int(600 / step))
                tl, tn = lo[j0:kt + 1].copy(), la[j0:kt + 1].copy()
                tl[np.where(np.abs(np.diff(tl)) > 180)[0]] = np.nan
                dyn += m.plot(tl, tn, color=C_INK, lw=1.1, alpha=0.55, transform=pc, zorder=5)
                cl, cn = view_circle(la[kt], lo[kt])
                dyn += m.plot(cl, cn, color=C_LRDP, lw=0.7, alpha=0.45, transform=pc, zorder=4)
            dyn.append(m.scatter([track[s_][1][kt] for s_ in track], [track[s_][0][kt] for s_ in track], s=210,
                                 marker=SAT_MARKER, color=C_INK, edgecolor="white", lw=0.4, transform=pc, zorder=7))
            dyn.append(m.text(1.0, 1.03, f"찍은 요청 {took.sum():,}   놓친 요청 {missed.sum()}   잃은 우선순위 합 {pri[gone].sum():,.0f}",
                              transform=m.transAxes, fontsize=10.5, color=C_INK, ha="right", va="bottom"))
        if fi == len(seq) - 1:
            fig.savefig(OUT / "fig3_plans.png", dpi=250)  # 인쇄용: 하루가 끝난 장면
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=GIF_DPI)
        buf.seek(0)
        frames.append(Image.open(buf).convert("RGB"))
        durs.append(2800 if fi == len(seq) - 1 else 130)
    plt.close(fig)
    hexrgb = lambda h: tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))  # noqa: E731
    save_gif(frames, durs, OUT / "fig3_plans.gif", keep=[hexrgb(C_BAD), hexrgb(C_ALNS), hexrgb(C_LRDP), hexrgb(C_GREEDY)])
    for k, (name, S) in enumerate(D["plans"]):
        print(names[k], "shots", len(S), "profit", pri[final[k]].sum(), f"missed p>={miss_p}",
              int((~final[k] & (pri >= miss_p)).sum()), "lost", pri[~final[k]].sum())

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

    # 좌표는 인치 (그림 폭 8인치, PDF 본문 폭 7.3인치에 거의 그대로 들어간다)
    W, H = 8.0, 7.6
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    GREY, BLUE, ORANGE, GREEN = "#8a8985", C_LRDP, C_ALNS, "#3f7a52"
    FT, FS, FH = 10.5, 9.5, 12  # 상자 제목, 상자 내용, 절 제목

    def box(x, y, w, h, title, sub, color, fill=0.12, ls=1.45):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08", fc=color, ec=color, lw=1.5,
                                    alpha=fill))
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08", fc="none", ec=color, lw=1.5))
        ax.text(x + w / 2, y + h - 0.1, title, ha="center", va="top", fontsize=FT, color=C_INK, linespacing=1.25)
        top = y + h - 0.12 - 0.19 * (title.count("\n") + 1)
        ax.text(x + w / 2, (y + top) / 2, sub, ha="center", va="center", fontsize=FS, color=C_MUTED, linespacing=ls)

    def arrow(p, q, color=C_MUTED):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=14, color=color, lw=1.4,
                                     connectionstyle="arc3,rad=0", shrinkA=0, shrinkB=0))

    # ① 묶음: 상자 네 열 (EOS-Bench → 표준·특수 → 시나리오 → 합친 원본)
    ax.text(0.05, H - 0.2, "① 어디서 왔나: EOS-Bench 안에서 이 프로젝트가 쓰는 묶음", fontsize=FH, color=C_INK, va="center")
    yt, yh, yl = H - 0.48, 1.08, H - 0.48 - 2.31  # 위 상자의 윗변, 상자 높이, 아래 상자의 밑변
    yu, yd = yt - yh, yl  # 위 상자와 아래 상자의 y
    mid_u, mid_d = yu + yh / 2, yd + yh / 2
    box(0.05, mid_d + 0.05, 1.33, mid_u - mid_d - 0.1, "EOS-Bench", "인스턴스 13,900개\n위성 1~1,000대\n요청 10~10,000건", GREY)
    box(1.68, yu, 1.68, yh, "표준 인스턴스\n11,040개", "무작위 분포의 목표", BLUE)
    box(1.68, yd, 1.68, yh, "특수 인스턴스\n2,860개", "그중 실제 목표\n(도시) 50개", ORANGE)
    arrow((1.4, mid_u - 0.25), (1.66, mid_u - 0.1))
    arrow((1.4, mid_d + 0.25), (1.66, mid_d + 0.1))
    box(3.66, yu, 1.9, yh, "위성 20대 · 7일 ·\n요청 1,000건", "dist0: 전 지구에 고르게\ndist1: 여러 지역에 몰림", BLUE)
    box(3.66, yd, 1.9, yh, "위성 20대 · 7일 ·\n도시 100곳", "cities_01 ~ cities_10\n(도시 1,000곳)", ORANGE)
    arrow((3.38, mid_u), (3.64, mid_u))
    arrow((3.38, mid_d), (3.64, mid_d))
    box(5.86, yd, 2.09, yt - yd, "합친 원본 (12개 파일)",
        "요청 3,000건\n(분포 2,000 + 도시 1,000)\n위성 20대 중\n시간창이 있는 16대\n같은 위성, 같은 시작 시각\n(2025-11-18 12:00 UTC)",
        GREEN, ls=1.55)
    arrow((5.58, mid_u), (5.84, mid_u))
    arrow((5.58, mid_d), (5.84, mid_d))

    # ② 시간축
    y2 = yd - 0.4
    ax.text(0.05, y2, "② 어떻게 잘랐나: 7일 원본 (2025-11-18 12:00 UTC부터)에서\n     계획 기간을 잘라 인스턴스 9개를 만든다",
            fontsize=FH, color=C_INK, va="center", linespacing=1.35)
    x0, x1 = 1.0, 5.55
    X = lambda h: x0 + (x1 - x0) * h / 168.0  # noqa: E731
    ya = y2 - 0.72  # 시간축 높이
    ax.plot([X(0), X(168)], [ya, ya], color=C_INK, lw=1.2)
    for h in range(0, 169, 24):
        ax.plot([X(h), X(h)], [ya - 0.05, ya + 0.05], color=C_INK, lw=1.2)
        ax.text(X(h), ya + 0.1, f"{h}시간", ha="center", va="bottom", fontsize=9, color=C_MUTED)
    bh = 0.36  # 막대 높이
    yb24, yb48 = ya - 0.2 - bh, ya - 0.2 - bh - 0.32 - bh
    ax.add_patch(plt.Rectangle((X(144), yb48 - 0.12), X(168) - X(144), ya - 0.06 - (yb48 - 0.12), color="#e9e8e4", lw=0))
    ax.text((X(144) + X(168)) / 2, yb48 + bh / 2, "쓰지\n않음", ha="center", va="center", fontsize=FS, color=C_MUTED)
    ax.text(0.05, yb24 + bh / 2, "24시간 × 6\n(주 실험)", fontsize=FS, color=BLUE, va="center", linespacing=1.3)
    for s0 in range(0, 121, 24):
        ax.add_patch(FancyBboxPatch((X(s0) + 0.025, yb24), X(24) - X(0) - 0.05, bh,
                                    boxstyle="round,pad=0,rounding_size=0.05", fc=BLUE, ec="none", alpha=0.85))
        ax.text(X(s0 + 12), yb24 + bh / 2, f"{s0}시", ha="center", va="center", fontsize=FS, color="white")
    ax.text(0.05, yb48 + bh / 2, "48시간 × 3\n(보조)", fontsize=FS, color=ORANGE, va="center", linespacing=1.3)
    for s0 in (0, 48, 96):
        ax.add_patch(FancyBboxPatch((X(s0) + 0.025, yb48), X(48) - X(0) - 0.05, bh,
                                    boxstyle="round,pad=0,rounding_size=0.05", fc=ORANGE, ec="none", alpha=0.85))
        ax.text(X(s0 + 24), yb48 + bh / 2, f"{s0}시", ha="center", va="center", fontsize=FS, color="white")
    t24 = [v for (h, s0), v in size.items() if h == 24]
    t48 = [v for (h, s0), v in size.items() if h == 48]
    rng = lambda xs, i: f"{min(x[i] for x in xs):,}~{max(x[i] for x in xs):,}"  # noqa: E731
    sb0, sb1 = yb48 - 0.12, y2 + 0.05  # 크기 상자의 밑변과 윗변 (② 제목은 왼쪽에만 있어 겹치지 않는다)
    box(5.86, sb0, 2.09, sb1 - sb0, "인스턴스 하나의 크기", "", GREEN, fill=0.08)
    for k, txt in enumerate([f"24시간: 요청 {rng(t24, 0)}\n시간창 {rng(t24, 1)}\n노드 {rng(t24, 2)}",
                             f"48시간: 요청 {rng(t48, 0)}\n시간창 약 7.5만,\n노드 약 104만"]):
        ax.text(5.86 + 2.09 / 2, sb1 - 0.45 - k * 0.8, txt, ha="center", va="top", fontsize=FS, color=C_MUTED, linespacing=1.35)
    yn = yb48 - 0.5
    ax.text(0.05, yn, "자를 때: 계획 기간 안에 완전히 들어가는 시간창만 남기고, 그 기간에 시간창이 하나도 없는 요청은 뺀다.\n"
            "그래서 요청 수가 인스턴스마다 조금 다르다.", fontsize=9, color=C_MUTED, va="center", linespacing=1.4)

    # ③ 인스턴스 하나가 담는 것
    y3 = yn - 0.55
    ax.text(0.05, y3, "③ 인스턴스 하나 (예: 24시간 0시)를 이 프로젝트가 쓰는 형태로", fontsize=FH, color=C_INK, va="center")
    steps = [("요청 2,773건", "우선순위 1~10,\n촬영 5~15초"), ("시간창 38,005개", "위성 × 요청마다,\n1초 간격 자세 각도"),
             ("노드 523,034개", "시간창 안 10초 간격\n시작 후보"), ("궤도 249개", "궤도마다 최대 10장\n= 2,490장"),
             ("위성 16대의 경로", "네트워크 위의 해\n(A.6)")]
    bw, gap = 1.37, 0.275
    for k, (a, b) in enumerate(steps):
        x = 0.05 + k * (bw + gap)
        box(x, 0.05, bw, y3 - 0.25 - 0.05, a, b, GREEN if k == 4 else GREY, fill=0.1)
        if k < 4:
            arrow((x + bw + 0.03, 0.05 + (y3 - 0.3) / 2), (x + bw + gap - 0.03, 0.05 + (y3 - 0.3) / 2))
    fig.savefig(OUT / "fig6_dataset.png", dpi=250)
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

    # 좌표는 인치. 위 줄: satellites, missions / 아래 줄: observation_windows → 이 프로젝트가 만드는 것
    W, H = 8.0, 6.65
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    mono = ["Menlo", "AppleGothic"]
    HB, RS = 0.4, 0.265  # 머리 띠 높이, 줄 간격

    def box(x, y, w, h, title, lines, color, sub="", keyw=1.2):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08", fc="white", ec=color, lw=1.7))
        ax.add_patch(FancyBboxPatch((x, y + h - HB), w, HB, boxstyle="round,pad=0,rounding_size=0.08", fc=color, ec="none",
                                    alpha=0.15))
        ax.text(x + 0.1, y + h - HB / 2, title, fontsize=11, color=C_INK, va="center")
        if sub:
            ax.text(x + w - 0.08, y + h - HB / 2, sub, fontsize=9, color=C_MUTED, va="center", ha="right")
        for k, (key, val) in enumerate(lines):
            yy = y + h - HB - 0.25 - RS * k
            if key:
                ax.text(x + 0.1, yy, key, fontsize=9, color=C_MUTED, va="center", family=mono)
            ax.text(x + 0.1 + keyw, yy, val, fontsize=9.5, color=C_INK, va="center")

    def bh(n):  # 줄 n개인 상자의 높이
        return HB + 0.25 + RS * (n - 1) + 0.22

    y1 = H - 0.45 - bh(6)  # 위 줄 상자의 밑변
    box(0.05, y1, 4.15, bh(6), "satellites  (위성)", [
        ("id", srm["id"]),
        ("orbital_params", f"고도 {op['semi_major_axis_km'] - 6378:.0f}km, 경사 {op['inclination_deg']:.1f}° 등"),
        ("max_power_W", "500  (궤도 한 바퀴에 쓸 수 있는 전력)"),
        ("power_consumption_W", "50  (촬영 한 장)"),
        ("slew_rate_deg_per_s", "1  (초당 기동 각도)"),
        ("max_roll_angle_deg", "45  (pitch, yaw도 45)"),
    ], C_MUTED, "20대 (16대 사용)", keyw=1.55)
    box(4.35, y1 + bh(6) - bh(4), 3.6, bh(4), "missions  (요청)", [
        ("id", "Seoul"),
        ("target_location", "북위 37.57°, 동경 126.98°"),
        ("priority", "5  (1~10, 클수록 중요)"),
        ("duration_s", "6  (5~15초)"),
    ], C_ALNS, "파일당 100건 또는 1,000건", keyw=1.25)
    a0 = tw["agile_data"]
    y2 = y1 - 0.62 - bh(9)  # 아래 줄 상자의 밑변
    box(0.05, y2, 4.65, bh(9), "observation_windows  (시간창)", [
        ("satellite_id", srm["id"]),
        ("mission_id", "Seoul"),
        ("start_time", f"{t0:%m-%d %H:%M:%S} UTC"),
        ("end_time", f"{t1:%m-%d %H:%M:%S} UTC"),
        ("", f"({(t1 - t0).total_seconds():.0f}초 동안 볼 수 있음)"),
        ("orbit_number", str(tw["orbit_number"])),
        ("agile_data", f"1초마다 자세 각도 {n_ang}개씩"),
        ("", f"처음: roll {a0['roll_angles'][0]:.1f}, pitch {a0['pitch_angles'][0]:.1f}"),
        ("", f"끝:   roll {a0['roll_angles'][-1]:.1f}, pitch {a0['pitch_angles'][-1]:.1f}"),
    ], C_LRDP, "위성 × 요청마다", keyw=1.1)
    box(5.0, y2, 2.95, bh(9), "이 프로젝트가 만드는 것", [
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
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=15, color=C_MUTED, lw=1.4, shrinkA=0, shrinkB=0))
        if text:
            ax.text(tx, ty, text, fontsize=9, color=C_MUTED, ha="left", va="center", family=mono)

    ya, yb = y2 + bh(9) + 0.03, y1 - 0.03  # 시간창 상자 윗변 → 위 줄 상자 밑변
    arrow((2.0, ya), (2.0, yb), "satellite_id", 2.08, (ya + yb) / 2)
    arrow((4.52, ya), (4.52, y1 + bh(6) - bh(4) - 0.03), "mission_id", 4.6, (ya + yb) / 2)
    arrow((4.73, y2 + bh(9) / 2), (4.97, y2 + bh(9) / 2), "", 0, 0)
    ax.text(0.05, H - 0.22, "EOS-Bench 파일 하나의 구조와 서울 요청의 실제 값 (cities_01 파일)", fontsize=12, color=C_INK, va="center")
    ax.text(0.05, y2 - 0.1, "궤도 요소는 EOS-Bench가 시간창을 계산할 때 이미 쓰였다. 이 프로젝트는 시간창과 자세 각도를 그대로 읽어 "
            "네트워크를 만든다.", fontsize=9, color=C_MUTED, va="top")
    fig.savefig(OUT / "fig7_data.png", dpi=250)
    plt.close(fig)
    print("data box nodes", n_nodes, "angles", n_ang)


def cmd_figures(args):
    plt = setup_mpl()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.only == "orbit":
        fig_orbit_anim(plt)
        return
    if args.only == "plans":
        fig_plans_anim(plt)
        return
    fig_compose(plt)
    fig_data(plt)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("figures")
    f.add_argument("--only", choices=["data", "orbit", "plans"])
    args = ap.parse_args()
    {"figures": cmd_figures}[args.cmd](args)


if __name__ == "__main__":
    main()
