"""EOS-Bench 시나리오 JSON에서 계획 기간 [start_h, end_h] 안의 시간창만 남겨 data/processed/에 쓴다.

위성 20대 묶음은 파일 하나가 1.7GB라 메모리 8GB에서는 위성마다 다시 읽을 수 없다. 시간창의 각도 배열이 크기의
대부분이므로, 쓸 기간만 남기면 크기가 기간 비율만큼 준다. 형식은 원본과 같아 load_eosbench로 그대로 읽는다.
잘라 낸 구간은 metadata.extra.sliced_s에 적는다. 로더는 이 구간 밖을 요청하면 오류를 낸다.

사용: python scripts/slice_data.py --end-h 48 output_s20 output_re_s20
      python scripts/slice_data.py --start-h 144 --end-h 168 --out data/processed/e20_144_168 output_s20   # E20 확대 진단
결과: <--out, 기본 data/processed>/<묶음>/<파일 이름>  (이미 있으면 건너뛴다)
"""
from __future__ import annotations

import argparse
import gc
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"


def _t(text: str) -> datetime:
    t = datetime.fromisoformat(text)
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def slice_file(src: Path, dst: Path, start_h: float, end_h: float) -> tuple[int, int]:
    raw = json.loads(src.read_text())
    t0 = _t(raw["metadata"]["creation_time"])
    lo, hi = start_h * 3600.0, end_h * 3600.0
    kept_entries, n_in, n_out = [], 0, 0
    for entry in raw["observation_windows"]:
        tws = []
        for w in entry["time_windows"]:
            s = (_t(w["start_time"]) - t0).total_seconds()
            e = (_t(w["end_time"]) - t0).total_seconds()
            if s >= lo and e <= hi:
                tws.append(w)
        n_in += len(tws)
        n_out += len(entry["time_windows"]) - len(tws)
        if tws:
            kept_entries.append(dict(entry, time_windows=tws))
    raw["observation_windows"] = kept_entries
    extra = dict(raw["metadata"].get("extra") or {})
    extra["sliced_s"] = [lo, hi]
    raw["metadata"]["extra"] = extra
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp")
    tmp.write_text(json.dumps(raw, separators=(",", ":")))
    tmp.rename(dst)
    del raw
    gc.collect()
    return n_in, n_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bundles", nargs="+")
    ap.add_argument("--start-h", type=float, default=0.0)
    ap.add_argument("--end-h", type=float, required=True)
    ap.add_argument("--out", type=Path, default=OUT, help="출력 폴더 (기본 data/processed)")
    args = ap.parse_args()
    out = args.out.resolve()
    for b in args.bundles:
        for src in sorted((RAW / b).glob("*.json")):
            dst = out / b / src.name
            if dst.exists():
                print(f"{dst}: already sliced", flush=True)
                continue
            n_in, n_out = slice_file(src, dst, args.start_h, args.end_h)
            mb = lambda p: p.stat().st_size / 2 ** 20  # noqa: E731
            print(f"{src.name}: windows kept {n_in}, dropped {n_out}, {mb(src):.0f}MB -> {mb(dst):.0f}MB", flush=True)


if __name__ == "__main__":
    main()
