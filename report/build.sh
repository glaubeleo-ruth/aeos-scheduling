#!/usr/bin/env bash
# 보고서 마크다운을 HTML (그림·스타일을 한 파일에 담음)과 PDF (A4)로 만든다.
# 사용 (저장소 어디서든): bash report/build.sh [report_AB]
# 필요: pandoc 3 이상, Google Chrome (PDF 인쇄용)
set -euo pipefail
cd "$(dirname "$0")"
name="${1:-report_AB}"
title="$(head -1 "$name.md" | sed 's/^# *//')"

# 그림 바깥의 흰 여백을 잘라 그림 사이 간격을 고르게 한다 (이미 잘린 그림은 그대로)
python3 ../scripts/trim_figures.py ../figures

pandoc "$name.md" \
  --from markdown-implicit_figures \
  --to html5 --standalone --embed-resources \
  --mathml \
  --lua-filter caption.lua \
  --css report.css \
  --metadata pagetitle="$title" \
  --metadata lang=ko \
  -o "$name.html"

chrome="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
if [ -x "$chrome" ]; then
  "$chrome" --headless=new --disable-gpu --no-pdf-header-footer \
    --print-to-pdf="$PWD/$name.pdf" "file://$PWD/$name.html" 2>/dev/null
  echo "만듦: report/$name.html, report/$name.pdf"
else
  echo "만듦: report/$name.html (Chrome이 없어 PDF는 건너뜀)"
fi
