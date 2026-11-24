-- 표지와 인쇄용 목차를 만든다.
-- 보고서 맨 위의 YAML 메타데이터 (report-title, subtitle, course, instructor, author, student-id, date)로 표지를 만들고,
-- "[...]"로 남은 칸은 눈에 띄게 표시한다 (채워야 할 빈칸).
-- 표지 뒤, 첫 번째 "## A." 앞에 h2·h3 목록으로 인쇄용 목차를 넣는다 (웹 판은 web.js의 옆 목차를 쓴다).

local function text(v)
  if v == nil then return nil end
  return pandoc.utils.stringify(v)
end

local function esc(s)
  return (s:gsub("&", "&amp;"):gsub("<", "&lt;"):gsub(">", "&gt;"))
end

local function cell(v)
  local s = text(v) or "[ ]"
  if s:match("^%[.*%]$") then
    return '<span class="blank">' .. esc(s) .. "</span>"
  end
  return esc(s)
end

function Pandoc(doc)
  local m = doc.meta
  local title = text(m["report-title"])
  if not title then return doc end
  local rows = {
    {"과목", m.course}, {"담당 교수", m.instructor}, {"이름", m.author}, {"학번", m["student-id"]}, {"제출일", m.date},
  }
  local info = {}
  for _, r in ipairs(rows) do
    if r[2] == nil then goto continue end  -- 메타데이터에 없는 칸은 표지에서 뺀다
    info[#info + 1] = "<tr><th>" .. r[1] .. "</th><td>" .. cell(r[2]) .. "</td></tr>"
    ::continue::
  end
  local html = '<header class="cover">'
    .. '<div class="cover-kind">' .. esc(text(m.kind) or "기말 프로젝트 보고서") .. "</div>"
    .. "<h1>" .. esc(title) .. "</h1>"
    .. (m.subtitle and ('<p class="cover-sub">' .. esc(text(m.subtitle)) .. "</p>") or "")
    .. (m["cover-png"] and ('<figure class="cover-fig">'
      .. (m["cover-gif"] and ('<img class="screen-only" src="' .. text(m["cover-gif"]) .. '" alt="위성 16대가 하루 동안 요청을 찍어 가는 모습">') or "")
      .. '<img class="' .. (m["cover-gif"] and "print-only" or "") .. '" src="' .. text(m["cover-png"]) .. '" alt="위성 16대가 하루 동안 찍은 요청">'
      .. (m["cover-caption"] and ("<figcaption>" .. esc(text(m["cover-caption"])) .. "</figcaption>") or "")
      .. "</figure>") or "")
    .. '<table class="cover-info">' .. table.concat(info) .. "</table>"
    .. "</header>"

  -- 인쇄용 목차: h2 (요약·목차 제목 제외)와 h3
  local toc = {'<nav class="print-toc print-only"><h2 class="toc-head">목차</h2><ol>'}
  local open = false
  for _, b in ipairs(doc.blocks) do
    if b.t == "Header" and (b.level == 2 or b.level == 3) and not b.classes:includes("no-toc") then
      local label = esc(pandoc.utils.stringify(b.content))
      if b.level == 2 then
        if open then toc[#toc + 1] = "</ol></li>" end
        toc[#toc + 1] = '<li class="t2"><a href="#' .. b.identifier .. '">' .. label .. "</a><ol>"
        open = true
      else
        toc[#toc + 1] = '<li class="t3"><a href="#' .. b.identifier .. '">' .. label .. "</a></li>"
      end
    end
  end
  if open then toc[#toc + 1] = "</ol></li>" end
  toc[#toc + 1] = "</ol></nav>"

  local out = {pandoc.RawBlock("html", html)}
  local placed = false
  for _, b in ipairs(doc.blocks) do
    if not placed and b.t == "Header" and b.level == 2 and not b.classes:includes("no-toc") then
      out[#out + 1] = pandoc.RawBlock("html", table.concat(toc))
      placed = true
    end
    out[#out + 1] = b
  end
  doc.blocks = out
  return doc
end
