-- 노트북 (pandoc의 ipynb 리더)을 보고서와 같은 모양의 HTML로 바꾼다. caption.lua, cover.lua보다 먼저 쓴다.
-- - 마크다운 셀을 감싼 Div를 풀어 제목·문단이 문서 바로 아래에 오게 한다 (목차와 표지 필터가 찾을 수 있게)
-- - 코드 셀의 코드는 접는다. 첫 줄 주석을 접힌 제목으로 쓰고, 출력 (표, 그림, 짧은 글)은 펼쳐 둔다
-- - 해법 소스를 보여 주는 셀 (show_source, inspect.getsource)은 통째로 접는다. 실험 기록을 읽어 본문 표를 다시 만드는 셀 (rows(RES ...))과
--   표·그림이 없는 긴 글 출력은 출력만 접는다. 작은 인스턴스를 직접 푼 결과는 펼쳐 둔다
-- - 노트북 맨 위의 제목 셀은 뺀다 (표지가 대신한다). "요약" 제목에 보고서와 같은 class를 붙인다
-- - "**그림 N.**"으로 시작하는 문단은 굵게를 풀어 caption.lua가 캡션으로 알아보게 한다. GIF는 애니메이션 막대를 붙일 수 있게 class를 단다

local LONG = 25 -- 이보다 긴 글 출력은 접는다

local function esc(s)
  return (s:gsub("&", "&amp;"):gsub("<", "&lt;"):gsub(">", "&gt;"))
end

local function details(summary, blocks, class)
  local out = {pandoc.RawBlock("html", '<details class="' .. class .. '"><summary>' .. esc(summary) .. "</summary>")}
  for _, b in ipairs(blocks) do out[#out + 1] = b end
  out[#out + 1] = pandoc.RawBlock("html", "</details>")
  return out
end

local function first_comment(code)
  local line = code:match("^#%s*([^\n]+)")
  return line or "코드"
end

local function count_lines(blocks)
  -- 글 출력의 줄 수. 표 (HTML)나 그림이 있으면 -1 (결과라서 접지 않는다)
  local n, rich = 0, false
  for _, b in ipairs(blocks) do
    pandoc.walk_block(pandoc.Div(b), {
      CodeBlock = function(c) local _, k = c.text:gsub("\n", "\n"); n = n + k + 1 end,
      RawBlock = function() rich = true end,
      Image = function() rich = true end,
    })
  end
  return rich and -1 or n
end

local function code_cell(el)
  local code, outputs = nil, {}
  for _, b in ipairs(el.content) do
    if b.t == "CodeBlock" and code == nil then
      code = b
    else
      outputs[#outputs + 1] = b
    end
  end
  if code == nil then return el.content end
  local title = first_comment(code.text)
  if code.text:find("show_source%(") or code.text:find("inspect%.getsource") then
    local blocks = {code}
    for _, o in ipairs(outputs) do blocks[#blocks + 1] = o end
    return details("코드 보기 · " .. title, blocks, "nb-code nb-source")
  end
  local out = details("코드 보기 · " .. title, {code}, "nb-code")
  if #outputs > 0 then
    local n = count_lines(outputs)
    local body = outputs
    if code.text:find("rows%(RES") or code.text:find("in e17") then
      -- 실험 기록 (Colab)을 읽어 본문 표를 다시 만드는 셀: 본문과 같은 내용이라 접는다
      body = details("기록에서 다시 만든 표 보기", outputs, "nb-long")
    elseif n > LONG then
      body = details("출력 보기 (" .. n .. "줄)", outputs, "nb-long")
    end
    out[#out + 1] = pandoc.Div(body, pandoc.Attr("", {"nb-output"}))
  end
  return out
end

function Div(el)
  if el.classes:includes("cell") and el.classes:includes("markdown") then
    local b = el.content[1]
    if b and b.t == "Header" and b.level == 1 then return {} end -- 노트북 제목 셀 (표지가 대신한다)
    return el.content
  end
  if el.classes:includes("cell") and el.classes:includes("code") then
    return code_cell(el)
  end
end

function Header(el)
  if pandoc.utils.stringify(el.content) == "요약" then
    el.classes:insert("no-toc")
    el.classes:insert("summary")
    return el
  end
end

function Para(el)
  local c = el.content
  if #c >= 1 and c[1].t == "Strong" then
    local s = pandoc.utils.stringify(c[1])
    if s:match("^그림 %d+%.$") or s:match("^사진 %d+%.$") then
      local inl = {}
      for _, x in ipairs(c[1].content) do inl[#inl + 1] = x end
      for i = 2, #c do inl[#inl + 1] = c[i] end
      return pandoc.Para(inl)
    end
  end
end

function Image(el)
  if el.src:lower():match("%.gif$") then
    el.classes:insert("screen-only")
    el.classes:insert("wide")
    return el
  end
end
