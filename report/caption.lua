-- "그림 N." (또는 "사진 N.")으로 시작하는 문단을 캡션 문단 (<p class="caption">)으로 바꾸고, "그림 N." 을 굵게 한다.
function Para(el)
  local c = el.content
  if #c >= 3 and c[1].t == "Str" and (c[1].text == "그림" or c[1].text == "사진") and c[2].t == "Space"
      and c[3].t == "Str" and c[3].text:match("^%d+%.$") then
    local inl = {pandoc.Span({c[1], c[2], c[3]}, {class = "label"})}
    for i = 4, #c do inl[#inl + 1] = c[i] end
    local html = pandoc.write(pandoc.Pandoc({pandoc.Para(inl)}), "html")
    html = html:gsub("^<p>", '<p class="caption">')
    return pandoc.RawBlock("html", html)
  end
end

-- 마크다운 표의 열 폭을 지정하지 않는다 (구분선 길이로 열을 똑같이 나누지 않고, 내용에 맞춰 브라우저가 정하게)
function Table(tbl)
  for i, spec in ipairs(tbl.colspecs) do
    tbl.colspecs[i] = {spec[1], pandoc.ColWidthDefault}
  end
  return tbl
end
