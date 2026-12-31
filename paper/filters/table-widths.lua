-- Proportional column widths for Typst tables.
--
-- Pandoc renders Markdown pipe tables with *equal* column widths, so in Typst
-- long headers and code spans are squeezed into 1/N of the text block and
-- overprint their neighbours. This filter replaces uniform column specs with
-- widths derived from actual cell content: proportional to the square root of
-- each column's longest text, with a floor that keeps short numeric/status
-- columns readable without starving wide description columns.

if FORMAT ~= "typst" then return {} end

local function char_len(s)
  local n = utf8.len(s)
  return n or #s
end

local function text_and_longest_word(cell)
  local text = pandoc.utils.stringify(cell)
  local longest = 0
  for word in text:gmatch("%S+") do
    local n = char_len(word)
    if n > longest then longest = n end
  end
  return char_len(text), longest
end

function Table(tbl)
  local n = #tbl.colspecs
  if n == 0 then return tbl end

  local uniform = n > 1
  for i = 1, n do
    local w = tbl.colspecs[i][2]
    if w == nil or math.abs(w - 1.0 / n) > 1e-4 then
      uniform = false
    end
  end
  if not uniform then return tbl end

  local maxlen, maxword = {}, {}
  for i = 1, n do
    maxlen[i], maxword[i] = 0, 1
  end

  local function scan(row)
    for i, cell in ipairs(row.cells) do
      if i <= n then
        local len, word = text_and_longest_word(cell)
        if len > maxlen[i] then maxlen[i] = len end
        if word > maxword[i] then maxword[i] = word end
      end
    end
  end

  for _, row in ipairs(tbl.head.rows) do scan(row) end
  for _, body in ipairs(tbl.bodies) do
    for _, row in ipairs(body.body) do scan(row) end
  end

  local weights, total = {}, 0
  for i = 1, n do
    local w = math.max(math.sqrt(math.max(maxlen[i], 1)), 0.55 * math.min(maxword[i], 22), 2.2)
    weights[i] = w
    total = total + w
  end

  for i = 1, n do
    tbl.colspecs[i] = { tbl.colspecs[i][1], weights[i] / total }
  end
  return tbl
end

function Div(el)
  if el.classes:includes("prop-box") then
    local out = pandoc.List({
      pandoc.RawBlock("typst", '#block(fill: rgb("#f8fafc"), stroke: (left: 3pt + rgb("#1b4f72"), rest: 0.5pt + rgb("#cbd5e1")), inset: (x: 11pt, y: 8.5pt), radius: (right: 4pt), width: 100%, breakable: true)['),
    })
    out:extend(el.content)
    out:insert(pandoc.RawBlock("typst", "]"))
    return out
  end
  if el.classes:includes("walkthrough-box") then
    local out = pandoc.List({
      pandoc.RawBlock("typst", '#block(fill: rgb("#f4fbf9"), stroke: (left: 3pt + rgb("#117a65"), rest: 0.5pt + rgb("#cbd5e1")), inset: (x: 11pt, y: 8.5pt), radius: (right: 4pt), width: 100%, breakable: true)['),
    })
    out:extend(el.content)
    out:insert(pandoc.RawBlock("typst", "]"))
    return out
  end
  if el.classes:includes("forensic-panel") then
    local accent = "#1b4f72"
    if el.classes:includes("panel-gate") then
      accent = "#b03a2e"
    elseif el.classes:includes("panel-md") then
      accent = "#117a65"
    end
    local out = pandoc.List({
      pandoc.RawBlock("typst", '#block(fill: rgb("#ffffff"), stroke: (top: 2.5pt + rgb("' .. accent .. '"), rest: 0.5pt + rgb("#cbd5e1")), inset: (x: 11pt, y: 8.5pt), radius: 4pt, width: 100%, breakable: true)['),
    })
    out:extend(el.content)
    out:insert(pandoc.RawBlock("typst", "]"))
    return out
  end
  return nil
end
