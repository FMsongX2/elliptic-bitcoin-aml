-- Word 출력 전용 filter.
-- pandoc의 docx 출력은 수식의 \tag{n}을 버린다. 번호가 있는 display 수식을 테두리 없는 표에 넣어
-- 가운데 칸에 수식, 오른쪽 칸에 (n)을 둔다. 표의 폭은 A4, 여백 25mm 기준이다 (reference.docx).

local TEXT_WIDTH = 9072   -- twips
local NUMBER_WIDTH = 480

local function cell(width)
  return string.format('<w:tc><w:tcPr><w:tcW w:w="%d" w:type="dxa"/><w:vAlign w:val="center"/></w:tcPr>', width)
end

local function table_open()
  local middle = TEXT_WIDTH - 2 * NUMBER_WIDTH
  local none = ' w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
  return '<w:tbl><w:tblPr><w:tblW w:w="' .. TEXT_WIDTH .. '" w:type="dxa"/>'
    .. '<w:tblBorders><w:top' .. none .. '<w:left' .. none .. '<w:bottom' .. none .. '<w:right' .. none
    .. '<w:insideH' .. none .. '<w:insideV' .. none .. '</w:tblBorders><w:tblLayout w:type="fixed"/>'
    .. '<w:tblCellMar><w:left w:w="0" w:type="dxa"/><w:right w:w="0" w:type="dxa"/></w:tblCellMar>'
    .. '<w:tblLook w:val="0000" w:firstRow="0" w:lastRow="0" w:firstColumn="0" w:lastColumn="0" w:noHBand="1" w:noVBand="1"/></w:tblPr>'
    .. string.format('<w:tblGrid><w:gridCol w:w="%d"/><w:gridCol w:w="%d"/><w:gridCol w:w="%d"/></w:tblGrid>',
                     NUMBER_WIDTH, middle, NUMBER_WIDTH)
    .. '<w:tr><w:trPr><w:cantSplit/></w:trPr>' .. cell(NUMBER_WIDTH) .. '<w:p/></w:tc>' .. cell(middle)
end

local function table_close(number)
  return '</w:tc>' .. cell(NUMBER_WIDTH)
    .. '<w:p><w:pPr><w:spacing w:after="0"/><w:jc w:val="right"/></w:pPr><w:r><w:t>(' .. number .. ')</w:t></w:r></w:p>'
    .. '</w:tc></w:tr></w:tbl>'
end

function Para(el)
  if #el.content ~= 1 then return nil end
  local math = el.content[1]
  if math.t ~= 'Math' or math.mathtype ~= 'DisplayMath' then return nil end
  local number = math.text:match('\\tag%{(%d+)%}')
  if not number then return nil end
  local tex = math.text:gsub('%s*\\tag%{%d+%}', '')
  tex = tex:gsub('\\qquad', '\\quad')                               -- 표의 가운데 칸에 한 줄로 들어가게 간격을 줄인다
  tex = tex:gsub('(\\operatorname%*%b{}_%b{})%s*\\log', '%1\\,\\log')  -- Word는 연산자 이름 뒤를 띄우지 않는다
  return {
    pandoc.RawBlock('openxml', table_open()),
    pandoc.Para({ pandoc.Math('DisplayMath', tex) }),
    pandoc.RawBlock('openxml', table_close(number)),
    -- 표가 이어지면 Word가 하나로 합치므로 높이가 없는 문단으로 나눈다
    pandoc.RawBlock('openxml', '<w:p><w:pPr><w:spacing w:before="0" w:after="0" w:line="120" w:lineRule="exact"/></w:pPr></w:p>'),
  }
end
