"""Word 출력의 서식 기준 파일 report/reference.docx를 만든다.

pandoc 기본 reference.docx에서 다음만 바꾼다.
  - 용지 A4, 여백 25mm (PDF 빌드와 같다)
  - 바닥글 가운데에 쪽 번호
  - code의 글자 크기 9pt (긴 명령이 줄바꿈되지 않게)

실행: python report/make_reference_docx.py   (pandoc 필요)
"""
import subprocess
import zipfile
from pathlib import Path

OUT = Path(__file__).with_name("reference.docx")
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
FOOTER_TYPE = "application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"
FOOTER_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer"

FOOTER = (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:ftr xmlns:w="{W}"><w:p><w:pPr><w:jc w:val="center"/></w:pPr>'
          '<w:r><w:fldChar w:fldCharType="begin"/></w:r><w:r><w:instrText xml:space="preserve"> PAGE </w:instrText></w:r>'
          '<w:r><w:fldChar w:fldCharType="separate"/></w:r><w:r><w:t>1</w:t></w:r><w:r><w:fldChar w:fldCharType="end"/></w:r>'
          '</w:p></w:ftr>')
SECTION = ('<w:sectPr><w:footerReference w:type="default" r:id="rIdFooter1"/>'
           '<w:footnotePr><w:numRestart w:val="eachSect"/></w:footnotePr>'
           '<w:pgSz w:w="11906" w:h="16838"/>'
           '<w:pgMar w:top="1417" w:right="1417" w:bottom="1417" w:left="1417" w:header="708" w:footer="708" w:gutter="0"/>'
           '</w:sectPr>')


def replace_once(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


def main():
    default = subprocess.run(["pandoc", "--print-default-data-file", "reference.docx"], check=True, capture_output=True).stdout
    tmp = OUT.with_suffix(".tmp")
    tmp.write_bytes(default)
    with zipfile.ZipFile(tmp) as src, zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as dst:
        for item in src.infolist():
            data = src.read(item.filename)
            if item.filename == "word/document.xml":
                text = data.decode("utf-8")
                start = text.index("<w:sectPr>")
                end = text.index("</w:sectPr>") + len("</w:sectPr>")
                data = (text[:start] + SECTION + text[end:]).encode("utf-8")
            elif item.filename == "word/_rels/document.xml.rels":
                data = replace_once(data.decode("utf-8"), "</Relationships>",
                                    f'<Relationship Type="{FOOTER_REL}" Id="rIdFooter1" Target="footer1.xml"/></Relationships>').encode("utf-8")
            elif item.filename == "[Content_Types].xml":
                data = replace_once(data.decode("utf-8"), "</Types>",
                                    f'<Override PartName="/word/footer1.xml" ContentType="{FOOTER_TYPE}"/></Types>').encode("utf-8")
            elif item.filename == "word/styles.xml":
                text = data.decode("utf-8")
                start = text.index('w:styleId="VerbatimChar"')
                end = text.index("</w:style>", start)
                style = replace_once(text[start:end], '<w:sz w:val="22" />', '<w:sz w:val="18" /><w:szCs w:val="18" />')
                data = (text[:start] + style + text[end:]).encode("utf-8")
            dst.writestr(item, data)
        dst.writestr("word/footer1.xml", FOOTER)
    tmp.unlink()
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
