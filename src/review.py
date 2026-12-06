"""Portable, offline visual review for OCR predictions."""

import base64
from html import escape
from io import BytesIO
from string import Template

from PIL import Image


def thumbnail(image):
    preview = image.copy()
    preview.thumbnail((1400, 1800), Image.Resampling.LANCZOS)
    stream = BytesIO()
    preview.save(stream, format="JPEG", quality=88)
    return base64.b64encode(stream.getvalue()).decode("ascii")


def render_review(result, previews):
    page_sections = []
    line_ids = {}
    for page, preview in zip(result["pages"], previews, strict=True):
        number = page["page"]
        overlays = []
        transcript = []
        for index, line in enumerate(page["lines"]):
            anchor = f"p{number}-line{index}"
            line_ids[number, tuple(line["bbox"]), line["text"]] = anchor
            left, top, right, bottom = line["bbox"]
            width, height = page["width"], page["height"]
            style = (
                f"left:{100 * left / width:.4f}%;top:{100 * top / height:.4f}%;"
                f"width:{100 * (right - left) / width:.4f}%;height:{100 * (bottom - top) / height:.4f}%"
            )
            overlays.append(f'<span id="{anchor}" class="mark" style="{style}"></span>')
            transcript.append(f'<li><a href="#{anchor}">{escape(line["text"])}</a></li>')
        page_sections.append(
            f'<section id="page{number}" class="sheet"><h2>Page {number}</h2>'
            f'<div class="scan"><img alt="Source scan, page {number}" '
            f'src="data:image/jpeg;base64,{preview}">{"".join(overlays)}</div>'
            f"<details><summary>OCR transcript ({len(transcript)} lines)</summary>"
            f"<ol>{''.join(transcript)}</ol></details></section>"
        )
    findings = []
    for item in result["fields"] + result.get("questions", []):
        label = escape(item["label"] if "label" in item else item["question"])
        links = []
        for candidate in item["candidates"]:
            anchor = line_ids[candidate["page"], tuple(candidate["bbox"]), candidate["text"]]
            links.append(
                f'<a class="finding" href="#{anchor}"><b>{escape(candidate["value"])}</b>'
                f"<small>Page {candidate['page']} &nbsp;·&nbsp; OCR {candidate['confidence']:.0f}/100</small></a>"
            )
            if candidate.get("review_reason"):
                links.append(f'<small>{escape(candidate["review_reason"])}</small>')
            if candidate.get("suggested_value"):
                links.append(f'<small>Suggested value {escape(candidate["suggested_value"])}</small>')
        findings.append(
            f'<div class="item"><h3>{label}</h3><small>{escape(item["status"].capitalize())}</small>'
            + "".join(links)
            + "</div>"
        )
    if not findings:
        findings.append(
            "<p>Expand a page transcript and select a line to locate it on the scan.</p>"
        )
    navigation = " ".join(f'<a href="#page{p["page"]}">{p["page"]}</a>' for p in result["pages"])
    return TEMPLATE.substitute(
        source=escape(result["source"]),
        pages="".join(page_sections),
        findings="".join(findings),
        nav=navigation,
        engine=escape(result["engine"]),
        lang=escape(result["language"]),
    )


TEMPLATE = Template("""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'">
<title>$source | Extraction review</title>
<style>
*{box-sizing:border-box}html{background:#e4e9ef;color:#19283a;font:16px/1.5 "Source Sans 3","Segoe UI",sans-serif}
body{margin:0}header{background:#193957;color:white;padding:1.3rem clamp(1rem,4vw,4rem)}
header small{color:#cae1f1}h1{font-size:clamp(1.5rem,3vw,2.4rem);line-height:1.2;margin:.3rem 0;overflow-wrap:anywhere}
main{display:grid;grid-template-columns:minmax(240px,320px) minmax(0,920px);gap:clamp(1rem,3vw,3rem);
max-width:1360px;margin:1.7rem auto;padding:0 clamp(1rem,3vw,3rem)}
aside{align-self:start;background:white;border-radius:10px;padding:1.2rem 1.4rem}
h2{font-size:1.1rem;margin:0 0 .8rem}h3{font-size:1rem;margin:0}.item{border-top:1px solid #ced9e2;padding:.9rem 0}
small{font-size:.83rem;color:#42556b}.finding{display:block;margin:.35rem 0;overflow-wrap:anywhere}
.finding small{display:block}a{color:#145588;text-underline-offset:.2em}a:focus-visible,summary:focus-visible{outline:3px solid #bc5300}
nav{padding:.65rem 0}nav a{padding:.25rem}.sheet{margin-bottom:2rem}.scan{background:white;position:relative;box-shadow:0 3px 12px #10284022}
.scan img{display:block;width:100%;height:auto}.mark{position:absolute;pointer-events:none;scroll-margin:25vh}
.mark:target{background:#ffdd4c66;outline:3px solid #936200}details{margin-top:.55rem}summary{cursor:pointer;color:#164365}
ol{padding-left:2rem}li{margin:.32rem 0;overflow-wrap:anywhere}footer{margin-top:1rem}
@media(max-width:740px){main{grid-template-columns:minmax(0,1fr)}}
</style><header><small>Document extraction review</small><h1>$source</h1></header>
<main><aside><h2>Extracted values</h2>$findings<nav aria-label="Source pages">Pages $nav</nav>
<footer><small>$engine &nbsp;·&nbsp; $lang</small></footer></aside><article>$pages</article></main></html>
""")
