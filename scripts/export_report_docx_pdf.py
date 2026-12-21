#!/usr/bin/env python3
"""Export docs/TECHNICAL_REPORT.md to journal-formatted, editable DOCX and PDF."""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
import zipfile

ROOT = Path(__file__).resolve().parent.parent
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"

ET.register_namespace("w", W_NS)
ET.register_namespace("r", R_NS)

BODY_FONT = "Times New Roman"
MONO_FONT = "Liberation Mono"


def wtag(name: str) -> str:
    return f"{{{W_NS}}}{name}"


def _set_attrs(el: ET.Element, attrs: dict[str, str]) -> ET.Element:
    for k, v in attrs.items():
        el.set(wtag(k), v)
    return el


def _ensure_first(parent: ET.Element, tag: str) -> ET.Element:
    q = wtag(tag)
    child = parent.find(q)
    if child is None:
        child = ET.Element(q)
        parent.insert(0, child)
    return child


def _ensure_child(parent: ET.Element, tag: str) -> ET.Element:
    q = wtag(tag)
    child = parent.find(q)
    if child is None:
        child = ET.SubElement(parent, q)
    return child


_RPR_ORDER = [
    "rStyle", "rFonts", "b", "bCs", "i", "iCs", "caps", "smallCaps",
    "strike", "color", "spacing", "w", "kern", "position", "sz", "szCs",
    "highlight", "u", "vertAlign",
]

_SECTPR_ORDER = [
    "footnotePr", "endnotePr", "type", "pgSz", "pgMar", "paperSrc",
    "pgBorders", "lnNumType", "pgNumType", "cols", "formProt", "vAlign",
    "noEndnote", "titlePg", "textDirection", "bidi", "rtlGutter", "docGrid",
    "printerSettings",
]

_PPR_ORDER = [
    "pStyle", "keepNext", "keepLines", "pageBreakBefore", "pBdr", "shd",
    "spacing", "ind", "jc",
]


def _order_el(parent: ET.Element, order_names: list[str]) -> None:
    order_idx = {wtag(name): i for i, name in enumerate(order_names)}
    children = list(parent)
    children.sort(key=lambda el: order_idx.get(el.tag, 999))
    for ch in children:
        parent.remove(ch)
    for ch in children:
        parent.append(ch)


def _style_rpr(
    rpr: ET.Element,
    font: str,
    sz_half_pts: int,
    color: str | None = None,
    bold: bool | None = None,
    strip_rstyle: bool = False,
) -> None:
    if strip_rstyle:
        rs = rpr.find(wtag("rStyle"))
        if rs is not None:
            rpr.remove(rs)
    rfonts = _ensure_child(rpr, "rFonts")
    _set_attrs(rfonts, {"ascii": font, "hAnsi": font, "cs": font})
    sz = _ensure_child(rpr, "sz")
    sz.set(wtag("val"), str(sz_half_pts))
    szcs = _ensure_child(rpr, "szCs")
    szcs.set(wtag("val"), str(sz_half_pts))
    if color is not None:
        col = _ensure_child(rpr, "color")
        col.set(wtag("val"), color)
    if bold is True:
        _ensure_child(rpr, "b")
        _ensure_child(rpr, "bCs")
    elif bold is False:
        for tag in ("b", "bCs"):
            el = rpr.find(wtag(tag))
            if el is not None:
                rpr.remove(el)
    _order_el(rpr, _RPR_ORDER)


def _latex_fragment_to_md(expr: str) -> str:
    """Convert inline LaTeX math into clean Unicode and Pandoc sub/superscripts."""
    s = expr.strip()
    replacements = [
        (r"\text{AOPC}_{\text{excess}}", "AOPC~excess~"),
        (r"\text{AOPC}_{\text{del}}", "AOPC~del~"),
        (r"\text{AOPC}_{\text{ins}}", "AOPC~ins~"),
        (r"p_{\text{Holm}}", "*p*~Holm~"),
        (r"p_{Holm}", "*p*~Holm~"),
        (r"\text{Holm}", "Holm"),
        (r"\text{pp}", " pp"),
        (r"\text{CI }", "CI "),
        (r"\text{VIF}", "VIF"),
        (r"\text{SMD}", "SMD"),
        (r"\text{to }", " to "),
        (r"\text{–}", "–"),
        (r"\leftrightarrow", "↔"),
        (r"\rightarrow", "→"),
        (r"\approx", "≈"),
        (r"\pm", "±"),
        (r"\times", "×"),
        (r"\ge", "≥"),
        (r"\le", "≤"),
        (r"\rho", "ρ"),
        (r"\tau", "τ"),
        (r"d_z", "*d*~*z*~"),
        (r"df = 9", "*df* = 9"),
        (r"df = 4", "*df* = 4"),
    ]
    for old, new in replacements:
        s = s.replace(old, new)
    s = re.sub(r"\^(\{[^}]+\}|-?\w)", lambda m: f"^{m.group(1).strip('{}')}^", s)
    s = re.sub(r"_\{([^}]+)\}", r"~\1~", s)
    s = re.sub(r"\\text\{([^}]+)\}", r"\1", s)
    s = s.replace("{", "").replace("}", "")
    return s


def anonymize_markdown_for_blind_review(md_text: str) -> str:
    """Strip author, institution, and repository identifiers for double-blind review."""
    text = md_text
    replacements = [
        (
            r"\*\*Author:\*\*.*?  $",
            "**Author(s):** [Anonymized for Double-Blind Peer Review]  ",
        ),
        (
            r"\*\*Affiliation:\*\*.*?  $",
            "**Affiliation(s):** [Anonymized for Double-Blind Peer Review]  ",
        ),
        (
            r"\*\*Source Repository:\*\*.*?  $",
            "**Code & Reproducibility Archive:** [Anonymized Repository Link Omitted for Double-Blind Review]  ",
        ),
    ]
    for pattern, repl in replacements:
        text = re.sub(pattern, repl, text, flags=re.M)

    text = re.sub(
        r"\[`github\.com/wasimhezam/pd_xai_voice_diagnostics`\]\(https://github\.com/wasimhezam/pd_xai_voice_diagnostics\)",
        "[Anonymized Repository Archive; Included in Supplementary Submission Package]",
        text,
    )
    text = re.sub(
        r"\*\*Wasim Hezam:\*\*.*",
        "Omitted for double-anonymized peer review (complete CRediT statement is provided on the separate Title Page).",
        text,
    )
    text = text.replace("Wasim Hezam", "[Anonymized Author]")
    text = text.replace("Department of Computer Science, Taiz University, Taiz, Yemen", "[Anonymized Institution]")
    text = text.replace("Taiz University", "[Anonymized Institution]")
    text = re.sub(r"https?://github\.com/wasimhezam/[^\s\)\]]+", "[Anonymized URL]", text)
    text = text.replace("wasimhezam", "anonymized_author")
    return text


def polish_core_xml_blind(core_bytes: bytes) -> bytes:
    """Scrub creator and modifier metadata from OOXML docProps for double-blind review."""
    root = ET.fromstring(core_bytes)
    for elem in root.iter():
        local = elem.tag.split("}")[-1]
        if local in ("creator", "lastModifiedBy", "company", "manager"):
            elem.text = "Anonymous" if local in ("creator", "lastModifiedBy") else ""
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def preprocess_markdown_for_docx(md_text: str, blinded: bool = False) -> str:
    """Prepare manuscript Markdown for clean native DOCX rendering."""
    if blinded:
        md_text = anonymize_markdown_for_blind_review(md_text)
    lines = md_text.splitlines()
    out: list[str] = []
    in_fence = False
    for line in lines:
        if line.strip().startswith("```"):
            in_fence = not in_fence
            out.append(line)
            continue
        if in_fence:
            out.append(line)
            continue

        line = re.sub(r"\$([^$\n]+?)\$", lambda m: _latex_fragment_to_md(m.group(1)), line)

        def _tick_sub(m: re.Match[str]) -> str:
            tok = m.group(1)
            if "/" in tok or ".py" in tok or ".csv" in tok or ".json" in tok or ".md" in tok or ".yaml" in tok:
                return f"`{tok}`"
            return tok

        line = re.sub(r"`([^`\n]+?)`", _tick_sub, line)
        out.append(line)
    return "\n".join(out) + "\n"


def polish_styles_xml(styles_bytes: bytes) -> bytes:
    """Apply Times New Roman 12 pt, 1.5 spacing, justified body text, and clean headings."""
    root = ET.fromstring(styles_bytes)
    body_sz = 24  # 12 pt Times New Roman

    doc_def = root.find(wtag("docDefaults"))
    if doc_def is not None:
        rpr_def = doc_def.find(f"{wtag('rPrDefault')}/{wtag('rPr')}")
        if rpr_def is not None:
            _style_rpr(rpr_def, BODY_FONT, body_sz, color="111827")
        ppr_def = doc_def.find(f"{wtag('pPrDefault')}/{wtag('pPr')}")
        if ppr_def is not None:
            sp = _ensure_child(ppr_def, "spacing")
            _set_attrs(sp, {"after": "120", "line": "360", "lineRule": "auto"})

    # (font, half_pts, hex_color, bold, space_before, space_after, line_spacing, align, keep_next)
    style_specs = {
        "Normal": (BODY_FONT, body_sz, "111827", None, None, "120", "360", "both", False),
        "BodyText": (BODY_FONT, body_sz, "111827", None, None, "120", "360", "both", False),
        "FirstParagraph": (BODY_FONT, body_sz, "111827", None, None, "120", "360", "both", False),
        "Compact": (BODY_FONT, body_sz, "111827", None, "0", "55", "305", "left", False),
        "Title": (BODY_FONT, 32, "0B1F3A", True, "0", "140", "280", "left", True),
        "Subtitle": (BODY_FONT, 22, "374151", False, "0", "120", "280", "left", True),
        "Heading1": (BODY_FONT, 28, "0F3460", True, "220", "80", "280", "left", True),
        "Heading2": (BODY_FONT, 26, "1A365D", True, "180", "70", "280", "left", True),
        "Heading3": (BODY_FONT, 24, "1F2937", True, "140", "50", "280", "left", True),
        "VerbatimChar": (MONO_FONT, 19, "1E293B", None, None, None, None, None, False),
        "BlockText": (BODY_FONT, 22, "1F2937", None, "60", "90", "310", "both", False),
        "Hyperlink": (BODY_FONT, body_sz, "1D4ED8", None, None, None, None, None, False),
    }

    for st in root.findall(wtag("style")):
        sid = st.get(wtag("styleId"))
        if sid not in style_specs:
            continue
        font, sz, col, bold, sb, sa, ln, align, keep_next = style_specs[sid]
        rpr = _ensure_child(st, "rPr")
        _style_rpr(rpr, font, sz, color=col, bold=bold)
        ppr = _ensure_child(st, "pPr")
        if sb is not None or sa is not None or ln is not None:
            sp = _ensure_child(ppr, "spacing")
            attrs = {}
            if sb is not None:
                attrs["before"] = sb
            if sa is not None:
                attrs["after"] = sa
            if ln is not None:
                attrs["line"] = ln
                attrs["lineRule"] = "auto"
            _set_attrs(sp, attrs)
        if align is not None:
            jc = _ensure_child(ppr, "jc")
            jc.set(wtag("val"), align)
        if keep_next:
            _ensure_child(ppr, "keepNext")
        if sid == "Heading1":
            pbdr = _ensure_child(ppr, "pBdr")
            btm = _ensure_child(pbdr, "bottom")
            _set_attrs(btm, {"val": "single", "sz": "6", "space": "3", "color": "CBD5E0"})
        if sid == "BlockText":
            shd = _ensure_child(ppr, "shd")
            _set_attrs(shd, {"val": "clear", "color": "auto", "fill": "F8FAFC"})
            pbdr = _ensure_child(ppr, "pBdr")
            left = _ensure_child(pbdr, "left")
            _set_attrs(left, {"val": "single", "sz": "16", "space": "8", "color": "0F3460"})
        _order_el(ppr, _PPR_ORDER)

    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def _para_text(p: ET.Element) -> str:
    return "".join(t.text or "" for t in p.findall(f".//{wtag('t')}"))


def polish_document_xml(
    doc_bytes: bytes,
    margin_twips: int = 1120,
    line_numbers: bool = False,
) -> bytes:
    """Enforce clean A4 0.875-in margins, optional continuous line numbers, and crisp tables."""
    root = ET.fromstring(doc_bytes)
    body = root.find(wtag("body"))
    if body is None:
        return doc_bytes

    for sect in body.findall(f".//{wtag('sectPr')}"):
        pg_sz = _ensure_child(sect, "pgSz")
        _set_attrs(pg_sz, {"w": "11906", "h": "16838"})
        pg_mar = _ensure_child(sect, "pgMar")
        _set_attrs(pg_mar, {
            "top": str(margin_twips),
            "bottom": str(margin_twips),
            "left": str(margin_twips),
            "right": str(margin_twips),
            "header": "500",
            "footer": "500",
            "gutter": "0",
        })
        if line_numbers:
            ln = _ensure_child(sect, "lnNumType")
            _set_attrs(ln, {"countBy": "1", "restart": "continuous"})
        _order_el(sect, _SECTPR_ORDER)

    for p in body.findall(f".//{wtag('p')}"):
        txt = _para_text(p).strip()
        if p.find(f".//{wtag('drawing')}") is not None:
            ppr = _ensure_first(p, "pPr")
            _ensure_child(ppr, "jc").set(wtag("val"), "center")
            _ensure_child(ppr, "keepNext")
            _order_el(ppr, _PPR_ORDER)
        elif txt.startswith((
            "Figure ",
            "Table ",
            "Author:",
            "Author(s):",
            "*Corresponding Author:",
            "Affiliation:",
            "Affiliation(s):",
            "Source Repository:",
            "Code & Reproducibility Archive:",
            "Version / Date:",
            "Keywords:",
            "Word & Element Counts:",
            "Date:",
            "Corresponding Author:",
            "Email:",
            "Manuscript Title:",
            "Running Title:",
            "To the Editorial Board",
            "Dear ",
            "Sincerely,",
            "Wasim Hezam",
            "Repository:",
            "Biomedical Signal Processing",
            "Department of Computer Science",
        )):
            ppr = _ensure_first(p, "pPr")
            _ensure_child(ppr, "jc").set(wtag("val"), "left")
            if txt.startswith("Table "):
                _ensure_child(ppr, "keepNext")
            if txt.startswith((
                "Author:",
                "Author(s):",
                "*Corresponding Author:",
                "Affiliation:",
                "Affiliation(s):",
                "Source Repository:",
                "Code & Reproducibility Archive:",
                "Version / Date:",
                "Word & Element Counts:",
                "Date:",
                "Corresponding Author:",
                "Email:",
                "Running Title:",
                "Wasim Hezam",
                "Repository:",
                "Department of Computer Science",
            )):
                sp = _ensure_child(ppr, "spacing")
                _set_attrs(sp, {"before": "0", "after": "40", "line": "280", "lineRule": "auto"})
            _order_el(ppr, _PPR_ORDER)
        elif re.match(r"^\[\d+\]\s", txt):
            ppr = _ensure_first(p, "pPr")
            _ensure_child(ppr, "jc").set(wtag("val"), "left")
            sp = _ensure_child(ppr, "spacing")
            _set_attrs(sp, {"before": "0", "after": "55", "line": "270", "lineRule": "auto"})
            ind = _ensure_child(ppr, "ind")
            _set_attrs(ind, {"left": "360", "hanging": "360"})
            _order_el(ppr, _PPR_ORDER)
            for r in p.findall(f".//{wtag('r')}"):
                rpr = _ensure_first(r, "rPr")
                _style_rpr(rpr, BODY_FONT, 20, color="111827")

    for tbl in body.findall(f".//{wtag('tbl')}"):
        tbl_pr = _ensure_first(tbl, "tblPr")
        tbl_w = _ensure_child(tbl_pr, "tblW")
        _set_attrs(tbl_w, {"w": "5000", "type": "pct"})
        _ensure_child(tbl_pr, "tblLayout").set(wtag("type"), "autofit")

        borders = _ensure_child(tbl_pr, "tblBorders")
        for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
            b = _ensure_child(borders, side)
            _set_attrs(b, {"val": "single", "sz": "4", "space": "0", "color": "CBD5E0"})

        rows = tbl.findall(wtag("tr"))
        n_cols = len(rows[0].findall(wtag("tc"))) if rows else 4
        tbl_sz = 15 if n_cols >= 7 else (16 if n_cols >= 6 else 18)
        pad_lr = "38" if n_cols >= 6 else "65"

        cell_mar = _ensure_child(tbl_pr, "tblCellMar")
        for side, wv in [("top", "50"), ("bottom", "50"), ("left", pad_lr), ("right", pad_lr)]:
            _set_attrs(_ensure_child(cell_mar, side), {"w": wv, "type": "dxa"})

        # Clear fixed Pandoc tblGrid widths on wide tables so Word/LibreOffice autofit cleanly
        if n_cols >= 6:
            grid = tbl.find(wtag("tblGrid"))
            if grid is not None:
                for gc in grid.findall(wtag("gridCol")):
                    if wtag("w") in gc.attrib:
                        del gc.attrib[wtag("w")]

        for r_idx, tr in enumerate(rows):
            tr_pr = _ensure_first(tr, "trPr")
            _ensure_child(tr_pr, "cantSplit")
            if r_idx == 0:
                _ensure_child(tr_pr, "tblHeader")

            fill = "0F3460" if r_idx == 0 else ("F8FAFC" if r_idx % 2 == 0 else "FFFFFF")
            for tc in tr.findall(wtag("tc")):
                tc_pr = _ensure_first(tc, "tcPr")
                shd = _ensure_child(tc_pr, "shd")
                _set_attrs(shd, {"val": "clear", "color": "auto", "fill": fill})
                _set_attrs(_ensure_child(tc_pr, "vAlign"), {"val": "center"})
                for p in tc.findall(wtag("p")):
                    ppr = _ensure_first(p, "pPr")
                    _ensure_child(ppr, "jc").set(wtag("val"), "left")
                    sp = _ensure_child(ppr, "spacing")
                    _set_attrs(sp, {"before": "0", "after": "15", "line": "240", "lineRule": "auto"})
                    _order_el(ppr, _PPR_ORDER)
                    for r in p.findall(f".//{wtag('r')}"):
                        rpr = _ensure_first(r, "rPr")
                        if r_idx == 0:
                            _style_rpr(rpr, BODY_FONT, tbl_sz, color="FFFFFF", bold=True, strip_rstyle=True)
                        else:
                            _style_rpr(rpr, BODY_FONT, tbl_sz, color="111827", strip_rstyle=True)

    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def export_technical_report(
    md_path: Path,
    docx_path: Path,
    blinded: bool = False,
    line_numbers: bool = False,
) -> Path:
    """Compile Markdown manuscript to editable Times New Roman DOCX and LibreOffice PDF."""
    docx_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_md = preprocess_markdown_for_docx(
        md_path.read_text(encoding="utf-8"), blinded=blinded
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_md = Path(tmpdir) / md_path.name
        tmp_md.write_text(cleaned_md, encoding="utf-8")
        raw_docx = Path(tmpdir) / "raw.docx"
        res_paths = f"{md_path.parent}:{ROOT}:{ROOT / 'docs' / 'figures'}"
        subprocess.run([
            "pandoc",
            str(tmp_md),
            "--from", "markdown+pipe_tables+task_lists+strikeout+subscript+superscript",
            "--to", "docx",
            "--resource-path", res_paths,
            "--standalone",
            "-o", str(raw_docx),
        ], check=True)

        polished = Path(tmpdir) / "polished.docx"
        with zipfile.ZipFile(raw_docx, "r") as zin, zipfile.ZipFile(polished, "w", zipfile.ZIP_DEFLATED) as zout:
            for item in zin.infolist():
                data = zin.read(item.filename)
                if item.filename == "word/styles.xml":
                    data = polish_styles_xml(data)
                elif item.filename == "word/document.xml":
                    data = polish_document_xml(data, line_numbers=line_numbers)
                elif blinded and item.filename in ("docProps/core.xml", "docProps/app.xml"):
                    data = polish_core_xml_blind(data)
                zout.writestr(item, data)
        shutil.copy2(polished, docx_path)

    env = os.environ.copy()
    env["HOME"] = "/tmp"
    subprocess.run([
        "libreoffice",
        "-env:UserInstallation=file:///tmp/lo_profile",
        "--headless",
        "--convert-to", "pdf",
        "--outdir", str(docx_path.parent),
        str(docx_path),
    ], check=True, env=env)
    return docx_path.with_suffix(".pdf")


def main() -> None:
    targets = [
        ("TECHNICAL_REPORT.md", "TECHNICAL_REPORT.docx", False, False),
        ("TECHNICAL_REPORT.md", "TECHNICAL_REPORT_BLINDED.docx", True, True),
        ("TITLE_PAGE.md", "TITLE_PAGE.docx", False, False),
        ("HIGHLIGHTS.md", "HIGHLIGHTS.docx", False, False),
        ("COVER_LETTER.md", "COVER_LETTER.docx", False, False),
    ]
    for src_name, dst_name, blind_flag, ln_flag in targets:
        src_path = ROOT / "docs" / src_name
        if not src_path.exists():
            continue
        dst_docx = ROOT / "docs" / dst_name
        pdf_path = export_technical_report(
            src_path, dst_docx, blinded=blind_flag, line_numbers=ln_flag
        )
        print(f"Exported: {dst_docx.name} & {pdf_path.name} (blinded={blind_flag}, line_numbers={ln_flag})")


if __name__ == "__main__":
    main()
