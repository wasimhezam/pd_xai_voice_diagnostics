#!/usr/bin/env python3
"""Export docs/TECHNICAL_REPORT.md to styled, editable DOCX and PDF."""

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


def _order_rpr(rpr: ET.Element) -> None:
    order_idx = {wtag(name): i for i, name in enumerate(_RPR_ORDER)}
    children = list(rpr)
    children.sort(key=lambda el: order_idx.get(el.tag, 999))
    for ch in children:
        rpr.remove(ch)
    for ch in children:
        rpr.append(ch)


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
    _order_rpr(rpr)


def _latex_fragment_to_md(expr: str) -> str:
    """Convert inline LaTeX math into crisp Pandoc Unicode / subscript text."""
    s = expr.strip()
    replacements = [
        (r"\text{AOPC}_{\text{excess}}", "AOPC~excess~"),
        (r"\text{AOPC}_{\text{del}}", "AOPC~del~"),
        (r"\text{AOPC}_{\text{ins}}", "AOPC~ins~"),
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
        (r"p_{\text{Holm}}", "*p*~Holm~"),
        (r"p_{Holm}", "*p*~Holm~"),
        (r"d_z", "*d*~*z*~"),
        (r"df = 9", "*df* = 9"),
    ]
    for old, new in replacements:
        s = s.replace(old, new)
    s = re.sub(r"\^(\{[^}]+\}|\w)", lambda m: f"^{m.group(1).strip('{}')}^", s)
    s = re.sub(r"_\{([^}]+)\}", r"~\1~", s)
    s = re.sub(r"\\text\{([^}]+)\}", r"\1", s)
    s = s.replace("{", "").replace("}", "")
    return s


def preprocess_markdown_for_docx(md_text: str) -> str:
    """Convert LaTeX spans and code ticks cleanly for Word / PDF export."""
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
    root = ET.fromstring(styles_bytes)
    body_sz = 19  # 9.5 pt

    doc_def = root.find(wtag("docDefaults"))
    if doc_def is not None:
        rpr_def = doc_def.find(f"{wtag('rPrDefault')}/{wtag('rPr')}")
        if rpr_def is not None:
            _style_rpr(rpr_def, "Carlito", body_sz, color="1A202C")
        ppr_def = doc_def.find(f"{wtag('pPrDefault')}/{wtag('pPr')}")
        if ppr_def is not None:
            sp = _ensure_child(ppr_def, "spacing")
            _set_attrs(sp, {"after": "90", "line": "265", "lineRule": "auto"})

    style_specs = {
        "Normal": ("Carlito", body_sz, "1A202C", None, None, None),
        "BodyText": ("Carlito", body_sz, "1A202C", None, None, None),
        "Compact": ("Carlito", body_sz, "1A202C", None, "0", "55"),
        "Title": ("Caladea", 28, "0B1F3A", True, "0", "80"),
        "Subtitle": ("Carlito", 18, "4A5568", False, "0", "80"),
        "Heading1": ("Carlito", 23, "0F3460", True, "150", "45"),
        "Heading2": ("Carlito", 20, "1A365D", True, "115", "35"),
        "Heading3": ("Carlito", 18, "2B6CB0", True, "75", "25"),
        "VerbatimChar": ("Liberation Mono", 16, "1E293B", None, None, None),
        "BlockText": ("Carlito", 18, "1A202C", None, "40", "65"),
        "Hyperlink": ("Carlito", body_sz, "1D4ED8", None, None, None),
    }

    for st in root.findall(wtag("style")):
        sid = st.get(wtag("styleId"))
        if sid not in style_specs:
            continue
        font, sz, col, bold, sb, sa = style_specs[sid]
        rpr = _ensure_child(st, "rPr")
        _style_rpr(rpr, font, sz, color=col, bold=bold)
        if sb is not None or sa is not None:
            ppr = _ensure_child(st, "pPr")
            sp = _ensure_child(ppr, "spacing")
            attrs = {}
            if sb is not None:
                attrs["before"] = sb
            if sa is not None:
                attrs["after"] = sa
            _set_attrs(sp, attrs)
        if sid == "Heading1":
            ppr = _ensure_child(st, "pPr")
            pbdr = _ensure_child(ppr, "pBdr")
            btm = _ensure_child(pbdr, "bottom")
            _set_attrs(btm, {"val": "single", "sz": "6", "space": "3", "color": "90CDF4"})
        if sid == "BlockText":
            ppr = _ensure_child(st, "pPr")
            shd = _ensure_child(ppr, "shd")
            _set_attrs(shd, {"val": "clear", "color": "auto", "fill": "F7FAFC"})
            pbdr = _ensure_child(ppr, "pBdr")
            left = _ensure_child(pbdr, "left")
            _set_attrs(left, {"val": "single", "sz": "18", "space": "8", "color": "0F3460"})

    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def polish_document_xml(doc_bytes: bytes, margin_twips: int = 720) -> bytes:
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
            "header": "400",
            "footer": "400",
            "gutter": "0",
        })

    for p in body.findall(f".//{wtag('p')}"):
        if p.find(f".//{wtag('drawing')}") is not None:
            ppr = _ensure_first(p, "pPr")
            jc = _ensure_child(ppr, "jc")
            jc.set(wtag("val"), "center")

    for tbl in body.findall(f".//{wtag('tbl')}"):
        tbl_pr = _ensure_first(tbl, "tblPr")
        tbl_w = _ensure_child(tbl_pr, "tblW")
        _set_attrs(tbl_w, {"w": "5000", "type": "pct"})

        borders = _ensure_child(tbl_pr, "tblBorders")
        for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
            b = _ensure_child(borders, side)
            _set_attrs(b, {"val": "single", "sz": "4", "space": "0", "color": "CBD5E0"})

        cell_mar = _ensure_child(tbl_pr, "tblCellMar")
        for side, wv in [("top", "48"), ("bottom", "48"), ("left", "60"), ("right", "60")]:
            _set_attrs(_ensure_child(cell_mar, side), {"w": wv, "type": "dxa"})

        rows = tbl.findall(wtag("tr"))
        n_cols = len(rows[0].findall(wtag("tc"))) if rows else 4
        tbl_sz = 14 if n_cols >= 7 else 15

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
                    sp = _ensure_child(ppr, "spacing")
                    _set_attrs(sp, {"before": "0", "after": "15", "line": "225", "lineRule": "auto"})
                    for r in p.findall(f".//{wtag('r')}"):
                        rpr = _ensure_first(r, "rPr")
                        if r_idx == 0:
                            _style_rpr(rpr, "Carlito", tbl_sz, color="FFFFFF", bold=True, strip_rstyle=True)
                        else:
                            _style_rpr(rpr, "Carlito", tbl_sz, color="1A202C", strip_rstyle=True)

    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def export_technical_report(md_path: Path, docx_path: Path) -> Path:
    docx_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_md = preprocess_markdown_for_docx(md_path.read_text(encoding="utf-8"))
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
                    data = polish_document_xml(data)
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
    md_path = ROOT / "docs" / "TECHNICAL_REPORT.md"
    docx_path = ROOT / "docs" / "TECHNICAL_REPORT.docx"
    pdf_path = export_technical_report(md_path, docx_path)
    print(f"DOCX generated: {docx_path}")
    print(f"PDF synced:     {pdf_path}")


if __name__ == "__main__":
    main()
