"""Conversión del informe Markdown a Word (.docx) con tablas e imágenes, más un Excel consolidado."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from . import comun as C


def _runs(par, texto):
    for trozo in re.split(r"(\*\*[^*]+\*\*|`[^`]+`)", texto):
        if trozo.startswith("**") and trozo.endswith("**"):
            par.add_run(trozo[2:-2]).bold = True
        elif trozo.startswith("`") and trozo.endswith("`"):
            r = par.add_run(trozo[1:-1]); r.font.name = "Consolas"
        else:
            par.add_run(trozo)


def md_a_docx(md: Path, docx: Path):
    from docx import Document
    from docx.shared import Cm, Pt
    doc = Document()
    doc.styles["Normal"].font.name = "Calibri"; doc.styles["Normal"].font.size = Pt(10.5)
    lineas = md.read_text(encoding="utf-8").splitlines()
    i = 0
    while i < len(lineas):
        l = lineas[i]
        if l.startswith("|") and i + 1 < len(lineas) and set(lineas[i + 1].replace("|", "").strip()) <= set("-: "):
            filas = [l]; i += 2
            while i < len(lineas) and lineas[i].startswith("|"):
                filas.append(lineas[i]); i += 1
            celdas = [[c.strip() for c in f.strip().strip("|").split("|")] for f in filas]
            t = doc.add_table(rows=len(celdas), cols=len(celdas[0])); t.style = "Light Grid Accent 1"
            for r, fila in enumerate(celdas):
                for c, v in enumerate(fila[:len(celdas[0])]):
                    p = t.cell(r, c).paragraphs[0]; _runs(p, v.replace("**", "") if r == 0 else v)
                    for run in p.runs:
                        run.font.size = Pt(8.5); run.bold = run.bold or r == 0
            doc.add_paragraph()
            continue
        m = re.match(r"!\[(.*)\]\((.+)\)", l.strip())
        if m:
            ruta = (md.parent / m.group(2)).resolve()
            if ruta.exists():
                doc.add_picture(str(ruta), width=Cm(16))
                cap = doc.add_paragraph(m.group(1)); cap.runs[0].italic = True
            i += 1; continue
        if l.startswith("#"):
            nivel = len(l) - len(l.lstrip("#"))
            doc.add_heading(l.lstrip("#").strip(), level=min(nivel, 4))
        elif l.strip().startswith(("* ", "- ")):
            _runs(doc.add_paragraph(style="List Bullet"), l.strip()[2:])
        elif re.match(r"^\d+\. ", l.strip()):
            _runs(doc.add_paragraph(style="List Number"), re.sub(r"^\d+\. ", "", l.strip()))
        elif l.startswith(">"):
            p = doc.add_paragraph(); _runs(p, l.lstrip("> ")); p.runs and setattr(p.runs[0], "italic", True)
        elif l.strip() and not l.startswith("```"):
            _runs(doc.add_paragraph(), l)
        i += 1
    doc.save(docx)


def _html_inline(texto: str) -> str:
    import html
    t = html.escape(texto, quote=False)
    t = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    t = re.sub(r"(?<![*\w])\*([^*\s][^*]*)\*(?!\*)", r"<i>\1</i>", t)
    return t


def md_a_html(md: Path, destino: Path) -> Path:
    """Markdown -> HTML autocontenido (sin dependencias). Sirve para abrir en Word y guardar como .docx/.pdf
    cuando python-docx no está instalado. Las imágenes se referencian por ruta absoluta."""
    lineas = md.read_text(encoding="utf-8").splitlines()
    out = ["<html><head><meta charset='utf-8'><style>body{font-family:Calibri;font-size:10.5pt}"
           "table{border-collapse:collapse;font-size:8.5pt}td,th{border:1px solid #999;padding:2px 5px}"
           "th{background:#dde6f0}code{font-family:Consolas;font-size:9pt}blockquote{font-style:italic;color:#444}"
           "img{width:16cm}.cap{font-style:italic;font-size:9pt}</style></head><body>"]
    i, lista, en_codigo = 0, None, False
    def cerrar():
        nonlocal lista
        if lista: out.append(f"</{lista}>"); lista = None
    while i < len(lineas):
        l = lineas[i]; s = l.strip()
        if s.startswith("```"):
            cerrar(); out.append("</pre>" if en_codigo else "<pre>"); en_codigo = not en_codigo; i += 1; continue
        if en_codigo:
            import html; out.append(html.escape(l)); i += 1; continue
        if l.startswith("|") and i + 1 < len(lineas) and set(lineas[i + 1].replace("|", "").strip()) <= set("-: "):
            cerrar(); filas = [l]; i += 2
            while i < len(lineas) and lineas[i].startswith("|"):
                filas.append(lineas[i]); i += 1
            out.append("<table>")
            for r, f in enumerate(filas):
                tag = "th" if r == 0 else "td"
                out.append("<tr>" + "".join(f"<{tag}>{_html_inline(c.strip())}</{tag}>" for c in f.strip().strip("|").split("|")) + "</tr>")
            out.append("</table><br>"); continue
        m = re.match(r"!\[(.*)\]\((.+)\)", s)
        if m:
            cerrar(); ruta = (md.parent / m.group(2)).resolve()
            if ruta.exists():
                uri = re.sub(r"^file:///mnt/([a-z])/", lambda k: f"file:///{k.group(1).upper()}:/", ruta.as_uri())
                out.append(f"<p><img src='{uri}'></p><p class='cap'>{_html_inline(m.group(1))}</p>")
        elif s.startswith("<!--"):
            pass
        elif l.startswith("#"):
            cerrar(); n = min(len(l) - len(l.lstrip("#")), 4); out.append(f"<h{n}>{_html_inline(l.lstrip('#').strip())}</h{n}>")
        elif re.match(r"^(\s*)([*-]|\d+\.) ", l):
            tipo = "ol" if re.match(r"^\s*\d+\. ", l) else "ul"
            if lista != tipo: cerrar(); out.append(f"<{tipo}>"); lista = tipo
            out.append(f"<li>{_html_inline(re.sub(r'^\s*([*-]|\d+\.) ', '', l))}</li>")
        elif s.startswith(">"):
            cerrar(); out.append(f"<blockquote>{_html_inline(s.lstrip('> '))}</blockquote>")
        elif s:
            cerrar(); out.append(f"<p>{_html_inline(s)}</p>")
        else:
            cerrar()
        i += 1
    cerrar(); out.append("</body></html>")
    destino.write_text("\n".join(out), encoding="utf-8")
    return destino


def excel_consolidado(destino: Path):
    hojas = {
        "test_val_vs_test": C.SALIDA / "02_test_diagnostico/comparacion_validacion_vs_test.csv",
        "robustez": C.SALIDA / "05_robustez_visual/robustez_metricas.csv",
        "robustez_resumen": C.SALIDA / "05_robustez_visual/robustez_resumen.csv",
        "fondo": C.SALIDA / "06_dependencia_fondo/resumen_dependencia_fondo.csv",
        "mascaras": C.SALIDA / "06_dependencia_fondo/calidad_mascaras.csv",
        "gradcam_oclusion": C.SALIDA / "07_gradcam/resumen_gradcam_oclusion.csv",
        "ablacion_ambiental": C.SALIDA / "08_ablacion_ambiental/ablacion_ambiental.csv",
        "ood_visual": C.SALIDA / "09_fuera_distribucion/ood_visual.csv",
        "ood_multimodal": C.SALIDA / "09_fuera_distribucion/ood_multimodal.csv",
        "rendimiento": C.SALIDA / "12_rendimiento_computacional/rendimiento.csv",
        "manifiesto_externo": C.SALIDA / "03_dataset_externo/manifiesto_externo.csv",
        "externo_ampliado": C.SALIDA / "15_etiquetado_externo/manifiesto_externo_ampliado.csv",
        "sesgo_medianas": C.SALIDA / "15_etiquetado_externo/sesgo_alta/medianas_caracteristicas_por_origen.csv",
        "sesgo_correlaciones": C.SALIDA / "15_etiquetado_externo/sesgo_alta/correlacion_p_alta_vs_caracteristicas.csv",
    }
    with pd.ExcelWriter(destino) as xw:
        for nombre, ruta in hojas.items():
            if ruta.exists():
                pd.read_csv(ruta).to_excel(xw, sheet_name=nombre[:31], index=False)
