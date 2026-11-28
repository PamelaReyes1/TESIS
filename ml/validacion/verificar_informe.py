"""Recalcula desde los CSV/JSON guardados cada cifra citada en el informe final y la compara.

    python -m validacion.verificar_informe        (desde ml/, en WSL)

Escribe 14_informe_final/verificacion_conclusiones.csv y .md. No modifica el informe.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn import metrics as skm

from . import comun as C

R = C.SALIDA
CL = C.CLASES


def _f1(y, p):
    return skm.f1_score(y, p, labels=[0, 1, 2], average="macro", zero_division=0)


def _cm(d):
    return skm.confusion_matrix(d.clase_real.map(CL.index), d.clase_predicha.map(CL.index), labels=[0, 1, 2]).tolist()


def comprobaciones():
    filas = []

    def add(seccion, afirmacion, informe, calculado, tol=0.0):
        if isinstance(informe, (int, float)) and isinstance(calculado, (int, float, np.floating, np.integer)):
            ok = abs(float(informe) - float(calculado)) <= tol
            calculado = round(float(calculado), 4)
        else:
            ok = informe == calculado
        filas.append({"seccion": seccion, "afirmacion": afirmacion, "valor_informe": str(informe),
                      "valor_recalculado": str(calculado), "coincide": bool(ok)})

    # --- 2.2 test diagnóstico
    for m, f1v, f1t, cm in (("visual", .957, .979, [[43, 0, 0], [1, 40, 1], [1, 0, 58]]),
                            ("multimodal", .948, .992, [[43, 0, 0], [1, 41, 0], [0, 0, 59]])):
        t = pd.read_csv(R / f"02_test_diagnostico/predicciones_test_{m}.csv")
        v = pd.read_csv(R / f"02_test_diagnostico/predicciones_validation_{m}.csv")
        add("2.2", f"F1 macro test {m}", f1t, _f1(t.clase_real.map(CL.index), t.clase_predicha.map(CL.index)), .0005)
        add("2.2", f"F1 macro validación {m}", f1v, _f1(v.clase_real.map(CL.index), v.clase_predicha.map(CL.index)), .0005)
        add("2.2", f"Matriz de confusión test {m}", cm, _cm(t))
        add("2.2", f"n test {m}", 144, len(t)); add("2.2", f"n validación {m}", 121, len(v))
        add("2.2", f"Alta→Sano en test {m}", 0, int(((t.clase_real == CL[0]) & (t.clase_predicha == "Sano")).sum()))
        add("2.2", f"Errores test con confianza > 0,9 {m}", 0, int(((t.clase_real != t.clase_predicha) & (t.confianza > .9)).sum()))
        add("2.2", f"Grupos de test {m}", 6, t.grupo.nunique())
    # --- 2.3 externas
    for m, b_alta, c_alta in (("visual", 184, 13), ("multimodal", 147, 13)):
        p = pd.read_csv(R / f"04_validacion_externa/predicciones_externas_{m}.csv")
        if m == "multimodal":
            p = p[p.escenario_ambiental == "IMPUTADA_media_train"]
        ev = set(pd.read_csv(R / "15_etiquetado_externo/etiquetas_externas.csv", dtype=str).image_id)
        p = p[p.image_id.isin(ev)]
        b = p[p.grupo_independencia.str.startswith("B")]; c = p[p.grupo_independencia.str.startswith("C")]
        add("2.3", f"Fotos B evaluadas ({m})", 296, len(b)); add("2.3", f"Fotos C evaluadas ({m})", 22, len(c))
        add("2.3", f"B predichas Alta ({m})", b_alta, int((b.clase_predicha == CL[0]).sum()))
        add("2.3", f"C predichas Alta ({m})", c_alta, int((c.clase_predicha == CL[0]).sum()))
        add("2.3", f"Confianza media B ({m})", .68 if m == "visual" else .63, b.confianza.mean(), .005)
    pv = pd.read_csv(R / "04_validacion_externa/predicciones_externas_visual.csv").set_index("image_id")
    pm = pd.read_csv(R / "04_validacion_externa/predicciones_externas_multimodal.csv")
    pm = pm[pm.escenario_ambiental == "IMPUTADA_media_train"].set_index("image_id")
    ids = pv.index.intersection(pm.index)
    add("2.3", "Acuerdo visual–multimodal en externas (B+C+D)", .74, (pv.loc[ids, "clase_predicha"] == pm.loc[ids, "clase_predicha"]).mean(), .006)
    et = pd.read_csv(R / "15_etiquetado_externo/etiquetas_externas.csv", dtype=str, keep_default_na=False)
    add("2.3", "Etiquetas verificadas QC", 0, int((et.estado_etiqueta == "verificada_QC").sum()))
    add("2.3", "Fotos en el etiquetador (B+C)", 318, len(et))
    # --- 2.4 robustez
    rb = pd.read_csv(R / "05_robustez_visual/robustez_metricas.csv")
    def f1r(m, tr, niv):
        s = rb[(rb.modelo == m) & (rb.transformacion == tr) & np.isclose(rb.nivel.astype(float), niv)]
        return float(s.f1_macro.iloc[0]) if len(s) else float("nan")
    add("2.4", "Ruido σ=40, F1 visual", .28, f1r("visual", "ruido", 40), .01)
    add("2.4", "Desenfoque σ=2, F1 multimodal", .875, f1r("multimodal", "desenfoque", 2), .005)
    add("2.4", "Desenfoque σ=2, F1 visual", 1.0, f1r("visual", "desenfoque", 2), .005)
    add("2.4", "Zoom 0,6, F1 visual", .56, f1r("visual", "zoom", .6), .01)
    add("2.4", "Rotación 90°, F1 visual", .57, f1r("visual", "rotacion", 90), .01)
    rs = pd.read_csv(R / "05_robustez_visual/robustez_resumen.csv")
    add("2.4", "Estabilidad moderada visual (%)", 97.3, float(rs[(rs.modelo == "visual") & (rs.tipo == "moderado")].estables_pct.iloc[0]), .05)
    # --- 2.7 fondo
    for m, orig, fondo_de, solo in (("visual", 97.9, 58.3, 55.6), ("multimodal", 99.3, 73.3, 54.2)):
        f = pd.read_csv(R / f"06_dependencia_fondo/predicciones_fondo_{m}.csv")
        pct = lambda v: 100 * (f[f.variante == v].clase_predicha == f[f.variante == v].clase_real).mean()
        add("2.7", f"Original, % clase real ({m})", orig, pct("original"), .05)
        add("2.7", f"Fondo de otra clase, % clase real ({m})", fondo_de, pct("fondo_de"), .05)
        add("2.7", f"Solo fondo inpainting, % clase real ({m})", solo, pct("solo_fondo_inpainting"), .05)
        s = f[f.variante == "solo_fondo_inpainting"]
        add("2.7", f"Solo fondo: Alta→Alta ({m})", 43, int(((s.clase_real == CL[0]) & (s.clase_predicha == CL[0])).sum()))
        add("2.7", f"Solo fondo: Sano→Sano ({m})", 0, int(((s.clase_real == "Sano") & (s.clase_predicha == "Sano")).sum()))
    f = pd.read_csv(R / "06_dependencia_fondo/predicciones_fondo_visual.csv")
    s = f[(f.variante == "fondo_de") & (f.clase_real == "Sano") & (f.clase_objetivo == CL[0])]
    add("2.5", "Sano sobre fondo Alta → Alta (visual)", 38, int((s.clase_predicha == CL[0]).sum()))
    s = f[f.variante == "racimo_mitad_izq_oculta"]
    add("2.8", "Mitad izquierda oculta, % acierto visual", 44, 100 * (s.clase_predicha == s.clase_real).mean(), .5)
    # --- 2.8 grad-cam
    g = pd.read_csv(R / "07_gradcam/resumen_gradcam_oclusion.csv")
    add("2.8", "Grad-CAM en racimo, mínimo", .51, g.gradcam_en_racimo_frac.min(), .01)
    add("2.8", "Grad-CAM en racimo, máximo", .70, g.gradcam_en_racimo_frac.max(), .01)
    # --- 2.9 ablación
    ab = pd.read_csv(R / "08_ablacion_ambiental/ablacion_ambiental.csv")
    v = ab[(ab.conjunto == "validation") & (ab.escenario == "B_permutacion_TH")]
    add("2.9", "Validación: semillas con caída ≥ 0,02 al permutar T/H", .167, float(v.frac_semillas_caida_f1_mayor_0_02.iloc[0]), .001)
    bj = json.loads((R / "08_ablacion_ambiental/barridos_ambientales.json").read_text(encoding="utf-8"))
    add("2.9", "Barrido fuera de rango: claves disponibles", "ver JSON", "ver JSON")
    filas[-1]["valor_recalculado"] = json.dumps(bj, ensure_ascii=False)[:300]
    # --- 2.10 comparación
    cp = json.loads((R / "11_comparacion_estadistica/comparacion_emparejada.json").read_text(encoding="utf-8"))
    add("2.10", "Test: solo multimodal acierta", 2, cp["test"]["solo_multimodal_acierta"])
    add("2.10", "Test: solo visual acierta", 0, cp["test"]["solo_visual_acierta"])
    add("2.10", "Test: McNemar p", .5, cp["test"]["mcnemar_exacto_p"], .001)
    # --- 2.11 calibración
    ca = json.loads((R / "10_calibracion/calibracion.json").read_text(encoding="utf-8"))
    add("2.11", "Umbral provisional visual", .644, ca["umbral_provisional"]["visual"]["umbral_confianza_provisional"], .001)
    add("2.11", "Umbral provisional multimodal", .711, ca["umbral_provisional"]["multimodal"]["umbral_confianza_provisional"], .001)
    # --- 2.12 OOD
    for m, pct in (("visual", 14.8), ("multimodal", 18.5)):
        o = pd.read_csv(R / f"09_fuera_distribucion/ood_{m}.csv")
        add("2.12", f"OOD con confianza > 0,9 (%) {m}", pct, 100 * (o.confianza_max > .9).mean(), .05)
        add("2.12", f"Entradas OOD {m}", 54, len(o))
    # --- 2.13 rendimiento
    rd = pd.read_csv(R / "12_rendimiento_computacional/rendimiento.csv")
    for m, dev, ms in (("visual", "GPU", 9.2), ("multimodal", "GPU", 9.6), ("visual", "CPU", 26.5), ("multimodal", "CPU", 27.8)):
        s = rd[(rd.modelo == f"MobileNetV2 {m}") & (rd.dispositivo == dev)]
        add("2.13", f"tf.function {m} {dev} (ms)", ms, float(s.inferencia_tf_function_mediana_ms.iloc[0]), .05)
    # --- 3 sesgo
    e = pd.read_csv(R / "15_etiquetado_externo/sesgo_alta/externas_caracteristicas_y_predicciones.csv")
    b = e[e.origen == "externa_B"]; low = (b.ancho == 320) & (b.alto == 240)
    add("3", "Alta visual en B con 320×240", 163, int((low & (b.pred_visual == CL[0])).sum()))
    add("3", "Fotos B con 320×240", 256, int(low.sum()))
    cl = e[e.brillo.between(95, 135) & (e.saturacion < 45)]
    add("3", "Fotos externas en la zona brillo/saturación de Alta", 124, len(cl))
    add("3", "…de ellas predichas Alta (visual)", 117, int((cl.pred_visual == CL[0]).sum()))
    return pd.DataFrame(filas)


def main():
    df = comprobaciones()
    out = R / "14_informe_final"
    df.to_csv(out / "verificacion_conclusiones.csv", index=False, encoding="utf-8-sig")
    n_ok = int(df.coincide.sum())
    lineas = ["# Verificación de las cifras del informe contra los archivos guardados", "",
              f"Comprobaciones: {len(df)} · coinciden: {n_ok} · no coinciden: {len(df) - n_ok}", "",
              "| Sección | Afirmación | Informe | Recalculado | ¿Coincide? |", "|---|---|---|---|---|"]
    for r in df.itertuples():
        lineas.append(f"| {r.seccion} | {r.afirmacion} | {r.valor_informe} | {r.valor_recalculado[:80]} | {'sí' if r.coincide else '**NO**'} |")
    (out / "verificacion_conclusiones.md").write_text("\n".join(lineas) + "\n", encoding="utf-8")
    print(df[~df.coincide].to_string() if n_ok < len(df) else "todo coincide", f"\n{n_ok}/{len(df)}")


if __name__ == "__main__":
    main()
