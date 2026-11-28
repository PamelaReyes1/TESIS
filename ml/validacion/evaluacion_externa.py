"""Evaluación supervisada de fotos externas, SOLO con etiquetas humanas (después del etiquetado ciego).

    from validacion.evaluacion_externa import evaluar_etiquetadas
    r = evaluar_etiquetadas(solo_verificadas=True)

Reglas:
* Por defecto solo cuenta etiquetas `verificada_QC`; con solo_verificadas=False las provisionales
  se reportan aparte y marcadas como tales.
* Los grupos B (plataforma) y C (históricas ya inspeccionadas) NUNCA se mezclan; D queda excluido.
* «Dudoso», «No contiene uvas» y «Calidad insuficiente» no entran en Accuracy/F1: se resumen aparte.
* El multimodal se evalúa con T/H REALES solo donde hay medición sincronizada con la captura;
  el resto usa T/H IMPUTADAS y se reporta como escenario hipotético, por separado.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn import metrics as skm

from uvas_ml.evaluacion import metricas

from . import comun as C

DIR = C.SALIDA / "15_etiquetado_externo"
NO_CLASE = ["Dudoso", "No contiene uvas", "Calidad insuficiente"]


def _preds(clave, escenario):
    p = pd.read_csv(C.carpeta(4) / f"predicciones_externas_{clave}.csv")
    p = p[p.escenario_ambiental == escenario] if clave == "multimodal" else p
    return p.set_index("image_id")


def _bloque(d, P, unidad):
    y = d.etiqueta.map(C.CLASES.index).to_numpy()
    out = {"n_fotos": int(len(d)), "n_racimos": int(d[unidad].nunique())}
    if len(d) == 0:
        return out
    m = metricas(y, P) if len(np.unique(y)) > 1 else {"accuracy": float((P.argmax(1) == y).mean())}
    out.update(m)
    conf = P.max(1); pred = P.argmax(1)
    out["errores_conf_mayor_0_9"] = d.assign(pred=[C.CLASES[k] for k in pred], conf=conf)[
        (pred != y) & (conf > .9)][["etiqueta", "pred", "conf"]].reset_index().to_dict(orient="records")
    # por racimo: probabilidad media de sus fotos, etiqueta mayoritaria
    g = pd.DataFrame(P, columns=C.CLASES, index=d.index).assign(u=d[unidad].values, y=y).groupby("u")
    Pr = g[C.CLASES].mean().to_numpy(); yr = g.y.agg(lambda s: s.mode().iloc[0]).to_numpy()
    out["por_racimo"] = {"n": int(len(yr)), "accuracy": float((Pr.argmax(1) == yr).mean()),
                         "f1_macro": float(skm.f1_score(yr, Pr.argmax(1), labels=[0, 1, 2], average="macro", zero_division=0)),
                         "balanced_accuracy": float(skm.balanced_accuracy_score(yr, Pr.argmax(1)))}
    # IC 95 % remuestreando racimos
    rng = np.random.default_rng(0); us = d[unidad].to_numpy(); uu = np.unique(us)
    idx = {u: np.where(us == u)[0] for u in uu}; f1s = []
    for _ in range(2000):
        s = np.concatenate([idx[u] for u in rng.choice(uu, len(uu))])
        f1s.append(skm.f1_score(y[s], P[s].argmax(1), labels=[0, 1, 2], average="macro", zero_division=0))
    out["f1_macro_ic95_bootstrap_por_racimo"] = [float(np.percentile(f1s, 2.5)), float(np.percentile(f1s, 97.5))]
    return out


def evaluar_etiquetadas(solo_verificadas: bool = True, guardar: bool = True, ruta_csv=None):
    et = pd.read_csv(ruta_csv or DIR / "etiquetas_externas.csv", dtype=str, keep_default_na=False)
    amp = pd.read_csv(DIR / "manifiesto_externo_ampliado.csv").set_index("image_id")
    et = et[et.etiqueta != ""].copy()
    estados = ["verificada_QC"] if solo_verificadas else ["verificada_QC", "provisional"]
    et = et[et.estado_etiqueta.isin(estados)]
    res = {"criterio_etiquetas": estados, "excluidas_no_clase": et[et.etiqueta.isin(NO_CLASE)].etiqueta.value_counts().to_dict()}
    et["unidad_racimo"] = np.where(et.bunch_id != "", et.bunch_id, "prov_" + et.grupo_racimo_provisional)
    et["dispositivo"] = et.image_id.map(amp.dispositivo)
    et["ancho_alto"] = et.image_id.map(lambda i: f"{amp.ancho.get(i)}x{amp.alto.get(i)}")
    et["ambiente_real"] = et.image_id.map(amp.estado_ambiental).astype(str).str.startswith("real_sincronizada")
    ev = et[et.etiqueta.isin(C.CLASES)].set_index("image_id")
    # entradas sin uvas: confianza del modelo (no Accuracy)
    sin = et[et.etiqueta == "No contiene uvas"].image_id
    pvis = _preds("visual", None)
    res["sin_uvas_confianza_visual"] = {"n": int(len(sin)), "conf_media": float(pvis.loc[pvis.index.intersection(sin), "confianza"].mean()) if len(sin) else None}
    comb = {("visual", "solo_imagen"): pvis,
            ("multimodal", "IMPUTADA_media_train"): _preds("multimodal", "IMPUTADA_media_train")}
    try:
        comb[("multimodal", "REAL_medicion_sincronizada")] = _preds("multimodal", "REAL_medicion_sincronizada")
    except Exception:
        pass
    filas_cm = {}
    for grupo in ("B", "C"):
        dg = ev[ev.grupo == grupo]
        res[grupo] = {"n_etiquetadas": int(len(dg)), "con_ambiente_real": int(dg.ambiente_real.sum())}
        for (clave, esc), p in comb.items():
            d = dg if esc != "REAL_medicion_sincronizada" else dg[dg.ambiente_real]
            d = d.loc[d.index.intersection(p.index)]
            if not len(d):
                res[grupo][f"{clave}|{esc}"] = {"n_fotos": 0}; continue
            P = p.loc[d.index, [f"p_{c}" for c in C.CLASES]].to_numpy()
            r = _bloque(d, P, "unidad_racimo")
            r["por_dispositivo"] = {k: float((P[(d.dispositivo == k).to_numpy()].argmax(1) ==
                                              d[d.dispositivo == k].etiqueta.map(C.CLASES.index)).mean())
                                    for k in d.dispositivo.unique()}
            r["por_iluminacion"] = {k or "sin_dato": float((P[(d.iluminacion == k).to_numpy()].argmax(1) ==
                                                            d[d.iluminacion == k].etiqueta.map(C.CLASES.index)).mean())
                                    for k in d.iluminacion.unique()}
            if esc.startswith("IMPUTADA"):
                r["advertencia"] = "T/H imputadas (media de entrenamiento): escenario hipotético, no validación multimodal real"
            res[grupo][f"{clave}|{esc}"] = r
            filas_cm[(grupo, clave, esc)] = (d.etiqueta.map(C.CLASES.index).to_numpy(), P.argmax(1))
        # comparación emparejada visual vs multimodal (imputado)
        a, b = comb[("visual", "solo_imagen")], comb[("multimodal", "IMPUTADA_media_train")]
        ids = dg.index.intersection(a.index).intersection(b.index)
        if len(ids):
            y = dg.loc[ids].etiqueta.map(C.CLASES.index).to_numpy()
            cv = a.loc[ids, [f"p_{c}" for c in C.CLASES]].to_numpy().argmax(1) == y
            cm = b.loc[ids, [f"p_{c}" for c in C.CLASES]].to_numpy().argmax(1) == y
            bb, cc = int((cv & ~cm).sum()), int((~cv & cm).sum())
            res[grupo]["visual_vs_multimodal_imputado"] = {
                "n": int(len(ids)), "solo_visual_acierta": bb, "solo_multimodal_acierta": cc,
                "ambos_fallan": int((~cv & ~cm).sum()),
                "mcnemar_exacto_p": float(binomtest(bb, bb + cc).pvalue) if bb + cc else 1.0,
                "nota": "fotos del mismo racimo no son independientes; el p-valor es optimista"}
    if guardar and filas_cm:
        plt = C.plt_tesis()
        fig, axs = plt.subplots(1, len(filas_cm), figsize=(4.6 * len(filas_cm), 4.2), squeeze=False)
        for ax, ((g, clave, esc), (y, pr)) in zip(axs[0], filas_cm.items()):
            skm.ConfusionMatrixDisplay(skm.confusion_matrix(y, pr, labels=[0, 1, 2]),
                                       display_labels=[C.ABREV[c] for c in C.CLASES]).plot(ax=ax, colorbar=False, cmap="Blues")
            ax.set_title(f"Grupo {g} · {C.NOMBRE[clave]}\n{esc}", fontsize=8)
        fig.suptitle("Fotos externas con etiqueta humana (" + ", ".join(estados) + ")")
        C.guardar_fig(fig, DIR / "evaluacion" / "matrices_confusion_externas.png")
        C.a_json(res, DIR / "evaluacion" / f"metricas_externas_{'verificadas' if solo_verificadas else 'incl_provisionales'}.json")
    return res
