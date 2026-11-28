"""Análisis sin TensorFlow a partir de las predicciones guardadas (reproducible y rápido)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn import metrics as skm

from uvas_ml.evaluacion import cobertura_riesgo, ece, metricas

from . import comun as C
from . import transformaciones as T

MOD = ("visual", "multimodal")
PCOLS = [f"p_{c}" for c in C.CLASES]


def _preds(clave, parte):
    d = pd.read_csv(C.carpeta(2) / f"predicciones_{parte}_{clave}.csv")
    return d, d[PCOLS].to_numpy()


def _f1(y, p):
    return skm.f1_score(y, p, labels=[0, 1, 2], average="macro", zero_division=0)


def _brier(y, P):
    return float(((P - np.eye(3)[y]) ** 2).sum(1).mean())


def _ll(y, P):
    P = np.clip(P, 1e-7, 1); P = P / P.sum(1, keepdims=True)
    return skm.log_loss(y, P, labels=[0, 1, 2])


def _boot(y, P, g, iters, seed=0, unidad="grupo"):
    rng = np.random.default_rng(seed)
    if unidad == "foto":
        g = np.arange(len(y))
    ug = np.unique(g); idx = {u: np.where(g == u)[0] for u in ug}
    r = {"f1_macro": [], "balanced_accuracy": [], "accuracy": []}
    for _ in range(iters):
        s = np.concatenate([idx[u] for u in rng.choice(ug, len(ug))])
        if len(np.unique(y[s])) < 3:
            continue
        pr = P[s].argmax(1)
        r["f1_macro"].append(_f1(y[s], pr)); r["balanced_accuracy"].append(skm.balanced_accuracy_score(y[s], pr))
        r["accuracy"].append((pr == y[s]).mean())
    return {"unidad": unidad, "n_unidades": int(len(ug)), "iteraciones_validas": len(r["f1_macro"]),
            **{f"{k}_ic95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v else None
               for k, v in r.items()}}


# ================================================================== 02 test diagnóstico
def test_diagnostico():
    out = C.carpeta(2)
    plt = C.plt_tesis()
    resumen, filas = {}, []
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, clave in zip(axs, MOD):
        resumen[clave] = {}
        for parte in ("validation", "test"):
            d, P = _preds(clave, parte)
            y, g = d.y.to_numpy(), d.grupo.to_numpy()
            m = metricas(y, P, bins=15)
            m["ic95_bootstrap_por_grupo"] = _boot(y, P, g, 2000)
            m["ic95_bootstrap_por_foto_ANTICONSERVADOR"] = _boot(y, P, g, 2000, unidad="foto")
            m["grupos"] = d.groupby(["grupo", "clase_real"]).size().reset_index(name="fotos").to_dict(orient="records")
            resumen[clave][parte] = m
            for k in ("accuracy", "balanced_accuracy", "f1_macro", "f1_weighted", "log_loss", "roc_auc_ovr_macro",
                      "cohen_kappa", "mcc", "brier_multiclase", "ece", "errores_confianza_mayor_0_9",
                      "alta_predicha_sano", "leve_predicha_sano", "sano_predicho_deterioro"):
                filas.append({"modelo": C.NOMBRE[clave], "conjunto": parte, "metrica": k, "valor": m.get(k)})
            for c in C.CLASES:
                for k in ("precision", "recall", "f1-score"):
                    filas.append({"modelo": C.NOMBRE[clave], "conjunto": parte, "metrica": f"{k}_{C.ABREV[c]}",
                                  "valor": m["por_clase"][c][k]})
            for c in C.CLASES:
                filas.append({"modelo": C.NOMBRE[clave], "conjunto": parte, "metrica": f"pr_auc_{C.ABREV[c]}",
                              "valor": m.get("pr_auc_por_clase", {}).get(c)})
            if parte == "test":
                d[d.y != d.pred].sort_values("confianza", ascending=False).to_csv(
                    out / f"errores_test_{clave}.csv", index=False, encoding="utf-8-sig")
                cm = np.array(m["matriz_confusion"])
                skm.ConfusionMatrixDisplay(cm, display_labels=[C.ABREV[c] for c in C.CLASES]).plot(
                    ax=ax, cmap="Blues", colorbar=False, values_format="d")
                ax.set_title(f"{C.NOMBRE[clave]}\nF1 macro={m['f1_macro']:.3f}  n={m['n']}")
                ax.set_xlabel("Clase predicha"); ax.set_ylabel("Clase real")
    fig.suptitle("TEST DIAGNÓSTICO INTRA-SESIÓN (no es test externo independiente)", fontsize=11)
    C.guardar_fig(fig, out / "matrices_confusion_test_diagnostico.png")
    tabla = pd.DataFrame(filas)
    piv = tabla.pivot_table(index="metrica", columns=["modelo", "conjunto"], values="valor", aggfunc="first")
    piv.to_csv(out / "comparacion_validacion_vs_test.csv", encoding="utf-8-sig")
    with pd.ExcelWriter(out / "test_diagnostico.xlsx") as xw:
        piv.to_excel(xw, sheet_name="val_vs_test")
        for clave in MOD:
            _preds(clave, "test")[0].to_excel(xw, sheet_name=f"pred_test_{clave}", index=False)
    C.a_json(resumen, out / "metricas_test_diagnostico.json")
    # figura validación vs test
    sel = ["accuracy", "balanced_accuracy", "f1_macro", "mcc", "roc_auc_ovr_macro"]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    w = .2; xs = np.arange(len(sel))
    for j, (clave, parte) in enumerate([(c, p) for c in MOD for p in ("validation", "test")]):
        v = [resumen[clave][parte][k] for k in sel]
        ax.bar(xs + (j - 1.5) * w, v, w, label=f"{C.NOMBRE[clave]} – {'validación' if parte == 'validation' else 'test diagnóstico'}",
               color=C.COLOR_MODELO[clave], alpha=.5 if parte == "validation" else .95)
    ax.set_xticks(xs); ax.set_xticklabels(sel); ax.set_ylim(.8, 1.005); ax.set_ylabel("Valor")
    ax.legend(fontsize=7, loc="lower right"); ax.set_title("Validación vs test diagnóstico intra-sesión")
    C.guardar_fig(fig, out / "validacion_vs_test.png")
    return resumen


# ================================================================== 10 calibración
def calibracion():
    out = C.carpeta(10)
    plt = C.plt_tesis()
    res = {}
    fig, axs = plt.subplots(2, 3, figsize=(14, 8.4))
    for r, parte in enumerate(("validation", "test")):
        ax_rel, ax_hist, ax_cr = axs[r]
        ax_rel.plot([0, 1], [0, 1], "k--", lw=.8, label="calibración perfecta")
        for clave in MOD:
            d, P = _preds(clave, parte); y = d.y.to_numpy()
            conf, pred = P.max(1), P.argmax(1)
            b = np.linspace(0, 1, 11); mid, acc, cnt = [], [], []
            for a, z in zip(b[:-1], b[1:]):
                m = (conf > a) & (conf <= z)
                if m.sum():
                    mid.append(conf[m].mean()); acc.append((pred[m] == y[m]).mean()); cnt.append(m.sum())
            ax_rel.plot(mid, acc, "o-", color=C.COLOR_MODELO[clave], label=C.NOMBRE[clave])
            ax_hist.hist(conf[pred == y], bins=20, range=(.3, 1), alpha=.45, color=C.COLOR_MODELO[clave],
                         label=f"{C.NOMBRE[clave]} aciertos")
            ax_hist.hist(conf[pred != y], bins=20, range=(.3, 1), histtype="step", lw=2, color=C.COLOR_MODELO[clave],
                         label=f"{C.NOMBRE[clave]} errores")
            cr = cobertura_riesgo(y, P)
            ax_cr.plot(cr.cobertura, cr.error_aceptadas, "-", color=C.COLOR_MODELO[clave], label=C.NOMBRE[clave])
            res.setdefault(clave, {})[parte] = {
                "ece_15": ece(y, P, 15), "ece_10": ece(y, P, 10), "brier": _brier(y, P), "log_loss": _ll(y, P),
                "confianza_media_aciertos": float(conf[pred == y].mean()),
                "confianza_media_errores": float(conf[pred != y].mean()) if (pred != y).any() else None,
                "accuracy": float((pred == y).mean()), "confianza_media": float(conf.mean()),
                "errores_conf_mayor_0_9": d[(pred != y) & (conf > .9)][["image_id", "clase_real", "clase_predicha", "confianza"]].to_dict(orient="records")}
            cr.to_csv(out / f"cobertura_riesgo_{clave}_{parte}.csv", index=False, encoding="utf-8-sig")
        nom = "validación" if parte == "validation" else "test diagnóstico"
        ax_rel.set(xlabel="Confianza media (máx. softmax)", ylabel="Exactitud observada", title=f"Confiabilidad – {nom}")
        ax_hist.set(xlabel="Confianza (máx. softmax)", ylabel="Fotos", title=f"Confianza en aciertos y errores – {nom}")
        ax_cr.set(xlabel="Cobertura (fracción aceptada)", ylabel="Error entre aceptadas", title=f"Cobertura vs riesgo – {nom}")
        for a in (ax_rel, ax_hist, ax_cr):
            a.legend(fontsize=7)
    fig.suptitle("Calibración de MobileNetV2 (la confianza softmax NO es probabilidad de pudrición futura)")
    C.guardar_fig(fig, out / "calibracion_validacion_test.png")
    # umbral provisional: SOLO validación -> menor umbral que rechaza todos los errores de validación
    umb = {}
    for clave in MOD:
        d, P = _preds(clave, "validation"); y = d.y.to_numpy(); conf, pred = P.max(1), P.argmax(1)
        u = float(conf[pred != y].max()) + 1e-6 if (pred != y).any() else float(conf.min())
        dt, Pt = _preds(clave, "test"); ct = Pt.max(1)
        umb[clave] = {"umbral_confianza_provisional": u, "obtenido_de": "validación (mayor confianza entre errores)",
                      "cobertura_validacion": float((conf >= u).mean()),
                      "INFORMATIVO_cobertura_test": float((ct >= u).mean()),
                      "INFORMATIVO_error_aceptadas_test": float((Pt.argmax(1)[ct >= u] != dt.y.to_numpy()[ct >= u]).mean()) if (ct >= u).any() else None,
                      "advertencia": "Provisional: derivado de 121 fotos intra-sesión; no vale para fotos externas."}
    C.a_json({"metricas": res, "umbral_provisional": umb}, out / "calibracion.json")
    return res, umb


# ================================================================== 11 comparación estadística
def comparacion_estadistica():
    out = C.carpeta(11)
    res = {}
    for parte in ("validation", "test"):
        dv, Pv = _preds("visual", parte); dm, Pm = _preds("multimodal", parte)
        assert (dv.image_id.values == dm.image_id.values).all()
        y, g = dv.y.to_numpy(), dv.grupo.to_numpy()
        cv, cm = Pv.argmax(1) == y, Pm.argmax(1) == y
        b, c = int((cv & ~cm).sum()), int((~cv & cm).sum())
        mc = binomtest(b, b + c, .5).pvalue if b + c else 1.0
        rng = np.random.default_rng(11)
        ug = np.unique(g); idx = {u: np.where(g == u)[0] for u in ug}
        dif = {"f1_macro": [], "accuracy": [], "log_loss": [], "brier": []}
        for _ in range(2000):
            s = np.concatenate([idx[u] for u in rng.choice(ug, len(ug))])
            if len(np.unique(y[s])) < 3:
                continue
            dif["f1_macro"].append(_f1(y[s], Pm[s].argmax(1)) - _f1(y[s], Pv[s].argmax(1)))
            dif["accuracy"].append(cm[s].mean() - cv[s].mean())
            dif["log_loss"].append(_ll(y[s], Pm[s]) - _ll(y[s], Pv[s]))
            dif["brier"].append(_brier(y[s], Pm[s]) - _brier(y[s], Pv[s]))
        res[parte] = {
            "n": int(len(y)), "n_grupos": int(len(ug)),
            "diferencias_multimodal_menos_visual": {
                "accuracy": float(cm.mean() - cv.mean()), "f1_macro": float(_f1(y, Pm.argmax(1)) - _f1(y, Pv.argmax(1))),
                "log_loss": float(_ll(y, Pm) - _ll(y, Pv)), "brier": float(_brier(y, Pm) - _brier(y, Pv))},
            "ic95_bootstrap_emparejado_por_grupo": {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
                                                   for k, v in dif.items()},
            "coincidencia_predicciones": float((Pv.argmax(1) == Pm.argmax(1)).mean()),
            "ambos_aciertan": int((cv & cm).sum()), "solo_visual_acierta": b, "solo_multimodal_acierta": c,
            "ambos_fallan": int((~cv & ~cm).sum()), "dif_media_abs_probabilidades": float(np.abs(Pv - Pm).mean()),
            "mcnemar_exacto_p": float(mc),
            "advertencia": ("McNemar supone fotos independientes; aquí son fotos consecutivas del mismo racimo "
                            "(cada 30 s), por lo que el p-valor es optimista. Son dos redes entrenadas por separado: "
                            "la diferencia no aísla el aporte de T/H (eso lo mide la ablación del 08).")}
        dv.assign(pred_visual=Pv.argmax(1), pred_multimodal=Pm.argmax(1),
                  conf_visual=Pv.max(1), conf_multimodal=Pm.max(1))[
            ["image_id", "clase_real", "grupo", "pred_visual", "pred_multimodal", "conf_visual", "conf_multimodal"]][
            Pv.argmax(1) != Pm.argmax(1)].to_csv(out / f"discrepancias_{parte}.csv", index=False, encoding="utf-8-sig")
    C.a_json(res, out / "comparacion_emparejada.json")
    return res


# ================================================================== 05 robustez
def robustez():
    out = C.carpeta(5)
    plt = C.plt_tesis()
    filas = []
    for clave in MOD:
        z = np.load(out / f"probabilidades_robustez_{clave}.npz", allow_pickle=True)
        y = z["y"]; P0 = z["original"]; f0 = _f1(y, P0.argmax(1))
        for nombre, (f, niveles, mod, ident, eje) in T.CATALOGO.items():
            for nv in niveles:
                P = z[f"{nombre}__{nv}"]
                filas.append({"modelo": clave, "transformacion": nombre, "nivel": nv,
                              "tipo": "moderado" if nv in mod else "extremo",
                              "accuracy": (P.argmax(1) == y).mean(), "f1_macro": _f1(y, P.argmax(1)),
                              "caida_f1": f0 - _f1(y, P.argmax(1)),
                              "estables_pct": 100 * (P.argmax(1) == P0.argmax(1)).mean(),
                              "cambio_conf_medio": float(np.abs(P.max(1) - P0.max(1)).mean()),
                              "dif_prob_L1_media": float(np.abs(P - P0).sum(1).mean()),
                              "frac_pred_Alta": (P.argmax(1) == 0).mean(), "frac_pred_Leve": (P.argmax(1) == 1).mean(),
                              "frac_pred_Sano": (P.argmax(1) == 2).mean(), "f1_original": f0})
    df = pd.DataFrame(filas)
    df.to_csv(out / "robustez_metricas.csv", index=False, encoding="utf-8-sig")
    resumen = df.groupby(["modelo", "tipo"]).agg(f1_medio=("f1_macro", "mean"), estables_pct=("estables_pct", "mean"),
                                                 caida_f1_media=("caida_f1", "mean")).reset_index()
    resumen.to_csv(out / "robustez_resumen.csv", index=False, encoding="utf-8-sig")
    por_t = df[df.tipo == "moderado"].pivot_table(index="transformacion", columns="modelo", values="estables_pct")
    por_t.to_csv(out / "estabilidad_moderada_por_transformacion.csv", encoding="utf-8-sig")
    fig, axs = plt.subplots(4, 4, figsize=(16, 15)); axs = axs.ravel(); fig.subplots_adjust(hspace=.5, wspace=.3)
    for ax, (nombre, (f, niveles, mod, ident, eje)) in zip(axs, T.CATALOGO.items()):
        for clave in MOD:
            s = df[(df.modelo == clave) & (df.transformacion == nombre)]
            xs = list(s.nivel) + [ident]; ys = list(s.f1_macro) + [s.f1_original.iloc[0]]
            o = np.argsort(xs)
            ax.plot(np.array(xs)[o], np.array(ys)[o], "o-", color=C.COLOR_MODELO[clave], label=C.NOMBRE[clave])
        ax.axvline(ident, color="gray", ls=":", lw=.8)
        ax.set_title(nombre); ax.set_xlabel(eje, fontsize=8); ax.set_ylabel("F1 macro"); ax.set_ylim(0, 1.02)
    for ax in axs[len(T.CATALOGO):]:
        ax.axis("off")
    axs[0].legend(fontsize=7)
    fig.suptitle("Degradación del F1 macro frente a la intensidad de cada transformación (144 fotos de test diagnóstico;\n"
                 "las variantes no son muestras nuevas; línea punteada = foto original)")
    C.guardar_fig(fig, out / "degradacion_f1_por_transformacion.png")
    fig, axs = plt.subplots(4, 4, figsize=(16, 15)); axs = axs.ravel(); fig.subplots_adjust(hspace=.5, wspace=.3)
    for ax, (nombre, (f, niveles, mod, ident, eje)) in zip(axs, T.CATALOGO.items()):
        for clave in MOD:
            s = df[(df.modelo == clave) & (df.transformacion == nombre)].sort_values("nivel")
            ax.plot(s.nivel, s.estables_pct, "o-", color=C.COLOR_MODELO[clave], label=C.NOMBRE[clave])
        ax.set_title(nombre); ax.set_xlabel(eje, fontsize=8); ax.set_ylabel("% predicciones estables"); ax.set_ylim(0, 102)
    for ax in axs[len(T.CATALOGO):]:
        ax.axis("off")
    axs[0].legend(fontsize=7)
    fig.suptitle("Estabilidad de la clase predicha respecto a la foto original")
    C.guardar_fig(fig, out / "estabilidad_por_transformacion.png")
    return resumen, por_t


# ================================================================== 06 fondo
def fondo():
    out = C.carpeta(6)
    plt = C.plt_tesis()
    filas = []
    for clave in MOD:
        d = pd.read_csv(out / f"predicciones_fondo_{clave}.csv")
        d = d[d.estado_mascara == "ok"]
        for (var, obj), s in d.groupby(["variante", d.clase_objetivo.fillna("-")]):
            fila = {"modelo": clave, "variante": var, "n": len(s),
                    "pred_igual_clase_real_pct": 100 * (s.clase_predicha == s.clase_real).mean(),
                    "confianza_media": s.confianza.mean(), "conf_mayor_0_9_pct": 100 * (s.confianza > .9).mean()}
            if obj != "-":
                fila["pred_igual_clase_donante_pct"] = 100 * (s.clase_predicha == s.clase_objetivo).mean()
            filas.append(fila)
    df = pd.DataFrame(filas)
    agg = df.groupby(["modelo", "variante"]).apply(
        lambda s: pd.Series({"n": s.n.sum(),
                             "pred_igual_clase_real_pct": np.average(s.pred_igual_clase_real_pct, weights=s.n),
                             "pred_igual_clase_donante_pct": np.average(s.pred_igual_clase_donante_pct.fillna(0), weights=s.n)
                             if s.pred_igual_clase_donante_pct.notna().any() else np.nan,
                             "confianza_media": np.average(s.confianza_media, weights=s.n),
                             "conf_mayor_0_9_pct": np.average(s.conf_mayor_0_9_pct, weights=s.n)}),
        include_groups=False).reset_index()
    agg.to_csv(out / "resumen_dependencia_fondo.csv", index=False, encoding="utf-8-sig")
    orden = ["original", "racimo_fondo_neutro", "racimo_mitad_izq_oculta", "racimo_mitad_sup_oculta",
             "fondo_de", "iluminacion_de", "solo_fondo_racimo_gris", "solo_fondo_inpainting"]
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.8))
    for ax, col, tit in zip(axs, ["pred_igual_clase_real_pct", "pred_igual_clase_donante_pct"],
                            ["% clasificado como la clase REAL del racimo", "% clasificado como la clase del fondo/iluminación DONANTE"]):
        w = .38
        for j, clave in enumerate(MOD):
            s = agg[agg.modelo == clave].set_index("variante").reindex(orden)
            ax.bar(np.arange(len(orden)) + (j - .5) * w, s[col], w, color=C.COLOR_MODELO[clave], label=C.NOMBRE[clave])
        ax.set_xticks(range(len(orden))); ax.set_xticklabels(orden, rotation=35, ha="right", fontsize=8)
        ax.set_ylim(0, 105); ax.set_ylabel("%"); ax.set_title(tit, fontsize=10); ax.legend(fontsize=7)
    fig.suptitle("Dependencia del fondo y la iluminación (fotos de test con máscara GrabCut válida)")
    C.guardar_fig(fig, out / "dependencia_fondo_iluminacion.png")
    return agg


# ================================================================== 07 Grad-CAM cuantitativo
def gradcam():
    out = C.carpeta(7)
    plt = C.plt_tesis()
    d = pd.concat([pd.read_csv(out / f"gradcam_oclusion_cuantitativo_{c}.csv").assign(modelo=c) for c in MOD])
    q = pd.read_csv(C.carpeta(6) / "calidad_mascaras.csv").set_index("image_id")
    d = d[d.image_id.map(q.estado) == "ok"]
    res = d.groupby(["modelo", "clase_real"])[["area_racimo_frac", "gradcam_en_racimo_frac", "oclusion_en_racimo_frac",
                                                "razon_concentracion_gradcam", "razon_concentracion_oclusion",
                                                "spearman_gradcam_oclusion"]].median().reset_index()
    res.to_csv(out / "resumen_gradcam_oclusion.csv", index=False, encoding="utf-8-sig")
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.4))
    for ax, col, tit in zip(axs, ["gradcam_en_racimo_frac", "oclusion_en_racimo_frac"], ["Grad-CAM", "Oclusión"]):
        datos, etiq = [], []
        for clave in MOD:
            for c in C.CLASES:
                datos.append(d[(d.modelo == clave) & (d.clase_real == c)][col]); etiq.append(f"{clave[:3]}-{C.ABREV[c]}")
        ax.boxplot(datos, tick_labels=etiq)
        ax.plot(range(1, 7), [d[(d.modelo == k) & (d.clase_real == c)].area_racimo_frac.median() for k in MOD for c in C.CLASES],
                "k_", ms=25, label="área del racimo (azar)")
        ax.set_ylabel("Fracción de la evidencia dentro del racimo"); ax.set_title(tit); ax.legend(fontsize=7)
        ax.tick_params(axis="x", rotation=30)
    fig.suptitle("¿La evidencia del modelo cae sobre el racimo? (raya negra = esperado si fuera al azar)")
    C.guardar_fig(fig, out / "evidencia_dentro_del_racimo.png")
    return res


# ================================================================== 08 ablación ambiental
def ablacion():
    out = C.carpeta(8)
    plt = C.plt_tesis()
    filas, res = [], {}
    for parte in ("validation", "test"):
        z = np.load(out / f"escenarios_{parte}.npz", allow_pickle=True)
        y = z["y"]; PA = z["A_real"][0]; fA = _f1(y, PA.argmax(1))
        for esc in ("A_real", "B_permutacion_TH", "C_media_TH", "D_permutacion_T", "E_permutacion_H", "F_T_media", "G_H_media"):
            arr = z[esc]
            f1s = [_f1(y, P.argmax(1)) for P in arr]
            cambios = [(P.argmax(1) != PA.argmax(1)).mean() for P in arr]
            difp = [np.abs(P - PA).max(1).mean() for P in arr]
            filas.append({"conjunto": parte, "escenario": esc, "repeticiones": len(arr),
                          "f1_media": np.mean(f1s), "f1_min": np.min(f1s), "f1_max": np.max(f1s),
                          "delta_f1_vs_real": np.mean(f1s) - fA,
                          "frac_semillas_caida_f1_mayor_0_02": float(np.mean(np.array(f1s) <= fA - .02)),
                          "cambio_clase_pct_medio": 100 * np.mean(cambios), "cambio_clase_pct_max": 100 * np.max(cambios),
                          "dif_max_prob_media": np.mean(difp),
                          "logloss_media": np.mean([_ll(y, P) for P in arr])})
        for nombre in ("H_barrido_en_rango", "I_barrido_fuera_rango_estres"):
            g = np.load(out / f"{nombre}_{parte}.npz")
            Pg = g["P"]  # (nT, nH, N, 3)
            rango = Pg.max((0, 1)) - Pg.min((0, 1))  # por foto y clase
            cls = Pg.argmax(-1)
            res[f"{nombre}_{parte}"] = {
                "T": [float(g["T"][0]), float(g["T"][-1])], "H": [float(g["H"][0]), float(g["H"][-1])],
                "rango_prob_mediana_por_clase": dict(zip(C.CLASES, np.median(rango, 0).tolist())),
                "rango_prob_max_por_clase": dict(zip(C.CLASES, rango.max(0).tolist())),
                "fotos_que_cambian_de_clase_en_el_barrido_pct": float(100 * (cls.min((0, 1)) != cls.max((0, 1))).mean()),
                "f1_min_en_barrido": float(min(_f1(y, cls[a, b]) for a in range(cls.shape[0]) for b in range(cls.shape[1]))),
                "f1_max_en_barrido": float(max(_f1(y, cls[a, b]) for a in range(cls.shape[0]) for b in range(cls.shape[1])))}
            if parte == "test":
                fig, axs = plt.subplots(1, 3, figsize=(17, 4.6)); fig.subplots_adjust(wspace=.45)
                for k, ax in enumerate(axs):
                    im = ax.imshow(Pg[..., k].mean(2).T, origin="lower", aspect="auto", cmap="viridis", vmin=0, vmax=1,
                                   extent=[g["T"][0], g["T"][-1], g["H"][0], g["H"][-1]])
                    ax.set(xlabel="Temperatura (°C)", ylabel="Humedad relativa (%)",
                           title=f"p media({C.CLASES[k]})")
                    fig.colorbar(im, ax=ax, fraction=.046)
                    if nombre.startswith("I"):
                        r = C.leer_json(out / "configuracion_ablacion.json")["rango_train"]
                        ax.add_patch(plt.Rectangle((r["temperature_c"][0], r["humidity_pct"][0]),
                                                   np.ptp(r["temperature_c"]), np.ptp(r["humidity_pct"]),
                                                   fill=False, ec="w", lw=1.5, ls="--"))
                tit = ("dentro del rango de entrenamiento" if nombre.startswith("H")
                       else "FUERA del rango (prueba de estrés; recuadro = rango de entrenamiento)")
                fig.suptitle(f"Sensibilidad de MobileNetV2 multimodal a T/H con las MISMAS 144 fotos de test — {tit}\n"
                             "(no es una relación causal ni un pronóstico de riesgo)", y=1.08)
                C.guardar_fig(fig, out / f"mapa_sensibilidad_{nombre}.png")
    tabla = pd.DataFrame(filas)
    tabla.to_csv(out / "ablacion_ambiental.csv", index=False, encoding="utf-8-sig")
    C.a_json(res, out / "barridos_ambientales.json")
    fig, ax = plt.subplots(figsize=(10, 4))
    for j, parte in enumerate(("validation", "test")):
        s = tabla[tabla.conjunto == parte]
        ax.bar(np.arange(len(s)) + (j - .5) * .38, s.f1_media, .38,
               yerr=[s.f1_media - s.f1_min, s.f1_max - s.f1_media], capsize=3,
               label="validación" if parte == "validation" else "test diagnóstico")
    ax.set_xticks(range(len(s))); ax.set_xticklabels(s.escenario, rotation=25, ha="right")
    ax.set_ylim(.8, 1.0); ax.set_ylabel("F1 macro (media; barras = mín–máx en 30 semillas)")
    ax.legend(); ax.set_title("Ablación ambiental sobre el MISMO modelo multimodal congelado")
    C.guardar_fig(fig, out / "ablacion_ambiental_f1.png")
    return tabla, res


# ================================================================== 09 fuera de distribución
def ood():
    out = C.carpeta(9)
    plt = C.plt_tesis()
    res = {}
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, clave in zip(axs, MOD):
        d = pd.read_csv(out / f"ood_{clave}.csv")
        dv, Pv = _preds(clave, "validation")
        cv = Pv.max(1); ev = C.entropia(Pv)
        u_conf = float(np.percentile(cv, 5)); u_ent = float(np.percentile(ev, 95))
        res[clave] = {"n_entradas_invalidas": len(d), "confianza_max_media": d.confianza_max.mean(),
                      "conf_mayor_0_9_pct": 100 * (d.confianza_max > .9).mean(),
                      "entropia_media": d.entropia.mean(), "clases_asignadas": d.clase_asignada.value_counts().to_dict(),
                      "propuesta_rechazo": {
                          "umbral_conf_p5_validacion": u_conf, "umbral_entropia_p95_validacion": u_ent,
                          "ood_rechazadas_por_confianza_pct": 100 * (d.confianza_max < u_conf).mean(),
                          "ood_rechazadas_por_entropia_pct": 100 * (d.entropia > u_ent).mean(),
                          "validacion_rechazada_pct": 5.0,
                          "nota": "Umbrales derivados SOLO de validación; no se incorporan a producción."},
                      "por_familia": d.groupby("familia").agg(conf=("confianza_max", "mean"), n=("entrada", "size")).round(3).reset_index().to_dict(orient="records")}
        ax.hist(cv, bins=20, range=(.3, 1), alpha=.5, label="validación (racimos)", density=True)
        ax.hist(d.confianza_max, bins=20, range=(.3, 1), alpha=.6, label="entradas sin racimo", density=True)
        ax.axvline(u_conf, color="k", ls="--", lw=.8, label="p5 validación")
        ax.set(xlabel="Confianza máxima softmax", ylabel="Densidad", title=C.NOMBRE[clave]); ax.legend(fontsize=7)
    fig.suptitle("Confianza ante entradas inválidas frente a fotos válidas de validación")
    C.guardar_fig(fig, out / "confianza_ood_vs_validacion.png")
    C.a_json(res, out / "resumen_ood.json")
    return res


# ================================================================== 04 externas
def externas():
    out = C.carpeta(4)
    res = {}
    plt = C.plt_tesis()
    tablas = {}
    for clave in MOD:
        f = out / f"predicciones_externas_{clave}.csv"
        if f.exists():
            tablas[clave] = pd.read_csv(f)
    if not tablas:
        return {}
    man = pd.read_csv(C.carpeta(3) / "manifiesto_externo.csv").set_index("image_id")
    for clave, d in tablas.items():
        d = d[d.image_id.map(man.duplicado_externo_de).isna()]
        if clave == "multimodal":
            d = d[d.escenario_ambiental == "IMPUTADA_media_train"]
        res[clave] = {g: {"n": len(s), "clases_predichas": s.clase_predicha.value_counts().to_dict(),
                          "confianza_media": s.confianza.mean(), "conf_mayor_0_9_pct": 100 * (s.confianza > .9).mean(),
                          "con_etiqueta_verificada": int(s.clase_real.notna().sum())}
                      for g, s in d.groupby("grupo_independencia")}
    if len(tablas) == 2:
        v = tablas["visual"].set_index("image_id")
        m = tablas["multimodal"]
        for esc, s in m.groupby("escenario_ambiental"):
            s = s.set_index("image_id")
            comun = s.index.intersection(v.index)
            res.setdefault("acuerdo_visual_multimodal", {})[esc] = float(
                (v.loc[comun, "clase_predicha"] == s.loc[comun, "clase_predicha"]).mean())
        mm = m.pivot_table(index="image_id", columns="escenario_ambiental", values="clase_predicha", aggfunc="first")
        res["multimodal_cambia_clase_entre_escenarios_hipoteticos_pct"] = float(100 * (mm.nunique(1) > 1).mean())
    fig, axs = plt.subplots(1, len(tablas), figsize=(6 * len(tablas), 4))
    for ax, (clave, d) in zip(np.atleast_1d(axs), tablas.items()):
        if clave == "multimodal":
            d = d[d.escenario_ambiental == "IMPUTADA_media_train"]
        ct = pd.crosstab(d.grupo_independencia, d.clase_predicha)
        ct.plot(kind="bar", stacked=True, ax=ax, color=["#b2182b", "#ef8a62", "#1a9850"][:ct.shape[1]])
        ax.set(title=C.NOMBRE[clave] + (" (T/H IMPUTADAS = media train)" if clave == "multimodal" else ""),
               ylabel="Fotos", xlabel="Grupo de independencia"); ax.tick_params(axis="x", rotation=15)
    fig.suptitle("Clases asignadas a fotos externas SIN etiqueta verificada (no se calcula exactitud)")
    C.guardar_fig(fig, out / "predicciones_externas_por_grupo.png")
    C.a_json(res, out / "resumen_externas.json")
    return res


# ================================================================== 12 rendimiento
def rendimiento():
    out = C.carpeta(12)
    filas = []
    plt = C.plt_tesis()
    fig, ax = plt.subplots(figsize=(7, 4))
    for f in sorted(out.glob("rendimiento_*.json")):
        r = C.leer_json(f)
        filas.append({"modelo": r["modelo"], "dispositivo": r["dispositivo"], "tamano_mb": r["tamano_mb"],
                      "parametros": r["parametros"], "carga_s": r["tiempo_carga_s"],
                      "preproc_mediana_ms": r["latencia_preprocesamiento"]["mediana_ms"],
                      "inferencia_mediana_ms": r["latencia_inferencia"]["mediana_ms"],
                      "inferencia_p95_ms": r["latencia_inferencia"]["p95_ms"],
                      "inferencia_tf_function_mediana_ms": r.get("latencia_inferencia_tf_function", {}).get("mediana_ms"),
                      "inferencia_tf_function_p95_ms": r.get("latencia_inferencia_tf_function", {}).get("p95_ms"),
                      "carga_cpu_ajena_pct": r.get("carga_cpu_concurrente_pct"),
                      "total_mediana_ms": r["latencia_total"]["mediana_ms"],
                      "total_p95_ms": r["latencia_total"]["p95_ms"],
                      "ram_tras_carga_mb": r["ram_proceso_mb"]["tras_carga"],
                      "ram_final_mb": r["ram_proceso_mb"]["durante_200_inferencias"][-1],
                      "deriva_ram_mb_por_10": r["ram_proceso_mb"]["pendiente_mb_por_10_inferencias"],
                      "vram_pico_mb": r["vram_tf_mb"]["pico"]})
        ax.plot(np.arange(len(r["ram_proceso_mb"]["durante_200_inferencias"])) * 10,
                r["ram_proceso_mb"]["durante_200_inferencias"], "o-", label=f"{r['modelo']} ({r['dispositivo']})")
    ax.set(xlabel="Inferencias consecutivas", ylabel="RAM del proceso (MB)", title="Memoria durante 200 inferencias")
    ax.legend(fontsize=7)
    C.guardar_fig(fig, out / "memoria_inferencias_consecutivas.png")
    t = pd.DataFrame(filas)
    t.to_csv(out / "rendimiento.csv", index=False, encoding="utf-8-sig")
    return t
