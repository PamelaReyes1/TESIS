"""Métricas, calibración, intervalos por grupos, figuras y comparación de ejecuciones."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn import metrics as skm

from .config import CLASES, Config

ETIQ = list(range(len(CLASES)))


def ece(y, P, bins=15) -> float:
    conf, pred = P.max(1), P.argmax(1)
    bordes = np.linspace(0, 1, bins + 1)
    total = 0.0
    for a, b in zip(bordes[:-1], bordes[1:]):
        m = (conf > a) & (conf <= b)
        if m.any():
            total += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(total)


def metricas(y, P, bins=15) -> dict:
    y = np.asarray(y); P = np.asarray(P, dtype=np.float64)
    P = np.clip(P, 1e-7, 1); P = P / P.sum(1, keepdims=True)
    pred = P.argmax(1)
    Y = np.eye(len(CLASES))[y]
    rep = skm.classification_report(y, pred, labels=ETIQ, target_names=CLASES, output_dict=True, zero_division=0)
    d = {
        "n": int(len(y)),
        "soporte_por_clase": {c: int((y == i).sum()) for i, c in enumerate(CLASES)},
        "accuracy": skm.accuracy_score(y, pred),
        "balanced_accuracy": skm.balanced_accuracy_score(y, pred),
        "precision_macro": skm.precision_score(y, pred, labels=ETIQ, average="macro", zero_division=0),
        "recall_macro": skm.recall_score(y, pred, labels=ETIQ, average="macro", zero_division=0),
        "f1_macro": skm.f1_score(y, pred, labels=ETIQ, average="macro", zero_division=0),
        "f1_weighted": skm.f1_score(y, pred, labels=ETIQ, average="weighted", zero_division=0),
        "log_loss": skm.log_loss(y, P, labels=ETIQ),
        "cohen_kappa": skm.cohen_kappa_score(y, pred, labels=ETIQ),
        "mcc": skm.matthews_corrcoef(y, pred),
        "brier_multiclase": float(((P - Y) ** 2).sum(1).mean()),
        "ece": ece(y, P, bins),
        "por_clase": {c: {k: rep[c][k] for k in ("precision", "recall", "f1-score")} for c in CLASES},
        "matriz_confusion": skm.confusion_matrix(y, pred, labels=ETIQ).tolist(),
        # Errores graves para control de calidad.
        "alta_predicha_sano": int(((y == 0) & (pred == 2)).sum()),
        "leve_predicha_sano": int(((y == 1) & (pred == 2)).sum()),
        "sano_predicho_deterioro": int(((y == 2) & (pred != 2)).sum()),
        "errores_confianza_mayor_0_9": int(((pred != y) & (P.max(1) > .9)).sum()),
    }
    if len(np.unique(y)) == len(CLASES):
        d["roc_auc_ovr_macro"] = skm.roc_auc_score(y, P, multi_class="ovr", average="macro", labels=ETIQ)
        d["pr_auc_por_clase"] = {c: skm.average_precision_score(Y[:, i], P[:, i]) for i, c in enumerate(CLASES)}
    return {k: (float(v) if isinstance(v, (np.floating,)) else v) for k, v in d.items()}


def bootstrap_grupos(y, P, grupos, iters=1000, seed=0) -> dict:
    """IC 95 % remuestreando GRUPOS (bloques/sesiones), no fotos individuales."""
    rng = np.random.default_rng(seed)
    grupos = np.asarray(grupos); ug = np.unique(grupos)
    idx = {g: np.where(grupos == g)[0] for g in ug}
    f1s, bas = [], []
    for _ in range(iters):
        sel = np.concatenate([idx[g] for g in rng.choice(ug, len(ug), replace=True)])
        if len(np.unique(y[sel])) < len(CLASES):
            continue
        pr = P[sel].argmax(1)
        f1s.append(skm.f1_score(y[sel], pr, labels=ETIQ, average="macro", zero_division=0))
        bas.append(skm.balanced_accuracy_score(y[sel], pr))
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v else None
    return {"n_grupos": int(len(ug)), "iteraciones_validas": len(f1s),
            "f1_macro_ic95": q(f1s), "balanced_accuracy_ic95": q(bas)}


def cobertura_riesgo(y, P) -> pd.DataFrame:
    conf, pred = P.max(1), P.argmax(1)
    filas = []
    for u in np.linspace(0.34, 0.99, 40):
        m = conf >= u
        filas.append({"umbral": u, "cobertura": m.mean(),
                      "error_aceptadas": float((pred[m] != y[m]).mean()) if m.any() else np.nan})
    return pd.DataFrame(filas)


def figuras_evaluacion(y, P, carpeta: Path, titulo: str) -> None:
    carpeta.mkdir(parents=True, exist_ok=True)
    pred = P.argmax(1)
    cm = skm.confusion_matrix(y, pred, labels=ETIQ)
    for norm, nombre in [(None, "absoluta"), ("true", "normalizada")]:
        fig, ax = plt.subplots(figsize=(6, 5))
        skm.ConfusionMatrixDisplay(skm.confusion_matrix(y, pred, labels=ETIQ, normalize=norm),
                                   display_labels=CLASES).plot(ax=ax, cmap="Blues", colorbar=False,
                                                               values_format="d" if norm is None else ".2f")
        ax.set_title(f"{titulo}\nMatriz de confusión {nombre}"); ax.set_xlabel("Predicha"); ax.set_ylabel("Real")
        plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
        fig.tight_layout(); fig.savefig(carpeta / f"matriz_confusion_{nombre}.png", dpi=200); plt.close(fig)
    if len(np.unique(y)) == len(CLASES):
        fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
        for i, c in enumerate(CLASES):
            skm.RocCurveDisplay.from_predictions(y == i, P[:, i], name=c, ax=axs[0])
            skm.PrecisionRecallDisplay.from_predictions(y == i, P[:, i], name=c, ax=axs[1])
        axs[0].set_title("Curvas ROC (una contra el resto)"); axs[1].set_title("Curvas Precisión-Recall")
        fig.suptitle(titulo); fig.tight_layout(); fig.savefig(carpeta / "roc_pr.png", dpi=200); plt.close(fig)
    conf = P.max(1); bordes = np.linspace(0, 1, 11)
    acc, cm_ = [], []
    for a, b in zip(bordes[:-1], bordes[1:]):
        m = (conf > a) & (conf <= b)
        acc.append((pred[m] == y[m]).mean() if m.any() else np.nan); cm_.append(conf[m].mean() if m.any() else np.nan)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
    axs[0].plot([0, 1], [0, 1], "k--", lw=1); axs[0].plot(cm_, acc, "o-")
    axs[0].set_xlabel("Confianza media"); axs[0].set_ylabel("Exactitud observada")
    axs[0].set_title(f"Diagrama de calibración (ECE={ece(y, P):.3f})")
    cr = cobertura_riesgo(y, P)
    axs[1].plot(cr.cobertura, cr.error_aceptadas, "o-", ms=3)
    axs[1].set_xlabel("Cobertura (fracción aceptada)"); axs[1].set_ylabel("Error en aceptadas")
    axs[1].set_title("Cobertura frente a error (opción de rechazo)")
    fig.suptitle(titulo); fig.tight_layout(); fig.savefig(carpeta / "calibracion_cobertura.png", dpi=200); plt.close(fig)


def curvas_entrenamiento(historial: pd.DataFrame, carpeta: Path, titulo: str) -> None:
    fig, axs = plt.subplots(1, 3, figsize=(16, 4))
    for k, (a, b, t) in enumerate([("accuracy", "val_accuracy", "Exactitud"), ("loss", "val_loss", "Pérdida"),
                                   (None, "val_f1_macro", "F1 macro (validación)")]):
        if a:
            axs[k].plot(historial.epoca_global, historial[a], label="Entrenamiento")
        axs[k].plot(historial.epoca_global, historial[b], label="Validación")
        n1 = (historial.fase == "cabeza").sum()
        axs[k].axvline(n1 + .5, ls="--", c="gray", label="Inicio ajuste fino")
        axs[k].set_title(t); axs[k].set_xlabel("Época"); axs[k].legend()
    fig.suptitle(titulo); fig.tight_layout(); fig.savefig(carpeta / "curvas_entrenamiento.png", dpi=200); plt.close(fig)


# --------------------------------------------------------------------------
# Comparación de ejecuciones y regla de selección (definida ANTES de mirar test)
# --------------------------------------------------------------------------
REGLA_SELECCION = (
    "1) Mayor F1 macro de validación (media entre semillas). "
    "2) Si la diferencia es < 0,01: menor log loss de validación. "
    "3) Luego menor número de errores graves (Alta->Sano + Leve->Sano). "
    "4) Luego menor ECE y menor latencia. El test no interviene.")


def comparar_ejecuciones(cfg: Config) -> pd.DataFrame:
    filas = []
    for meta in sorted(cfg.dir_ejecuciones.rglob("resultado.json")):
        r = json.loads(meta.read_text(encoding="utf-8"))
        if str(r.get("serie", "")).startswith("PRUEBA_DE_HUMO"):
            continue
        v = r["validacion"]
        filas.append({"serie": r["serie"], "arquitectura": r["arquitectura"], "modalidad": r["modalidad"],
                      "semilla": r["semilla"], "fase": r.get("fase_seleccionada"),
                      "val_f1_macro": v["f1_macro"], "val_balanced_accuracy": v["balanced_accuracy"],
                      "val_log_loss": v["log_loss"], "val_ece": v["ece"],
                      "val_errores_graves": v["alta_predicha_sano"] + v["leve_predicha_sano"],
                      "tiempo_entrenamiento_s": r.get("tiempo_entrenamiento_s"),
                      "latencia_ms": r.get("latencia_ms_por_imagen"), "tamano_mb": r.get("tamano_mb"),
                      "parametros": r.get("parametros_totales"),
                      "parametros_entrenables": r.get("parametros_entrenables_fina"),
                      "estima_generalizacion": r.get("estima_generalizacion"),
                      "carpeta": str(meta.parent)})
    if not filas:
        raise FileNotFoundError("No hay ejecuciones con resultado.json")
    df = pd.DataFrame(filas)
    cfg.dir_comparacion.mkdir(parents=True, exist_ok=True)
    df.to_csv(cfg.dir_comparacion / "ejecuciones.csv", index=False, encoding="utf-8-sig")
    agg = (df.groupby(["serie", "arquitectura", "modalidad"])
           .agg(val_f1_macro=("val_f1_macro", "mean"), val_f1_sd=("val_f1_macro", "std"),
                val_log_loss=("val_log_loss", "mean"), val_ece=("val_ece", "mean"),
                val_errores_graves=("val_errores_graves", "mean"), latencia_ms=("latencia_ms", "mean"),
                tamano_mb=("tamano_mb", "first"), tiempo_s=("tiempo_entrenamiento_s", "mean"),
                n_semillas=("semilla", "nunique"), estima_generalizacion=("estima_generalizacion", "all"))
           .reset_index())
    mejor = agg.val_f1_macro.max()
    cand = agg[agg.val_f1_macro >= mejor - 0.01].sort_values(
        ["val_log_loss", "val_errores_graves", "val_ece", "latencia_ms"])
    agg["seleccionado"] = False
    agg.loc[cand.index[0], "seleccionado"] = True
    agg.to_csv(cfg.dir_comparacion / "comparacion_agregada.csv", index=False, encoding="utf-8-sig")
    sel = agg.loc[cand.index[0]].to_dict()
    (cfg.dir_comparacion / "seleccion_modelo.json").write_text(json.dumps({
        "regla": REGLA_SELECCION, "seleccionado": sel,
        "advertencia": None if sel["estima_generalizacion"] else
        "Selección sobre una partición intra-sesión: válida solo para depurar, no para la tesis."},
        indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    for metrica, tit in [("val_f1_macro", "F1 macro en validación"), ("latencia_ms", "Latencia (ms/imagen)"),
                         ("tamano_mb", "Tamaño del modelo (MB)"), ("tiempo_s", "Tiempo de entrenamiento (s)")]:
        piv = agg.pivot_table(index="arquitectura", columns="modalidad", values=metrica)
        fig, ax = plt.subplots(figsize=(7, 4))
        piv.plot(kind="bar", ax=ax, yerr=agg.pivot_table(index="arquitectura", columns="modalidad",
                                                         values="val_f1_sd") if metrica == "val_f1_macro" else None)
        ax.set_title(f"{tit}: visual frente a multimodal"); ax.tick_params(axis="x", rotation=0)
        fig.tight_layout(); fig.savefig(cfg.dir_comparacion / f"comparacion_{metrica}.png", dpi=200); plt.close(fig)
    print(agg.to_string(index=False))
    return agg
