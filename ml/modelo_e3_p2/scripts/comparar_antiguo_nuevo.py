"""Comparación reproducible (EXPLORATORIA) entre el modelo antiguo (EfficientNetB0, modelo_ganador.keras) y el nuevo
(E3_P2, MobileNetV3Large) sobre EXACTAMENTE las mismas 70 fotografías externas.

* El antiguo se ejecuta con el código de su propio servicio (servicio-ia-uvas/app/preprocessing.py, solo lectura):
  GrabCut grabcut_v1, TTA con reflejo (0,75 / 0,25) y la regla de decisión de producción por defecto
  (confianza >= 0,80, margen >= 0,20 y sin desacuerdo TTA; si no, "Revision manual").
* El nuevo usa sus predicciones ya registradas (predicciones_externo.csv), verificadas por verificar_modelo_final.py.
* Solo inferencia: no se entrena ni se modifica ningún modelo. El acceso al conjunto externo queda registrado.
* Comparación interna NO válida: el antiguo se entrenó con fotos de este mismo dataset (partición por grupos con
  semilla 42), así que sus aciertos internos no serían fotos no vistas. Por eso solo se comparan las externas."""
import hashlib, json, os, sys
from datetime import datetime
from pathlib import Path
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from comun_nuevo import W, CLASES  # noqa: E402
from evaluar_cv import metricas  # noqa: E402

SERV = Path(os.environ.get("UVAS_FASTAPI_DIR", W.parent / "tesisPamela-main/servicio-ia-uvas"))
sys.path.insert(0, str(SERV))
from app.preprocessing import procesar_imagen, rgb_from_path  # noqa: E402

CONF, MARGEN, PESO = .80, .20, .75   # valores por defecto de app/config.py


def main():
    import keras
    ruta = SERV / "models/modelo_ganador.keras"; h = hashlib.sha256(ruta.read_bytes()).hexdigest()
    meta = json.loads((SERV / "models/metadata_modelo_ganador.json").read_text(encoding="utf-8"))
    assert meta["clases"] == CLASES
    reg = W / "01_particiones/REGISTRO_ACCESOS_EXTERNO.jsonl"
    previos = reg.read_text(encoding="utf-8").splitlines()
    with open(reg, "a", encoding="utf-8") as f:
        f.write(json.dumps(dict(fecha=datetime.now().isoformat(timespec="seconds"), modelo=ruta.name, sha256_modelo=h,
                                accesos_previos_de_cualquier_modelo=len(previos),
                                uso="comparación exploratoria antiguo vs nuevo para la tesis; no se ajusta nada"), ensure_ascii=False) + "\n")
    m = keras.models.load_model(ruta, compile=False)
    ext = pd.read_csv(W / "01_particiones/conjunto_externo.csv"); ext = ext[ext.incluida].reset_index(drop=True)
    nuevo = pd.read_csv(W / "04_evaluacion/final/FINAL_E3_P2/predicciones_externo.csv")
    origen = pd.read_csv(W / "05_diagnostico/externo_por_origen_FINAL_E3_P2.csv")[["image_id", "origen"]]
    assert (nuevo.image_id.values == ext.image_id.values).all()
    filas, P = [], []
    for r in ext.itertuples():
        rgb = rgb_from_path(r.ruta); x, _, seg = procesar_imagen(rgb, 224, "grabcut")
        p0 = m.predict(x[None].astype(np.float32), verbose=0)[0]
        p1 = m.predict(np.ascontiguousarray(np.fliplr(x))[None].astype(np.float32), verbose=0)[0]
        p = PESO * p0 + (1 - PESO) * p1; o = np.argsort(p)[::-1]
        motivos = [n for n, c in (("confianza", p[o[0]] < CONF), ("margen", p[o[0]] - p[o[1]] < MARGEN),
                                   ("tta", p0.argmax() != p1.argmax())) if c]
        P.append(p)
        filas.append(dict(image_id=r.image_id, clase_real=r.clase, antiguo_clase=CLASES[o[0]], antiguo_conf=float(p[o[0]]),
                          antiguo_decision="aceptada" if not motivos else "revision_manual", antiguo_motivos="+".join(motivos),
                          antiguo_segmentacion=seg["estado"], **{f"antiguo_p_{c}": float(v) for c, v in zip(CLASES, p)}))
    t = pd.DataFrame(filas).merge(nuevo[["image_id", "clase_predicha", "confianza"] + [f"p_{c}" for c in CLASES]]
                                  .rename(columns={"clase_predicha": "nuevo_clase", "confianza": "nuevo_conf",
                                                   **{f"p_{c}": f"nuevo_p_{c}" for c in CLASES}}), on="image_id").merge(origen, on="image_id")
    t["antiguo_ok"] = t.antiguo_clase == t.clase_real; t["nuevo_ok"] = t.nuevo_clase == t.clase_real
    # el nuevo con la MISMA regla de decisión (solo descriptivo; el nuevo no usa TTA)
    pn = t[[f"nuevo_p_{c}" for c in CLASES]].values; sn = np.sort(pn, 1)
    t["nuevo_decision"] = np.where((sn[:, -1] >= CONF) & (sn[:, -1] - sn[:, -2] >= MARGEN), "aceptada", "revision_manual")
    out = W / "06_tesis"; t.to_csv(out / "tablas/comparacion_antiguo_nuevo_externo.csv", index=False, encoding="utf-8-sig")
    y = t.clase_real.map(CLASES.index).values
    res = dict(advertencias=[
        "70 fotos externas con etiquetas provisionales; ya se habían inspeccionado antes: exploratorio, no independiente.",
        "El antiguo se entrenó con fotos de este dataset; no hay comparación interna válida.",
        "El antiguo usa GrabCut de producción + TTA; el nuevo usa su máscara v1 + recorte, sin TTA. Se compara el sistema completo de cada uno.",
        "El nuevo lee con OpenCV (sin rotación EXIF); el antiguo con PIL + exif_transpose."],
        modelo_antiguo=dict(archivo=str(ruta), sha256=h, arquitectura=meta["modelo_ganador"],
                            test_original_n=meta["test"]["n_test"], test_original_f1=meta["test"]["test_f1_macro"]))
    for n in ("antiguo", "nuevo"):
        Pm = np.array(P) if n == "antiguo" else pn
        r = metricas(y, Pm, ext.grupo.values)
        acc = t[f"{n}_decision"] == "aceptada"
        r["regla_produccion"] = dict(aceptadas=int(acc.sum()), exactitud_en_aceptadas=float(t[acc][f"{n}_ok"].mean()) if acc.any() else None,
                                     revision_manual=int((~acc).sum()))
        r["por_origen"] = {o: f"{int(g[f'{n}_ok'].sum())}/{len(g)}" for o, g in t.groupby("origen")}
        res[n] = r
    a, b = t.antiguo_ok.values, t.nuevo_ok.values
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    from math import comb
    k = min(n01, n10); nn = n01 + n10
    res["mcnemar_exacto"] = dict(solo_nuevo_acierta=n01, solo_antiguo_acierta=n10,
                                 p_bilateral=float(min(1, 2 * sum(comb(nn, i) for i in range(k + 1)) / 2 ** nn)) if nn else 1.0)
    res["segmentacion_antiguo"] = t.antiguo_segmentacion.value_counts().to_dict()
    (out / "comparacion_antiguo_nuevo.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    for n in ("antiguo", "nuevo"):
        r = res[n]; print(n, "acc", round(r["accuracy"], 3), "F1", round(r["f1_macro"], 3), [round(v, 3) for v in r["ic95_f1_macro"]],
                          {c: round(v["recall"], 2) for c, v in r["por_clase"].items()}, r["matriz_confusion"], r["regla_produccion"], r["por_origen"])
    print(res["mcnemar_exacto"], res["segmentacion_antiguo"])


if __name__ == "__main__":
    main()
