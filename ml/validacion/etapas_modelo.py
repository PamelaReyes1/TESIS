"""Etapas que necesitan TensorFlow. Cada llamada carga UN solo modelo y lo libera al final.

No se entrena, no se llama a fit/compile y no se escribe nada junto a los .keras originales.
"""
from __future__ import annotations

import json
import time
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import comun as C
from . import transformaciones as T


# ======================================================================== utilidades
def _env_test(df):
    return df[["temperature_c", "humidity_pct"]].to_numpy(np.float32)


def _preds_df(df, P, clave, parte):
    out = pd.DataFrame({"image_id": df.image_id.values, "split": parte, "y": df.class_index.values,
                        "clase_real": df.class_label.values, "grupo": df.grupo_evaluacion.values,
                        "temperature_c": df.temperature_c.values, "humidity_pct": df.humidity_pct.values})
    for k, c in enumerate(C.CLASES):
        out[f"p_{c}"] = P[:, k]
    out["pred"] = P.argmax(1)
    out["clase_predicha"] = [C.CLASES[i] for i in out.pred]
    out["confianza"] = P.max(1)
    out["modelo"] = clave
    return out


def _cargar_preds(clave, parte):
    df = pd.read_csv(C.carpeta(2) / f"predicciones_{parte}_{clave}.csv")
    return df, df[[f"p_{c}" for c in C.CLASES]].to_numpy()


def _originales(df):
    return [C.cargar_rgb(p) for p in df.image_path]


def _media_train(df_all):
    tr = df_all[df_all.split == "train"]
    return np.array([tr.temperature_c.mean(), tr.humidity_pct.mean()], np.float32)


# ======================================================================== 01 auditoría
def auditoria(clave: str):
    tf, gpus = C.configurar_tf()
    out = C.carpeta(1)
    ruta = C.MODELOS[clave]
    res = {"modelo": C.NOMBRE[clave], "fecha": datetime.now().isoformat(timespec="seconds"),
           "gpu": [str(g) for g in gpus]}
    with zipfile.ZipFile(ruta) as z:
        res["zip_integro"] = z.testzip() is None
        res["contenido_zip"] = z.namelist()
    modelo, info = C.cargar_modelo(clave)
    res.update(info)
    res["entradas"] = [{"nombre": t.name.split(":")[0], "forma": list(t.shape), "dtype": str(t.dtype)}
                       for t in modelo.inputs]
    res["salidas"] = [{"nombre": t.name.split(":")[0], "forma": list(t.shape), "dtype": str(t.dtype)}
                      for t in modelo.outputs]
    res["parametros_totales"] = int(modelo.count_params())
    res["parametros_entrenables_guardados"] = int(sum(np.prod(v.shape) for v in modelo.trainable_weights))
    res["politicas_dtype"] = sorted({str(getattr(l, "dtype_policy", "")) for l in modelo.layers})
    capas = [{"nombre": l.name, "tipo": type(l).__name__, "parametros": int(l.count_params())}
             for l in modelo.layers]
    pd.DataFrame(capas).to_csv(out / f"capas_{clave}.csv", index=False, encoding="utf-8-sig")
    lineas = []
    modelo.summary(print_fn=lambda s, **k: lineas.append(s), expand_nested=False)
    (out / f"resumen_arquitectura_{clave}.txt").write_text("\n".join(lineas), encoding="utf-8")

    # preprocesamiento interno
    pre = modelo.get_layer("preprocesado_mobilenetv2")
    res["preprocesamiento_interno"] = {"capa": pre.name, "tipo": type(pre).__name__,
                                       "escala": float(pre.scale), "desplazamiento": float(pre.offset),
                                       "rango_esperado_entrada": "RGB float [0,255] -> [-1,1] dentro del modelo"}
    res["capa_aumento_presente"] = any(l.name == "aumento_solo_entrenamiento" for l in modelo.layers)
    nombres = C.nombres_entradas(modelo)
    res["recibe_ambiente"] = "ambiente_temp_c_hum_pct" in nombres
    if res["recibe_ambiente"]:
        nl = modelo.get_layer("normalizacion_ambiental_train")
        media = np.asarray(nl.mean).ravel().astype(float); var = np.asarray(nl.variance).ravel().astype(float)
        res["normalizacion_ambiental"] = {"media": media.tolist(), "varianza": var.tolist(),
                                          "desviacion": np.sqrt(var).tolist()}

    # datos y reproducción de las predicciones de validación guardadas en el entrenamiento
    df, meta, X = C.datos_diagnosticos()
    res["particion_sha256"] = meta["sha256_particion"]; res["manifiesto_sha256"] = meta["sha256_manifiesto"]
    if res["recibe_ambiente"]:
        m_tr = _media_train(df)
        res["normalizacion_ambiental"]["media_train_manifiesto"] = m_tr.tolist()
        res["normalizacion_ambiental"]["coincide_con_manifiesto"] = bool(np.allclose(media, m_tr, atol=1e-3))
        res["normalizacion_ambiental"]["orden_verificado"] = (
            "[temperatura_c, humedad_pct]" if abs(media[0] - m_tr[0]) < 1e-3 and abs(media[1] - m_tr[1]) < 1e-3
            else "NO COINCIDE")
    iv = np.where(df.split == "validation")[0]
    E = _env_test(df)
    Pv = C.predecir(modelo, X[iv], E[iv], lote=4)
    ref = pd.read_csv(C.SERIE / f"MobileNetV2_{clave}_s42/predicciones_validacion.csv")
    ref = ref.set_index("image_id").loc[df.image_id.values[iv]]
    Pref = ref[[f"p_{c}" for c in C.CLASES]].to_numpy()
    res["orden_clases"] = C.CLASES
    res["orden_clases_en_predicciones_guardadas"] = [c[2:] for c in ref.columns if c.startswith("p_")]
    res["reproduce_predicciones_validacion"] = {
        "max_dif_abs": float(np.abs(Pv - Pref).max()),
        "clases_iguales": int((Pv.argmax(1) == Pref.argmax(1)).sum()), "n": int(len(iv)),
        "etiquetas_iguales": bool((ref.y.to_numpy() == df.class_index.values[iv]).all())}
    res["probabilidades"] = {"finitas": bool(np.isfinite(Pv).all()), "min": float(Pv.min()),
                             "max_dif_suma_1": float(np.abs(Pv.sum(1) - 1).max())}
    # reproducibilidad: misma foto 10 veces, lote 1 vs lote 8
    x1 = X[iv[:1]]; e1 = E[iv[:1]]
    rep = np.stack([C.predecir(modelo, x1, e1, lote=1)[0] for _ in range(10)])
    P1 = C.predecir(modelo, X[iv[:16]], E[iv[:16]], lote=1); P8 = C.predecir(modelo, X[iv[:16]], E[iv[:16]], lote=8)
    res["reproducibilidad"] = {"misma_foto_10_veces_max_dif": float(np.abs(rep - rep[0]).max()),
                               "lote1_vs_lote8_max_dif": float(np.abs(P1 - P8).max())}
    # rango de píxeles: entrada mal escalada (0..1) degrada -> confirma que espera 0..255
    from sklearn.metrics import f1_score
    P01 = C.predecir(modelo, X[iv].astype(np.float32) / 255., E[iv], lote=4)
    yv = df.class_index.values[iv]
    res["prueba_rango_pixeles"] = {"f1_entrada_0_255": float(f1_score(yv, Pv.argmax(1), average="macro")),
                                   "f1_entrada_0_1_erronea": float(f1_score(yv, P01.argmax(1), average="macro")),
                                   "clases_predichas_con_0_1": np.bincount(P01.argmax(1), minlength=3).tolist()}
    if res["recibe_ambiente"]:
        Esw = E[iv][:, ::-1].copy()
        Psw = C.predecir(modelo, X[iv], Esw, lote=4)
        res["prueba_orden_ambiental_invertido"] = {
            "f1": float(f1_score(yv, Psw.argmax(1), average="macro")),
            "cambios_de_clase": int((Psw.argmax(1) != Pv.argmax(1)).sum())}
        try:
            C.predecir(modelo, X[iv[:2]], None)
            res["exige_ambiente"] = False
        except ValueError:
            res["exige_ambiente"] = True
    else:
        res["visual_ignora_ambiente"] = {"numero_entradas": len(nombres), "entradas": nombres}
    # guardar y recargar UNA COPIA temporal (el original no se toca)
    tmp = out / f"_copia_temporal_recarga_{clave}.keras"
    modelo.save(tmp)
    m2 = tf.keras.models.load_model(tmp, compile=False)
    P2 = C.predecir(m2, X[iv], E[iv], lote=4)
    res["guardar_recargar_copia"] = {"max_dif_abs": float(np.abs(P2 - Pv).max()),
                                     "clases_iguales": int((P2.argmax(1) == Pv.argmax(1)).sum())}
    del m2
    tmp.unlink()
    res["copia_temporal_eliminada"] = not tmp.exists()
    res["sha256_original_tras_pruebas"] = C.sha256(ruta)
    res["original_sin_cambios"] = res["sha256_original_tras_pruebas"] == res["sha256"]
    C.a_json(res, out / f"auditoria_{clave}.json")
    C.log(f"auditoría {clave}: reproduce val max_dif={res['reproduce_predicciones_validacion']['max_dif_abs']:.2e}")
    C.liberar(modelo)
    return res


# ======================================================================== 02 test diagnóstico
def test(clave: str):
    crit = C.carpeta(0) / "criterio_congelado.json"
    if not crit.exists():
        raise RuntimeError("Primero congele el criterio (etapa 'criterio'); no se evalúa test sin él.")
    C.configurar_tf()
    out = C.carpeta(2)
    df, meta, X = C.datos_diagnosticos()
    modelo, info = C.cargar_modelo(clave)
    E = _env_test(df)
    registro = {"fecha": datetime.now().isoformat(timespec="seconds"), "modelo": C.NOMBRE[clave],
                "sha256_modelo": info["sha256"], "particion": meta["sha256_particion"],
                "sha256_criterio_congelado": C.sha256(crit), "proposito": "TEST DIAGNÓSTICO INTRA-SESIÓN",
                "uso": "solo informe; no se ajustan pesos, umbrales ni hiperparámetros"}
    for reg in (out / "REGISTRO_ACCESOS_TEST.jsonl", C.cfg_pipeline().salida / "REGISTRO_ACCESOS_TEST.jsonl"):
        with open(reg, "a", encoding="utf-8") as f:
            f.write(json.dumps(registro, ensure_ascii=False) + "\n")
    for parte in ("validation", "test"):
        i = np.where(df.split == parte)[0]
        P = C.predecir(modelo, X[i], E[i], lote=4)
        _preds_df(df.iloc[i], P, clave, parte).to_csv(out / f"predicciones_{parte}_{clave}.csv",
                                                       index=False, encoding="utf-8-sig")
        C.log(f"{clave} {parte}: n={len(i)} acc={(P.argmax(1) == df.class_index.values[i]).mean():.4f}")
    C.liberar(modelo)


# ======================================================================== 05 robustez visual
def robustez(clave: str):
    C.configurar_tf()
    out = C.carpeta(5)
    df, _, _ = C.datos_diagnosticos(con_imagenes=False)
    dt = df[df.split == "test"].reset_index(drop=True)
    E = _env_test(dt)
    modelo, _ = C.cargar_modelo(clave)
    origs = _originales(dt)
    X0 = np.stack([C.preprocesar(r) for r in origs])
    P0 = C.predecir(modelo, X0, E)
    filas, probs = [], {"original": P0}
    for nombre, (f, niveles, moderados, ident, eje) in T.CATALOGO.items():
        for nv in niveles:
            Xv = np.stack([C.preprocesar(T.aplicar(nombre, r, nv, seed=k)) for k, r in enumerate(origs)])
            P = C.predecir(modelo, Xv, E)
            probs[f"{nombre}|{nv}"] = P
        C.log(f"{clave} robustez {nombre} listo")
    np.savez_compressed(out / f"probabilidades_robustez_{clave}.npz", **{k.replace("|", "__"): v for k, v in probs.items()},
                        y=dt.class_index.values, image_id=dt.image_id.values, grupo=dt.grupo_evaluacion.values)
    # ejemplos visuales (una foto por clase)
    if clave == "visual":
        plt = C.plt_tesis()
        for k_cls, cls in enumerate(C.CLASES):
            i = int(np.where(dt.class_index.values == k_cls)[0][0])
            filas_fig = len(T.CATALOGO)
            fig, axs = plt.subplots(filas_fig, 7, figsize=(14, 2.1 * filas_fig))
            for r, (nombre, (f, niveles, moderados, ident, eje)) in enumerate(T.CATALOGO.items()):
                axs[r, 0].imshow(C.preprocesar(origs[i])); axs[r, 0].set_title("original", fontsize=7)
                axs[r, 0].set_ylabel(nombre, fontsize=8)
                for c in range(1, 7):
                    ax = axs[r, c]
                    if c - 1 < len(niveles):
                        nv = niveles[c - 1]
                        ax.imshow(C.preprocesar(T.aplicar(nombre, origs[i], nv, seed=i)))
                        ax.set_title(f"{nv} ({'moderado' if nv in moderados else 'extremo'})", fontsize=7)
                for ax in axs[r]:
                    ax.set_xticks([]); ax.set_yticks([])
            fig.suptitle(f"Variantes controladas de una foto de test ({cls}); no son muestras independientes")
            C.guardar_fig(fig, out / f"ejemplos_variantes_{C.ABREV[cls]}.png")
    C.liberar(modelo)


# ======================================================================== 06 máscaras + dependencia del fondo
def mascaras():
    """GrabCut determinista sobre los originales de test (CPU, sin TensorFlow)."""
    out = C.carpeta(6)
    destino = out / "mascaras_test.npz"
    df, _, _ = C.datos_diagnosticos(con_imagenes=False)
    dt = df[df.split == "test"].reset_index(drop=True)
    previo = dict(np.load(destino, allow_pickle=True)) if destino.exists() else {}
    masks = {k: v for k, v in previo.items() if not k.startswith("_")}
    filas = []
    for k, (iid, ruta) in enumerate(zip(dt.image_id, dt.image_path)):
        if iid not in masks:
            m, fr, est = T.mascara_grabcut(C.cargar_rgb(ruta))
            masks[iid] = m
            if k % 12 == 0:
                np.savez_compressed(destino, **masks)
                C.log(f"máscaras {k + 1}/{len(dt)}")
        m = masks[iid]
        fr = float(m.mean())
        filas.append({"image_id": iid, "clase": dt.class_label[k], "fraccion_racimo": fr,
                      "estado": "ok" if .04 <= fr <= .70 else ("muy_pequena" if fr < .04 else "muy_grande")})
    np.savez_compressed(destino, **masks)
    q = pd.DataFrame(filas)
    q.to_csv(out / "calidad_mascaras.csv", index=False, encoding="utf-8-sig")
    plt = C.plt_tesis()
    for pagina in range(int(np.ceil(len(dt) / 36))):
        sub = dt.iloc[pagina * 36:(pagina + 1) * 36]
        fig, axs = plt.subplots(6, 6, figsize=(15, 12))
        for ax in axs.ravel():
            ax.axis("off")
        for ax, (_, r) in zip(axs.ravel(), sub.iterrows()):
            rgb = C.cargar_rgb(r.image_path); m = masks[r.image_id]
            ov = rgb.copy(); ov[m == 0] = (ov[m == 0] * 0.3).astype(np.uint8)
            ax.imshow(ov); ax.set_title(f"{r.image_id[-13:]} {C.ABREV[r.class_label]} fr={m.mean():.2f}", fontsize=7)
        fig.suptitle(f"Control visual de máscaras GrabCut (región atenuada = fondo), página {pagina + 1}")
        C.guardar_fig(fig, out / f"control_mascaras_p{pagina + 1}.png")
    C.log(f"máscaras: {q.estado.value_counts().to_dict()}")


def _donantes(df):
    """Fondo limpio (sin racimo) y color medio Lab por clase, a partir de fotos de TRAIN."""
    import cv2
    tr = df[df.split == "train"]
    fondos, color = {}, {}
    for c in C.CLASES:
        sub = tr[tr.class_label == c].sort_values("capture_timestamp")
        r = sub.iloc[len(sub) // 2]
        rgb = C.cargar_rgb(r.image_path)
        m, _, _ = T.mascara_grabcut(rgb)
        fondos[c] = (T.quitar_racimo(rgb, m), r.image_id)
        labs = [cv2.cvtColor(C.cargar_rgb(p), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
                for p in sub.image_path.iloc[::max(1, len(sub) // 30)]]
        color[c] = (np.mean([l.mean(0) for l in labs], 0), np.mean([l.std(0) for l in labs], 0))
    return fondos, color


def fondo(clave: str):
    C.configurar_tf()
    out = C.carpeta(6)
    df, _, _ = C.datos_diagnosticos(con_imagenes=False)
    dt = df[df.split == "test"].reset_index(drop=True)
    masks = dict(np.load(out / "mascaras_test.npz"))
    q = pd.read_csv(out / "calidad_mascaras.csv").set_index("image_id")
    fondos, color = _donantes(df)
    C.a_json({c: {"donante_fondo": fondos[c][1], "lab_media": color[c][0], "lab_sd": color[c][1]} for c in C.CLASES},
             out / "donantes_train.json")
    modelo, _ = C.cargar_modelo(clave)
    E = _env_test(dt)
    filas, ejemplos = [], {}
    gris = None
    for k, r in dt.iterrows():
        rgb = C.cargar_rgb(r.image_path); m = masks[r.image_id]
        if gris is None:
            gris = np.full_like(rgb, 127)
        var = {"original": rgb, "racimo_fondo_neutro": T.componer(rgb, m, gris),
               "solo_fondo_inpainting": T.quitar_racimo(rgb, m),
               "solo_fondo_racimo_gris": np.where(m[..., None] > 0, 127, rgb).astype(np.uint8),
               "racimo_mitad_izq_oculta": T.ocultar_mitad(rgb, m, "izquierda"),
               "racimo_mitad_sup_oculta": T.ocultar_mitad(rgb, m, "superior")}
        for c in C.CLASES:
            if c != r.class_label:
                var[f"fondo_de::{c}"] = T.componer(rgb, m, fondos[c][0])
                var[f"iluminacion_de::{c}"] = T.transferir_color(rgb, *color[c])
        nombres = list(var)
        Xv = np.stack([C.preprocesar(v) for v in var.values()])
        P = C.predecir(modelo, Xv, np.repeat(E[k:k + 1], len(Xv), 0))
        for n, p in zip(nombres, P):
            base, _, objetivo = n.partition("::")
            filas.append({"image_id": r.image_id, "clase_real": r.class_label, "variante": base,
                          "clase_objetivo": objetivo or None, "estado_mascara": q.loc[r.image_id, "estado"],
                          **{f"p_{c}": float(p[j]) for j, c in enumerate(C.CLASES)},
                          "clase_predicha": C.CLASES[int(p.argmax())], "confianza": float(p.max())})
        if clave == "visual" and r.class_label not in ejemplos:
            ejemplos[r.class_label] = (var, P)
        if k % 24 == 0:
            C.log(f"{clave} fondo {k + 1}/{len(dt)}")
    pd.DataFrame(filas).to_csv(out / f"predicciones_fondo_{clave}.csv", index=False, encoding="utf-8-sig")
    if ejemplos:
        plt = C.plt_tesis()
        for cls, (var, P) in ejemplos.items():
            n = len(var); fig, axs = plt.subplots(2, int(np.ceil(n / 2)), figsize=(3 * np.ceil(n / 2), 6.6))
            for ax in axs.ravel():
                ax.axis("off")
            for ax, (nom, v), p in zip(axs.ravel(), var.items(), P):
                ax.imshow(C.preprocesar(v))
                ax.set_title(f"{nom.replace('::', ' ')}\n→ {C.ABREV[C.CLASES[int(p.argmax())]]} {p.max():.2f}", fontsize=7)
            fig.suptitle(f"Dependencia del fondo/iluminación — foto de test real: {cls} (MobileNetV2 visual)")
            C.guardar_fig(fig, out / f"ejemplo_variantes_fondo_{C.ABREV[cls]}.png")
    C.liberar(modelo)


# ======================================================================== 07 Grad-CAM + oclusión
def _cam(tf, sub, x, e, clase, multimodal):
    d = {"imagen_rgb_0_255": tf.convert_to_tensor(x[None].astype(np.float32))}
    if multimodal:
        d["ambiente_temp_c_hum_pct"] = tf.convert_to_tensor(e[None].astype(np.float32))
    with tf.GradientTape() as tape:
        fmap, pred = sub(d, training=False)
        punt = tf.cast(pred, tf.float32)[0, int(clase)]
    g = tf.cast(tape.gradient(punt, fmap), tf.float32); fmap = tf.cast(fmap, tf.float32)
    cam = tf.nn.relu(tf.reduce_sum(tf.reduce_mean(g, axis=(1, 2), keepdims=True) * fmap, -1)).numpy()[0]
    return cam / (cam.max() + 1e-9)


def _oclusion(modelo, x, e, clase, parche=48, paso=24):
    pos = list(range(0, 224 - parche + 1, paso))
    lotes, coords = [], []
    for yy in pos:
        for xx in pos:
            v = x.copy(); v[yy:yy + parche, xx:xx + parche] = 127; lotes.append(v); coords.append((yy, xx))
    p0 = C.predecir(modelo, x[None], e[None], lote=1)[0, clase]
    P = C.predecir(modelo, np.stack(lotes), np.repeat(e[None], len(lotes), 0), lote=16)[:, clase]
    mapa = np.zeros((224, 224)); cuenta = np.zeros((224, 224))
    for (yy, xx), p in zip(coords, P):
        mapa[yy:yy + parche, xx:xx + parche] += p0 - p; cuenta[yy:yy + parche, xx:xx + parche] += 1
    return mapa / np.maximum(cuenta, 1)


def _mask224(m):
    import cv2
    lb = C.encuadrar(np.repeat((m * 255).astype(np.uint8)[..., None], 3, 2), 224, fondo=0)[..., 0]
    return (lb > 127).astype(np.float32), (C.encuadrar(np.full(m.shape + (3,), 255, np.uint8), 224, fondo=0)[..., 0] > 127)


def gradcam(clave: str):
    import cv2
    tf, _ = C.configurar_tf()
    out = C.carpeta(7)
    multimodal = clave == "multimodal"
    df, _, _ = C.datos_diagnosticos(con_imagenes=False)
    dt = df[df.split == "test"].reset_index(drop=True)
    pt, P = _cargar_preds(clave, "test")
    assert (pt.image_id.values == dt.image_id.values).all()
    masks = dict(np.load(C.carpeta(6) / "mascaras_test.npz"))
    E = _env_test(dt); y = dt.class_index.values; pred = P.argmax(1); conf = P.max(1)
    srt = np.sort(P, 1); margen = srt[:, -1] - srt[:, -2]
    modelo, _ = C.cargar_modelo(clave)
    sub = tf.keras.Model(modelo.inputs, [modelo.get_layer("gap_visual").input, modelo.output])
    X = np.stack([C.preprocesar(C.cargar_rgb(p)) for p in dt.image_path])
    # --- cuantitativo sobre las 144 fotos: ¿la evidencia cae sobre el racimo?
    filas = []
    for i in range(len(dt)):
        cam = cv2.resize(_cam(tf, sub, X[i], E[i], pred[i], multimodal), (224, 224))
        occ = _oclusion(modelo, X[i], E[i], int(pred[i]))
        mr, mv = _mask224(masks[dt.image_id[i]])
        area = mr[mv].mean()
        occp = np.clip(occ, 0, None)
        from scipy.stats import spearmanr
        rho = spearmanr(cam[::8, ::8].ravel(), occ[::8, ::8].ravel()).statistic
        filas.append({"image_id": dt.image_id[i], "clase_real": dt.class_label[i],
                      "clase_predicha": C.CLASES[pred[i]], "confianza": conf[i],
                      "area_racimo_frac": float(area),
                      "gradcam_en_racimo_frac": float((cam * mr)[mv].sum() / (cam[mv].sum() + 1e-9)),
                      "oclusion_en_racimo_frac": float((occp * mr)[mv].sum() / (occp[mv].sum() + 1e-9)),
                      "oclusion_caida_max": float(occ.max()), "spearman_gradcam_oclusion": float(rho)})
        if i % 24 == 0:
            C.log(f"{clave} gradcam/oclusión {i + 1}/{len(dt)}")
    cuant = pd.DataFrame(filas)
    cuant["razon_concentracion_gradcam"] = cuant.gradcam_en_racimo_frac / cuant.area_racimo_frac
    cuant["razon_concentracion_oclusion"] = cuant.oclusion_en_racimo_frac / cuant.area_racimo_frac
    cuant.to_csv(out / f"gradcam_oclusion_cuantitativo_{clave}.csv", index=False, encoding="utf-8-sig")
    # --- casos seleccionados
    casos = []
    for k in range(3):
        ok = np.where((pred == y) & (y == k))[0]
        casos += [("acierto_confianza_alta", i) for i in ok[np.argsort(-conf[ok])][:2]]
    err = np.where(pred != y)[0]
    casos += [("error", i) for i in err[np.argsort(-conf[err])][:6]]
    casos += [("ambiguo_margen_minimo", i) for i in np.argsort(margen)[:3] if ("error", i) not in casos]
    variantes = []
    for i in [int(np.where(y == k)[0][0]) for k in range(3)]:
        rgb = C.cargar_rgb(dt.image_path[i])
        variantes.append((f"brillo_0.5", i, C.preprocesar(T.brillo(rgb, .5))))
        variantes.append((f"brillo_1.6", i, C.preprocesar(T.brillo(rgb, 1.6))))
        variantes.append(("solo_fondo_inpainting", i, C.preprocesar(T.quitar_racimo(rgb, masks[dt.image_id[i]]))))
    externas = []
    man = C.carpeta(3) / "manifiesto_externo.csv"
    if man.exists():
        me = pd.read_csv(man)
        me = me[me.grupo_independencia.str.startswith("C")].head(4)
        for _, r in me.iterrows():
            try:
                externas.append((f"externa_{r.grupo_independencia[0]}", r.image_id, C.preprocesar(C.cargar_rgb(r.image_path))))
            except Exception:
                pass
    media = _media_train(df)
    plt = C.plt_tesis()
    lista = [(t, dt.image_id[i], X[i], E[i], C.CLASES[y[i]]) for t, i in casos]
    lista += [(t, dt.image_id[i] + "_" + t, x, E[i], C.CLASES[y[i]]) for t, i, x in variantes]
    lista += [(t, iid, x, media, None) for t, iid, x in externas]
    resumen = []
    for n, (tipo, iid, x, e, real) in enumerate(lista):
        p = C.predecir(modelo, x[None], e[None], lote=1)[0]
        c = int(p.argmax())
        cam = cv2.resize(_cam(tf, sub, x, e, c, multimodal), (224, 224))
        occ = _oclusion(modelo, x, e, c)
        heat = (plt.cm.jet(cam)[..., :3] * 255).astype(np.uint8)
        sup = (0.55 * x + 0.45 * heat).astype(np.uint8)
        fig, axs = plt.subplots(1, 4, figsize=(13, 3.6))
        axs[0].imshow(x); axs[0].set_title("Imagen preprocesada")
        axs[1].imshow(cam, cmap="jet", vmin=0, vmax=1); axs[1].set_title("Grad-CAM")
        axs[2].imshow(sup); axs[2].set_title("Superposición")
        im = axs[3].imshow(occ, cmap="RdBu_r", vmin=-abs(occ).max(), vmax=abs(occ).max())
        axs[3].set_title("Oclusión: caída de p(clase)"); fig.colorbar(im, ax=axs[3], fraction=.046)
        for a in axs:
            a.axis("off")
        amb = ("T/H reales" if real is not None else "T/H = media train (IMPUTADA)") if multimodal else "sin ambiente"
        fig.suptitle(f"{C.NOMBRE[clave]} | {tipo} | {iid}\nReal: {real or 'no verificada'} | Predicha: {C.CLASES[c]} | "
                     + " ".join(f"{C.ABREV[k]}={v:.3f}" for k, v in zip(C.CLASES, p)) + f" | {amb}", fontsize=9)
        C.guardar_fig(fig, out / clave / f"{n:02d}_{tipo}_{iid[-20:]}.png")
        resumen.append({"n": n, "tipo": tipo, "image_id": iid, "clase_real": real, "clase_predicha": C.CLASES[c],
                        **{f"p_{k}": float(v) for k, v in zip(C.CLASES, p)}})
    pd.DataFrame(resumen).to_csv(out / f"casos_gradcam_{clave}.csv", index=False, encoding="utf-8-sig")
    C.liberar(modelo, sub)


# ======================================================================== 08 ablación ambiental
def _cabeza_ambiental(tf, modelo):
    """Divide el multimodal congelado en extractor visual + cabeza (mismas capas y pesos)."""
    vis = tf.keras.Model(modelo.get_layer("imagen_rgb_0_255").output, modelo.get_layer("visual_densa").output)
    norm = modelo.get_layer("normalizacion_ambiental_train")
    d16 = [l for l in modelo.layers if type(l).__name__ == "Dense" and tuple(l.kernel.shape) == (2, 16)][0]
    d8, fus = modelo.get_layer("ambiental_densa"), modelo.get_layer("fusion")
    integ, sal = modelo.get_layer("integracion"), modelo.get_layer("probabilidades")

    def cabeza(F, E):
        a = d8(d16(norm(tf.convert_to_tensor(E, tf.float32))))
        z = integ(fus([tf.convert_to_tensor(F), tf.cast(a, F.dtype)]))
        return np.asarray(tf.cast(sal(z), tf.float64))
    return vis, cabeza


def ambiente():
    tf, _ = C.configurar_tf()
    out = C.carpeta(8)
    df, _, X = C.datos_diagnosticos()
    modelo, _ = C.cargar_modelo("multimodal")
    vis, cabeza = _cabeza_ambiental(tf, modelo)
    media = _media_train(df)
    tr = df[df.split == "train"]
    rango = {"temperature_c": [float(tr.temperature_c.min()), float(tr.temperature_c.max())],
             "humidity_pct": [float(tr.humidity_pct.min()), float(tr.humidity_pct.max())]}
    resultados = {"media_train": media.tolist(), "rango_train": rango, "semillas_permutacion": 30}
    for parte in ("validation", "test"):
        i = np.where(df.split == parte)[0]
        Xi, Ei, y = X[i], _env_test(df.iloc[i]), df.class_index.values[i]
        F = np.concatenate([np.asarray(vis(tf.convert_to_tensor(Xi[k:k + 8].astype(np.float32)), training=False))
                            for k in range(0, len(Xi), 8)])
        Pfull = C.predecir(modelo, Xi, Ei)
        P_A = cabeza(F, Ei)
        resultados[f"verificacion_cabeza_{parte}_max_dif"] = float(np.abs(P_A - Pfull).max())
        esc = {"A_real": [P_A]}
        rng = np.random.default_rng(2026)
        B, D_, E_ = [], [], []
        for s in range(30):
            pr = rng.permutation(len(Ei))
            B.append(cabeza(F, Ei[pr]))
            e = Ei.copy(); e[:, 0] = Ei[pr, 0]; D_.append(cabeza(F, e))
            e = Ei.copy(); e[:, 1] = Ei[pr, 1]; E_.append(cabeza(F, e))
        esc["B_permutacion_TH"] = B; esc["D_permutacion_T"] = D_; esc["E_permutacion_H"] = E_
        esc["C_media_TH"] = [cabeza(F, np.repeat(media[None], len(Ei), 0))]
        e = Ei.copy(); e[:, 0] = media[0]; esc["F_T_media"] = [cabeza(F, e)]
        e = Ei.copy(); e[:, 1] = media[1]; esc["G_H_media"] = [cabeza(F, e)]
        np.savez_compressed(out / f"escenarios_{parte}.npz", y=y, image_id=df.image_id.values[i],
                            grupo=df.grupo_evaluacion.values[i],
                            **{k: np.stack(v) for k, v in esc.items()})
        # barridos
        for nombre, (t0, t1, h0, h1, n) in {
                "H_barrido_en_rango": (*rango["temperature_c"], *rango["humidity_pct"], 21),
                "I_barrido_fuera_rango_estres": (10., 45., 30., 95., 15)}.items():
            ts, hs = np.linspace(t0, t1, n), np.linspace(h0, h1, n)
            grid = np.zeros((n, n, len(F), 3))
            for a, tv in enumerate(ts):
                for b, hv in enumerate(hs):
                    grid[a, b] = cabeza(F, np.tile([tv, hv], (len(F), 1)).astype(np.float32))
            np.savez_compressed(out / f"{nombre}_{parte}.npz", T=ts, H=hs, P=grid.astype(np.float32), y=y)
        C.log(f"ablación ambiental {parte} lista (verif. cabeza {resultados[f'verificacion_cabeza_{parte}_max_dif']:.2e})")
    C.a_json(resultados, out / "configuracion_ablacion.json")
    C.liberar(modelo, vis)


# ======================================================================== 09 fuera de distribución + 04 externas
def _ood_imagenes(df):
    import cv2
    rng = np.random.default_rng(7)
    h, w = 480, 640
    imgs = {"negra": np.zeros((h, w, 3), np.uint8), "blanca": np.full((h, w, 3), 255, np.uint8),
            "gris_127": np.full((h, w, 3), 127, np.uint8)}
    for s in range(5):
        imgs[f"ruido_uniforme_{s}"] = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        b = cv2.GaussianBlur(rng.normal(90, 60, (h, w, 3)).astype(np.float32), (0, 0), 25)
        imgs[f"textura_suave_oscura_{s}"] = np.clip((b - b.min()) / (np.ptp(b) + 1e-6) * 80, 0, 255).astype(np.uint8)
    for k, col in enumerate([(30, 30, 30), (200, 180, 150), (60, 120, 40)]):
        g = np.linspace(.3, 1, w)[None, :, None] * np.array(col)[None, None]
        imgs[f"degradado_{k}"] = np.repeat(g, h, 0).astype(np.uint8)
    yy, xx = np.mgrid[:h, :w]
    imgs["tablero"] = (((yy // 40 + xx // 40) % 2)[..., None] * 255).repeat(3, 2).astype(np.uint8)
    imgs["circulo_oscuro_sobre_gris"] = np.full((h, w, 3), 140, np.uint8)
    cv2.circle(imgs["circulo_oscuro_sobre_gris"], (w // 2, h // 2), 130, (40, 25, 45), -1)
    dt = df[df.split == "test"].reset_index(drop=True)
    masks = dict(np.load(C.carpeta(6) / "mascaras_test.npz"))
    sel = np.linspace(0, len(dt) - 1, 9).astype(int)
    for i in sel:
        rgb = C.cargar_rgb(dt.image_path[i]); m = masks[dt.image_id[i]]
        imgs[f"desenfoque_extremo_s30_{dt.image_id[i][-6:]}"] = cv2.GaussianBlur(rgb, (0, 0), 30)
        imgs[f"fondo_sin_racimo_{dt.image_id[i][-6:]}"] = T.quitar_racimo(rgb, m)
        # esquina con menos racimo (aprox. "mesa sin objetos")
        best = min([(m[:h // 2, :w // 2].mean(), (0, 0)), (m[:h // 2, w // 2:].mean(), (0, w // 2)),
                    (m[h // 2:, :w // 2].mean(), (h // 2, 0)), (m[h // 2:, w // 2:].mean(), (h // 2, w // 2))])
        y0, x0 = best[1]
        imgs[f"recorte_fondo_esquina_{dt.image_id[i][-6:]}"] = rgb[y0:y0 + h // 2, x0:x0 + w // 2].copy()
    return imgs


def ood(clave: str):
    C.configurar_tf()
    out = C.carpeta(9)
    df, _, _ = C.datos_diagnosticos(con_imagenes=False)
    imgs = _ood_imagenes(df)
    extra = C.carpeta(3) / "manifiesto_externo.csv"
    if extra.exists():  # entradas no válidas reales (p. ej. fotos de la ESP32 en negro) marcadas en el inventario
        me = pd.read_csv(extra)
        for _, r in me[me.tipo_entrada == "invalida_real"].iterrows():
            imgs[f"real_invalida_{r.image_id}"] = C.cargar_rgb(r.image_path)
    modelo, _ = C.cargar_modelo(clave)
    media = _media_train(df)
    nombres = list(imgs)
    X = np.stack([C.preprocesar(imgs[n]) for n in nombres])
    P = C.predecir(modelo, X, np.repeat(media[None], len(X), 0))
    res = pd.DataFrame({"entrada": nombres, "familia": [n.rsplit("_", 1)[0] if n[-1].isdigit() or n[-6:].isdigit() else n for n in nombres]})
    for j, c in enumerate(C.CLASES):
        res[f"p_{c}"] = P[:, j]
    res["clase_asignada"] = [C.CLASES[i] for i in P.argmax(1)]
    res["confianza_max"] = P.max(1); res["entropia"] = C.entropia(P)
    res["ambiente"] = "media_train_IMPUTADA" if clave == "multimodal" else "no_aplica"
    res.to_csv(out / f"ood_{clave}.csv", index=False, encoding="utf-8-sig")
    if clave == "visual":
        plt = C.plt_tesis()
        n = len(nombres); cols = 8; filas = int(np.ceil(n / cols))
        fig, axs = plt.subplots(filas, cols, figsize=(2.2 * cols, 2.4 * filas))
        for ax in axs.ravel():
            ax.axis("off")
        for ax, nm, x, p in zip(axs.ravel(), nombres, X, P):
            ax.imshow(x); ax.set_title(f"{nm[:22]}\n{C.ABREV[C.CLASES[int(p.argmax())]]} {p.max():.2f}", fontsize=6)
        fig.suptitle("Entradas fuera de distribución (sin racimo válido) y clase asignada por MobileNetV2 visual")
        C.guardar_fig(fig, out / "catalogo_ood_visual.png")
    C.log(f"{clave} OOD: {len(nombres)} entradas, conf>0.9 = {(P.max(1) > .9).mean():.2%}")
    C.liberar(modelo)


def externas(clave: str):
    C.configurar_tf()
    man = C.carpeta(3) / "manifiesto_externo.csv"
    if not man.exists():
        C.log("No hay manifiesto externo; ejecute 'inventario_externo'"); return
    me = pd.read_csv(man)
    me = me[me.tipo_entrada != "invalida_real"].reset_index(drop=True)
    amp = C.SALIDA / "15_etiquetado_externo/manifiesto_externo_ampliado.csv"
    reales = {}
    if amp.exists():  # solo mediciones sincronizadas con la CAPTURA (no con la subida a la BD)
        a = pd.read_csv(amp)
        a = a[a.estado_ambiental.astype(str).str.startswith("real_sincronizada")]
        reales = {r.image_id: np.array([r.temperatura_bd, r.humedad_bd], np.float32) for _, r in a.iterrows()}
    df, _, _ = C.datos_diagnosticos(con_imagenes=False)
    media = _media_train(df)
    tr = df[df.split == "train"]
    modelo, _ = C.cargar_modelo(clave)
    filas = []
    for k, r in me.iterrows():
        try:
            x = C.preprocesar(C.cargar_rgb(r.image_path))
        except Exception as e:
            filas.append({"image_id": r.image_id, "error": str(e)[:120]}); continue
        if clave == "visual":
            esc = {"solo_imagen": None}
        else:
            esc = {"IMPUTADA_media_train": media,
                   "HIPOTETICO_T_min_H_min": np.array([tr.temperature_c.min(), tr.humidity_pct.min()], np.float32),
                   "HIPOTETICO_T_max_H_max": np.array([tr.temperature_c.max(), tr.humidity_pct.max()], np.float32)}
            if r.image_id in reales:
                esc["REAL_medicion_sincronizada"] = reales[r.image_id]
        for nom, e in esc.items():
            p = C.predecir(modelo, x[None], None if e is None else e[None], lote=1)[0]
            filas.append({"image_id": r.image_id, "grupo_independencia": r.grupo_independencia,
                          "clase_real": r.clase_real if isinstance(r.clase_real, str) else None,
                          "escenario_ambiental": nom, **{f"p_{c}": float(p[j]) for j, c in enumerate(C.CLASES)},
                          "clase_predicha": C.CLASES[int(p.argmax())], "confianza": float(p.max()),
                          "entropia": float(C.entropia(p[None])[0])})
        if k % 50 == 0:
            C.log(f"{clave} externas {k + 1}/{len(me)}")
    pd.DataFrame(filas).to_csv(C.carpeta(4) / f"predicciones_externas_{clave}.csv", index=False, encoding="utf-8-sig")
    C.liberar(modelo)


def gradcam_externas(clave: str, n_por_clase_predicha: int = 14):
    """Grad-CAM + oclusión sobre fotos externas B/C: ¿la evidencia cae sobre el racimo (máscara GrabCut)?"""
    import cv2
    tf, _ = C.configurar_tf()
    out = C.SALIDA / "15_etiquetado_externo" / "sesgo_alta" / f"gradcam_{clave}"
    out.mkdir(parents=True, exist_ok=True)
    pv = pd.read_csv(C.carpeta(4) / f"predicciones_externas_{clave}.csv")
    if clave == "multimodal":
        pv = pv[pv.escenario_ambiental == "IMPUTADA_media_train"]
    amp = pd.read_csv(C.SALIDA / "15_etiquetado_externo/manifiesto_externo_ampliado.csv").set_index("image_id")
    pv = pv[pv.image_id.map(amp.duplicado_externo_de).isna() & pv.grupo_independencia.str[0].isin(["B", "C"])]
    sel = pd.concat([s.sort_values("confianza", ascending=False).head(n_por_clase_predicha)
                     for _, s in pv.groupby("clase_predicha")])
    df, _, _ = C.datos_diagnosticos(con_imagenes=False)
    media = _media_train(df)
    modelo, _ = C.cargar_modelo(clave)
    sub = tf.keras.Model(modelo.inputs, [modelo.get_layer("gap_visual").input, modelo.output])
    plt = C.plt_tesis()
    filas = []
    for n, (_, r) in enumerate(sel.iterrows()):
        rgb = C.cargar_rgb(amp.loc[r.image_id, "image_path"])
        h, w = rgb.shape[:2]; f = min(1, 640 / max(h, w))
        peq = cv2.resize(rgb, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA) if f < 1 else rgb
        m, fr, est = T.mascara_grabcut(peq)
        x = C.preprocesar(rgb)
        c = C.CLASES.index(r.clase_predicha)
        cam = cv2.resize(_cam(tf, sub, x, media, c, clave == "multimodal"), (224, 224))
        occ = _oclusion(modelo, x, media, c)
        mr, mv = _mask224(cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST))
        occp = np.clip(occ, 0, None)
        fila = {"image_id": r.image_id, "grupo": r.grupo_independencia[0], "clase_predicha": r.clase_predicha,
                "confianza": r.confianza, "estado_mascara": est, "area_primer_plano_frac": float(mr[mv].mean()),
                "gradcam_en_primer_plano_frac": float((cam * mr)[mv].sum() / (cam[mv].sum() + 1e-9)),
                "oclusion_en_primer_plano_frac": float((occp * mr)[mv].sum() / (occp[mv].sum() + 1e-9)),
                "oclusion_caida_max": float(occ.max())}
        filas.append(fila)
        if n < 24:
            heat = (plt.cm.jet(cam)[..., :3] * 255).astype(np.uint8)
            fig, axs = plt.subplots(1, 4, figsize=(13, 3.6))
            axs[0].imshow(x); axs[0].set_title("Preprocesada")
            axs[1].imshow((0.55 * x + 0.45 * heat).astype(np.uint8)); axs[1].set_title("Grad-CAM")
            lim = abs(occ).max() + 1e-9
            im = axs[2].imshow(occ, cmap="RdBu_r", vmin=-lim, vmax=lim); axs[2].set_title("Oclusión")
            fig.colorbar(im, ax=axs[2], fraction=.046)
            axs[3].imshow(x); axs[3].imshow(mr, alpha=.35, cmap="Greens"); axs[3].set_title(f"Primer plano GrabCut ({est})")
            for a in axs:
                a.axis("off")
            fig.suptitle(f"{C.NOMBRE[clave]} | externa {fila['grupo']} {r.image_id[-24:]} | etiqueta real: NO VERIFICADA | "
                         f"predicha: {r.clase_predicha} ({r.confianza:.2f})"
                         + (" | T/H IMPUTADAS" if clave == "multimodal" else ""), fontsize=8)
            C.guardar_fig(fig, out / f"{n:02d}_{r.clase_predicha.replace(' ', '_')}_{r.image_id[-20:]}.png")
    pd.DataFrame(filas).to_csv(out.parent / f"gradcam_oclusion_externas_{clave}.csv", index=False, encoding="utf-8-sig")
    C.log(f"gradcam externas {clave}: {len(filas)} fotos")
    C.liberar(modelo, sub)


# ======================================================================== 12 rendimiento + FastAPI
def rendimiento(clave: str, cpu: bool = False):
    import psutil
    tf, gpus = C.configurar_tf(cpu=cpu)
    dispositivo = "CPU" if cpu or not gpus else "GPU"
    proc = psutil.Process()
    rss0 = proc.memory_info().rss / 2**20
    df, _, _ = C.datos_diagnosticos(con_imagenes=False)
    dt = df[df.split == "test"].reset_index(drop=True)
    modelo, info = C.cargar_modelo(clave)
    rss_carga = proc.memory_info().rss / 2**20
    E = _env_test(dt)
    # preprocesamiento (lectura JPEG + letterbox) sobre 100 fotos
    tp = []
    for p in dt.image_path[:100]:
        t0 = time.perf_counter(); x = C.preprocesar(C.cargar_rgb(p)); tp.append(time.perf_counter() - t0)
    X = np.stack([C.preprocesar(C.cargar_rgb(p)) for p in dt.image_path[:20]])
    nombres = C.nombres_entradas(modelo)

    def una(i):
        d = {"imagen_rgb_0_255": tf.convert_to_tensor(X[i % 20][None].astype(np.float32))}
        if "ambiente_temp_c_hum_pct" in nombres:
            d["ambiente_temp_c_hum_pct"] = tf.convert_to_tensor(E[i % 20][None])
        return modelo(d, training=False).numpy()  # .numpy() materializa y sincroniza
    for i in range(10):
        una(i)
    ti, rss, vram = [], [], []
    for i in range(200):
        t0 = time.perf_counter(); una(i); ti.append(time.perf_counter() - t0)
        if i % 10 == 0:
            rss.append(proc.memory_info().rss / 2**20); vram.append(C.gpu_memoria_mb()[0])
    # mismo cálculo con grafo compilado (tf.function): es lo que cuesta realmente la red
    fx = tf.function(lambda d: modelo(d, training=False), reduce_retracing=True)

    def una_c(i):
        d = {"imagen_rgb_0_255": tf.convert_to_tensor(X[i % 20][None].astype(np.float32))}
        if "ambiente_temp_c_hum_pct" in nombres:
            d["ambiente_temp_c_hum_pct"] = tf.convert_to_tensor(E[i % 20][None])
        return fx(d).numpy()
    for i in range(10):
        una_c(i)
    tc = []
    for i in range(200):
        t0 = time.perf_counter(); una_c(i); tc.append(time.perf_counter() - t0)
    # total = lectura + preprocesamiento + inferencia, de punta a punta
    tt = []
    for i, p in enumerate(dt.image_path[:50]):
        t0 = time.perf_counter()
        x = C.preprocesar(C.cargar_rgb(p))
        d = {"imagen_rgb_0_255": tf.convert_to_tensor(x[None].astype(np.float32))}
        if "ambiente_temp_c_hum_pct" in nombres:
            d["ambiente_temp_c_hum_pct"] = tf.convert_to_tensor(E[i][None])
        modelo(d, training=False).numpy(); tt.append(time.perf_counter() - t0)
    q = lambda v: {"media_ms": 1e3 * float(np.mean(v)), "mediana_ms": 1e3 * float(np.median(v)),
                   "p95_ms": 1e3 * float(np.percentile(v, 95)), "n": len(v)}
    pend = np.polyfit(np.arange(len(rss)), rss, 1)[0] if len(rss) > 2 else None
    res = {"modelo": C.NOMBRE[clave], "dispositivo": dispositivo, "lote": 1,
           "politica_precision_capas": sorted({str(getattr(l, "dtype_policy", "")) for l in modelo.layers}),
           "tiempo_carga_s": info["tiempo_carga_s"], "tamano_mb": C.MODELOS[clave].stat().st_size / 2**20,
           "parametros": int(modelo.count_params()),
           "latencia_preprocesamiento": q(tp), "latencia_inferencia": q(ti),
           "latencia_inferencia_tf_function": q(tc), "latencia_total": q(tt),
           "carga_cpu_concurrente_pct": psutil.cpu_percent(interval=1.0),
           "ram_proceso_mb": {"antes_carga": rss0, "tras_carga": rss_carga, "durante_200_inferencias": rss,
                              "pendiente_mb_por_10_inferencias": pend},
           "vram_tf_mb": {"actual_serie": vram, "pico": C.gpu_memoria_mb()[1]},
           "nota": "Tiempos con .numpy() (salida materializada); 10 inferencias de calentamiento descartadas."}
    C.a_json(res, C.carpeta(12) / f"rendimiento_{clave}_{dispositivo}.json")
    C.log(f"{clave} {dispositivo}: inferencia mediana {res['latencia_inferencia']['mediana_ms']:.1f} ms")
    C.liberar(modelo)


def fastapi(clave: str):
    """Compatibilidad con el motor de inferencia de FastAPI SIN reemplazar su modelo."""
    import importlib, sys as _s
    C.configurar_tf()
    out = C.carpeta(12)
    raiz = C.TESIS / "tesisPamela-main/servicio-ia-uvas"
    _s.path.insert(0, str(raiz))
    df, _, _ = C.datos_diagnosticos(con_imagenes=False)
    dt = df[df.split == "test"].reset_index(drop=True)
    pt, P = _cargar_preds(clave, "test")
    modelo, info = C.cargar_modelo(clave)
    res = {"modelo": C.NOMBRE[clave], "modelo_desplegado_sha256": C.sha256(raiz / "models/modelo_ganador.keras"),
           "metadata_desplegada": json.loads((raiz / "models/metadata_modelo_ganador.json").read_text(encoding="utf-8"))}
    try:
        inf = importlib.import_module("app.inference")
        cfgmod = importlib.import_module("app.config")
    except Exception as e:
        res["error_importacion"] = repr(e)[:300]
        C.a_json(res, out / f"compatibilidad_fastapi_{clave}.json"); return
    meta = {"modelo_ganador": f"MobileNetV2_{clave}_v3 (PRUEBA LOCAL)", "clases": C.CLASES, "tamano_entrada": 224,
            "segmentacion": "ninguna", "version_preprocesamiento": "letterbox_v1"}
    mpath = out / f"_metadata_prueba_{clave}.json"
    mpath.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    try:
        motor = inf.InferenceEngine(metadata_path=mpath, model=modelo, verify_references=False)
        filas = []
        for i in range(20):
            data = Path(dt.image_path[i]).read_bytes()
            r = motor.predict(data)
            p_motor = np.array([r["probabilidades_pct"][c] for c in C.CLASES]) / 100
            filas.append({"image_id": dt.image_id[i], "clase_motor": r["clase_propuesta"],
                          "clase_validacion": C.CLASES[int(P[i].argmax())], "estado": r["estado_decision"],
                          "motivos": "|".join(r["motivos_revision"]),
                          "dif_max_prob_TTA_vs_sin_TTA": float(np.abs(p_motor - P[i]).max())})
        res["motor_v1_acepta_modelo"] = True
        res["comparacion_20_fotos"] = filas
        res["coinciden_clases"] = int(sum(f["clase_motor"] == f["clase_validacion"] for f in filas))
        res["nota"] = ("El motor aplica TTA (0.75 original + 0.25 reflejo) y umbrales de revisión; por eso las "
                       "probabilidades difieren ligeramente de la inferencia directa.")
    except Exception as e:
        res["motor_v1_acepta_modelo"] = False
        res["error_motor_v1"] = repr(e)[:400]
    mpath.unlink(missing_ok=True)
    # desajuste de preprocesamiento: el despliegue usa GrabCut, MobileNetV2 v3 se entrenó sin segmentación
    if clave == "visual":
        from uvas_ml.preprocesamiento import procesar_imagen
        n = 30
        Xg = np.stack([procesar_imagen(C.cargar_rgb(p), 224, "grabcut")[0] for p in dt.image_path[:n]])
        Pg = C.predecir(modelo, Xg, None)
        res["desajuste_grabcut"] = {"n": n, "cambios_de_clase": int((Pg.argmax(1) != P[:n].argmax(1)).sum()),
                                    "acc_letterbox": float((P[:n].argmax(1) == dt.class_index.values[:n]).mean()),
                                    "acc_grabcut": float((Pg.argmax(1) == dt.class_index.values[:n]).mean()),
                                    "dif_media_abs_prob": float(np.abs(Pg - P[:n]).mean())}
    res["modelo_desplegado_sin_cambios"] = C.sha256(raiz / "models/modelo_ganador.keras") == res["modelo_desplegado_sha256"]
    C.a_json(res, out / f"compatibilidad_fastapi_{clave}.json")
    C.log(f"fastapi {clave}: acepta={res.get('motor_v1_acepta_modelo')}")
    C.liberar(modelo)
