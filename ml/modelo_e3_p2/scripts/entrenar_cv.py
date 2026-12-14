"""Entrenamiento del modelo NUEVO con validación cruzada agrupada por tomas (4 pliegues) o entrenamiento final.

* Pesos de partida: solo ImageNet genéricos de Keras (no se carga modelo_ganador.keras ni nada derivado de él).
  Si los pesos no están en ~/.keras/models, se detiene en vez de descargarlos sin autorización.
* Para cada pliegue externo k: se entrena con 2 pliegues, se detiene (early stopping) con el pliegue siguiente y
  se evalúa en k, al que el entrenamiento nunca accede. Todas las fotos de una toma están en un único pliegue.
* Los aumentos se aplican en línea, solo al lote de entrenamiento y después de dividir (no hay copias aumentadas).
* Aumentos fotométricos (luz, contraste, gamma, temperatura de color, saturación, tono ±3°), geométricos
  (recorte/escala, giros, reflejos) y sustitución controlada de fondo con la máscara del racimo. Ninguno borra
  ni pinta zonas del racimo (no hay cutout), para no eliminar lesiones.
* La evaluación usa la máscara v1 (aplicable en producción); la v2 (con modelo de mesa de la sesión) solo entrena.

Uso:
  python entrenar_cv.py --arq mobilenetv3large --entrada R --fondo 0.5 --nombre exp01
  python entrenar_cv.py ... --pliegues 1 --epocas1 1 --epocas2 1 --nombre humo      (prueba corta)
  python entrenar_cv.py ... --final --epocas2 <mediana de la CV>                    (modelo final, todo el dataset)
"""
import argparse, hashlib, json, os, random, sys, time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from comun_nuevo import W, CLASES, TAM  # noqa: E402

PESOS = {  # archivo de pesos ImageNet genéricos que Keras busca en ~/.keras/models
    "mobilenetv2": "mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_224_no_top.h5",
    "mobilenetv3large": "weights_mobilenet_v3_large_224_1.0_float_no_top_v2.h5",
    "efficientnetv2b0": "efficientnetv2-b0_notop.h5",
}


def args_():
    a = argparse.ArgumentParser()
    a.add_argument("--arq", required=True, choices=list(PESOS))
    a.add_argument("--entrada", required=True, choices=["O", "R", "N"], help="O completa, R recorte, N fondo neutro")
    a.add_argument("--fondo", type=float, default=0.0, help="probabilidad de sustituir el fondo (R y N)")
    a.add_argument("--normalizar_luz", action="store_true", help="balance de grises + luminancia fija (entrena y evalúa)")
    a.add_argument("--nombre", required=True)
    a.add_argument("--pliegues", default="1,2,3,4")
    a.add_argument("--final", action="store_true")
    a.add_argument("--epocas1", type=int, default=12)
    a.add_argument("--epocas2", type=int, default=40)
    a.add_argument("--descongelar", type=float, default=0.3, help="fracción final de capas del modelo base que se ajusta")
    a.add_argument("--lote", type=int, default=24)
    a.add_argument("--semilla", type=int, default=2026)
    a.add_argument("--particion", default="particion_cv4", help="nombre en 01_particiones (P1 particion_cv4, P2 particion_cv4_luz)")
    a.add_argument("--aug_captura", action="store_true", help="oscurecimiento fuerte y baja resolución/JPEG tipo ESP32 (p=0,3 cada uno)")
    return a.parse_args()


def fijar_semillas(s):
    import tensorflow as tf
    os.environ["PYTHONHASHSEED"] = str(s); random.seed(s); np.random.seed(s); tf.random.set_seed(s)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass


def normalizar_luz_np(x):
    """Balance de grises (gray world) y luminancia media fija. Igual en entrenamiento, evaluación e inferencia."""
    x = x.astype(np.float32)
    m = x.reshape(len(x), -1, 3).mean(1, keepdims=True)[:, :, None, :] if x.ndim == 4 else x.reshape(-1, 3).mean(0)
    g = m.mean(-1, keepdims=True)
    x = x * (g / np.maximum(m, 1)) * (110. / np.maximum(g, 1))
    return np.clip(x, 0, 255).astype(np.uint8)


def cargar(a):
    C = W / "03_experimentos/cache"
    d = np.load(C / "dataset.npz", allow_pickle=True)
    datos = dict(y=d["y"], pliegue=d["pliegue"], toma=d["toma"], archivo=d["archivo"],
                 x_ent=d[f"{a.entrada}_v2"], m_ent=d["M_v2"], r_ent=d["R_v2"],
                 x_eval=d[f"{a.entrada}_v1"])
    banco = np.load(C / "banco_fondos.npz")["banco"]
    if a.particion != "particion_cv4":
        import pandas as pd
        mp = pd.read_csv(W / "01_particiones" / f"{a.particion}.csv").set_index("archivo").pliegue
        datos["pliegue"] = np.array([int(mp[x]) for x in datos["archivo"]])
    if a.normalizar_luz:
        datos["x_ent"], datos["x_eval"], datos["r_ent"] = (normalizar_luz_np(datos[k]) for k in ("x_ent", "x_eval", "r_ent"))
    return datos, banco


def construir(arq, descongelar):
    import keras
    from keras import layers
    ruta = Path.home() / ".keras/models" / PESOS[arq]
    if not ruta.exists():
        raise SystemExit(f"Faltan los pesos ImageNet de {arq} ({ruta.name}). No se descargan sin autorización.")
    ent = keras.Input((TAM, TAM, 3))                                      # píxeles 0-255
    if arq == "mobilenetv2":
        base = keras.applications.MobileNetV2(include_top=False, weights="imagenet", input_shape=(TAM, TAM, 3))
        x = layers.Rescaling(1 / 127.5, offset=-1)(ent)
    elif arq == "mobilenetv3large":
        base = keras.applications.MobileNetV3Large(include_top=False, weights="imagenet", input_shape=(TAM, TAM, 3),
                                                   include_preprocessing=True)
        x = ent
    else:
        base = keras.applications.EfficientNetV2B0(include_top=False, weights="imagenet", input_shape=(TAM, TAM, 3),
                                                   include_preprocessing=True)
        x = ent
    base.trainable = False
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    sal = layers.Dense(3, activation="softmax", kernel_regularizer=keras.regularizers.l2(1e-4), dtype="float32")(x)
    modelo = keras.Model(ent, sal)
    return modelo, base


def descongelar_parcial(base, frac):
    from keras import layers
    base.trainable = True
    n = len(base.layers); corte = int(n * (1 - frac))
    for i, l in enumerate(base.layers):
        l.trainable = i >= corte and not isinstance(l, layers.BatchNormalization)


def dataset_tf(x, y, m, r, banco, a, entrenar, semilla):
    import tensorflow as tf
    usar_fondo = entrenar and a.fondo > 0 and a.entrada in ("R", "N")
    ds = tf.data.Dataset.from_tensor_slices((x, y, m, r) if usar_fondo else (x, y))
    if entrenar:
        ds = ds.shuffle(len(x), seed=semilla, reshuffle_each_iteration=True)
    banco_t = tf.constant(banco)

    def aug(*t):
        img = tf.cast(t[0], tf.float32); yy = t[1]
        if usar_fondo:
            mm = tf.cast(t[2], tf.float32)[..., None] / 255.; rr = tf.cast(t[3], tf.float32)
            fondo = tf.cast(tf.gather(banco_t, tf.random.uniform([], 0, len(banco), tf.int32)), tf.float32)
            fondo = tf.image.random_flip_left_right(tf.image.rot90(fondo, tf.random.uniform([], 0, 4, tf.int32)))
            img = tf.where(tf.random.uniform([]) < a.fondo, rr * mm + fondo * (1 - mm), img)
        # geometría (las lesiones se conservan: solo se mueven)
        img = tf.image.rot90(img, tf.random.uniform([], 0, 4, tf.int32))
        img = tf.image.random_flip_left_right(img)
        esc = tf.random.uniform([], .78, 1.0); lado = tf.cast(esc * 256., tf.int32)
        img = tf.image.random_crop(img, [lado, lado, 3])
        img = tf.image.resize(img, [TAM, TAM])
        # fotometría: luz, contraste, gamma, temperatura de color, saturación, tono pequeño
        img = img * tf.random.uniform([], .55, 1.6)
        media = tf.reduce_mean(img); img = (img - media) * tf.random.uniform([], .65, 1.4) + media
        img = 255. * tf.pow(tf.clip_by_value(img, 0, 255) / 255., tf.random.uniform([], .65, 1.5))
        img = img * tf.random.uniform([1, 1, 3], .87, 1.13)
        img = tf.clip_by_value(img, 0, 255) / 255.
        img = tf.image.random_saturation(img, .75, 1.25)
        img = tf.image.random_hue(img, .008)                               # ±0,008 × 360° ≈ ±3°
        img = tf.clip_by_value(img, 0, 1) * 255.
        if a.aug_captura:  # condiciones de la ESP32-CAM: poca luz, baja resolución y compresión (no altera la forma de la lesión)
            img = tf.where(tf.random.uniform([]) < .3, img * tf.random.uniform([], .3, .6), img)
            def baja(im):
                lado = tf.random.uniform([], 96, 161, tf.int32)
                im = tf.image.resize(tf.image.resize(im, [lado, lado], antialias=True), [TAM, TAM])
                im = tf.image.adjust_jpeg_quality(tf.clip_by_value(im, 0, 255) / 255., tf.random.uniform([], 25, 71, tf.int32)) * 255.
                return tf.reshape(im, [TAM, TAM, 3])
            img = tf.cond(tf.random.uniform([]) < .3, lambda: baja(img), lambda: img)
        img = img + tf.random.normal(tf.shape(img), 0, tf.random.uniform([], 0, 4))
        return tf.clip_by_value(img, 0, 255), tf.one_hot(yy, 3)

    def sin_aug(xx, yy):
        img = tf.image.resize(tf.cast(xx, tf.float32), [TAM, TAM])      # 256 -> 224 completo (sin recorte)
        return img, tf.one_hot(yy, 3)

    ds = ds.map(aug if entrenar else sin_aug, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(a.lote).prefetch(tf.data.AUTOTUNE)


def pesos_clase(y):
    n = np.bincount(y, minlength=3).astype(float)
    return {i: float(len(y) / (3 * n[i])) for i in range(3)}


def entrenar(modelo, base, ds_tr, ds_va, y_tr, a, carpeta):
    import keras
    cb = lambda pac: [keras.callbacks.EarlyStopping("val_loss", patience=pac, restore_best_weights=True)]
    perdida = keras.losses.CategoricalCrossentropy(label_smoothing=0.05)
    modelo.compile(keras.optimizers.Adam(1e-3), perdida, metrics=["accuracy"])
    h1 = modelo.fit(ds_tr, validation_data=ds_va, epochs=a.epocas1, class_weight=pesos_clase(y_tr),
                    callbacks=cb(4) if ds_va is not None else [], verbose=2)
    descongelar_parcial(base, a.descongelar)
    pasos = max(1, int(np.ceil(len(y_tr) / a.lote))) * a.epocas2
    lr = keras.optimizers.schedules.CosineDecay(1e-4, pasos, alpha=.01)
    modelo.compile(keras.optimizers.Adam(lr), perdida, metrics=["accuracy"])
    h2 = modelo.fit(ds_tr, validation_data=ds_va, epochs=a.epocas2, class_weight=pesos_clase(y_tr),
                    callbacks=cb(6) if ds_va is not None else [], verbose=2)
    hist = {"fase1": h1.history, "fase2": h2.history}
    mejor2 = int(np.argmin(h2.history["val_loss"])) + 1 if ds_va is not None else a.epocas2
    (carpeta / "historial.json").write_text(json.dumps(hist, default=float, indent=1), encoding="utf-8")
    return mejor2


def main():
    a = args_()
    fijar_semillas(a.semilla)
    import tensorflow as tf
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)
    datos, banco = cargar(a)
    part = W / "01_particiones" / f"{a.particion}.json"
    meta = dict(fecha=datetime.now().isoformat(timespec="seconds"), args=vars(a), clases=CLASES,
                sha256_particion=json.loads(part.read_text(encoding="utf-8"))["sha256_particion"],
                pesos_iniciales=f"ImageNet (Keras) {PESOS[a.arq]}", modelo_anterior_usado=False,
                tf=tf.__version__, semilla=a.semilla)
    raiz = W / "03_experimentos" / ("final" if a.final else "cv") / a.nombre
    raiz.mkdir(parents=True, exist_ok=True)
    (raiz / "configuracion.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    y, p = datos["y"], datos["pliegue"]
    if a.final:
        tr = np.ones(len(y), bool)
        modelo, base = construir(a.arq, a.descongelar)
        ds_tr = dataset_tf(datos["x_ent"][tr], y[tr], datos["m_ent"][tr], datos["r_ent"][tr], banco, a, True, a.semilla)
        entrenar(modelo, base, ds_tr, None, y[tr], a, raiz)
        nombre = f"modelo_nuevo_{a.arq}_{a.entrada}{'_fondo' if a.fondo else ''}{'_luz' if a.normalizar_luz else ''}_{datetime.now():%Y%m%d}.keras"
        modelo.save(raiz / nombre)
        h = hashlib.sha256((raiz / nombre).read_bytes()).hexdigest()
        meta.update(modelo=nombre, sha256_modelo=h); (raiz / "configuracion.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        print("Modelo final guardado:", raiz / nombre, h)
        return
    filas = []
    for k in [int(v) for v in a.pliegues.split(",")]:
        fijar_semillas(a.semilla + k)
        keras_clear = __import__("keras").backend.clear_session; keras_clear()
        kv = k % 4 + 1
        tr, va, te = (p != k) & (p != kv), p == kv, p == k
        car = raiz / f"pliegue_{k}"; car.mkdir(exist_ok=True)
        modelo, base = construir(a.arq, a.descongelar)
        ds_tr = dataset_tf(datos["x_ent"][tr], y[tr], datos["m_ent"][tr], datos["r_ent"][tr], banco, a, True, a.semilla + k)
        ds_va = dataset_tf(datos["x_eval"][va], y[va], None, None, banco, a, False, 0)
        t0 = time.time(); mejor = entrenar(modelo, base, ds_tr, ds_va, y[tr], a, car); dur = time.time() - t0
        prob = modelo.predict(dataset_tf(datos["x_eval"][te], y[te], None, None, banco, a, False, 0), verbose=0)
        modelo.save(car / "modelo_pliegue.keras")
        for i, pr in zip(np.where(te)[0], prob):
            filas.append(dict(archivo=datos["archivo"][i], toma=datos["toma"][i], pliegue=k, clase_real=CLASES[y[i]],
                              clase_predicha=CLASES[int(pr.argmax())], confianza=float(pr.max()),
                              **{f"p_{c}": float(v) for c, v in zip(CLASES, pr)}))
        acc = float((prob.argmax(1) == y[te]).mean())
        (car / "resumen.json").write_text(json.dumps(dict(pliegue=k, pliegue_validacion_interna=kv, n_entreno=int(tr.sum()),
                                                          n_val=int(va.sum()), n_test=int(te.sum()), mejor_epoca_fase2=mejor,
                                                          segundos=round(dur, 1), accuracy=acc), indent=1), encoding="utf-8")
        print(f"pliegue {k}: accuracy {acc:.3f} (n={te.sum()}), mejor época fase 2 = {mejor}, {dur:.0f} s", flush=True)
    import pandas as pd
    pd.DataFrame(filas).to_csv(raiz / "predicciones_fuera_de_pliegue.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
