"""Arquitecturas visual y multimodal (imagen + temperatura + humedad).

Decisiones:
* La entrada visual es RGB float32 en [0, 255]; el preprocesamiento propio de cada
  backbone está DENTRO del modelo, así FastAPI solo envía el arreglo encuadrado.
* La normalización ambiental es una capa Normalization con media/varianza de las
  fotos ORIGINALES de entrenamiento; queda guardada en el .keras.
* "Dropout de modalidad" (Dropout con noise_shape=(lote, 1)) apaga el vector
  ambiental completo en una fracción de muestras durante el entrenamiento, para
  que la red no dependa exclusivamente de la rama ambiental.
* Solo capas estándar de Keras: el .keras se carga sin código personalizado.
* Las cabezas visual y multimodal tienen la misma estructura salvo la rama ambiental.
"""
from __future__ import annotations

import numpy as np

NOMBRE_ENTRADA_IMAGEN = "imagen_rgb_0_255"
NOMBRE_ENTRADA_AMBIENTE = "ambiente_temp_c_hum_pct"


def construir_modelo(arquitectura: str, modalidad: str, cfg, n_clases: int, stats_ambiente=None):
    import tensorflow as tf
    ka = tf.keras
    reg = ka.regularizers.l2(cfg.l2)
    entrada = ka.Input(shape=(cfg.tam, cfg.tam, 3), name=NOMBRE_ENTRADA_IMAGEN)
    aumento = ka.Sequential([
        ka.layers.RandomFlip("horizontal_and_vertical"),
        ka.layers.RandomRotation(0.05, fill_mode="reflect"),
        ka.layers.RandomZoom(0.08, fill_mode="reflect"),
        ka.layers.RandomTranslation(0.04, 0.04, fill_mode="reflect"),
        # Fotométrico moderado: no debe borrar cambios de color asociados al deterioro.
        ka.layers.RandomBrightness(0.10, value_range=(0, 255)),
        ka.layers.RandomContrast(0.10),
    ], name="aumento_solo_entrenamiento")
    x = aumento(entrada)
    forma = (cfg.tam, cfg.tam, 3)
    if arquitectura == "MobileNetV2":
        x = ka.layers.Rescaling(1. / 127.5, offset=-1., name="preprocesado_mobilenetv2")(x)
        base = ka.applications.MobileNetV2(include_top=False, weights="imagenet", input_shape=forma)
    elif arquitectura == "EfficientNetB0":
        # Keras EfficientNet incluye Rescaling + Normalization internos; espera 0..255.
        base = ka.applications.EfficientNetB0(include_top=False, weights="imagenet", input_shape=forma)
    elif arquitectura == "ResNet50":
        # Equivalente a resnet50.preprocess_input ('caffe'): RGB->BGR y resta de medias.
        conv = ka.layers.Conv2D(3, 1, use_bias=True, trainable=False, name="preprocesado_resnet50_caffe")
        x = conv(x)
        k = np.zeros((1, 1, 3, 3), np.float32)
        k[0, 0, 2, 0] = k[0, 0, 1, 1] = k[0, 0, 0, 2] = 1.
        conv.set_weights([k, np.array([-103.939, -116.779, -123.68], np.float32)])
        base = ka.applications.ResNet50(include_top=False, weights="imagenet", input_shape=forma)
    else:
        raise ValueError(arquitectura)
    base.trainable = False
    f = base(x, training=False)  # BatchNorm siempre en modo inferencia
    v = ka.layers.GlobalAveragePooling2D(name="gap_visual")(f)
    v = ka.layers.Dropout(cfg.dropout)(v)
    v = ka.layers.Dense(128, activation="relu", kernel_regularizer=reg, name="visual_densa")(v)
    entradas = [entrada]
    if modalidad == "multimodal":
        if stats_ambiente is None:
            raise ValueError("Se requieren media/varianza ambientales de train")
        amb = ka.Input(shape=(2,), name=NOMBRE_ENTRADA_AMBIENTE)
        entradas.append(amb)
        a = ka.layers.Normalization(mean=stats_ambiente["media"], variance=stats_ambiente["varianza"],
                                    name="normalizacion_ambiental_train")(amb)
        a = ka.layers.Dropout(cfg.dropout_modalidad_ambiental, noise_shape=(None, 1),
                              name="dropout_modalidad_ambiental")(a)
        a = ka.layers.Dense(16, activation="relu", kernel_regularizer=reg)(a)
        a = ka.layers.Dense(8, activation="relu", kernel_regularizer=reg, name="ambiental_densa")(a)
        z = ka.layers.Concatenate(name="fusion")([v, a])
    elif modalidad == "visual":
        z = v
    else:
        raise ValueError(modalidad)
    z = ka.layers.Dropout(0.3)(z)
    z = ka.layers.Dense(64, activation="relu", kernel_regularizer=reg, name="integracion")(z)
    salida = ka.layers.Dense(n_clases, activation="softmax", dtype="float32", name="probabilidades")(z)
    modelo = ka.Model(entradas, salida, name=f"{arquitectura}_{modalidad}")
    return modelo, base.name


def descongelar_superior(modelo, nombre_base: str, fraccion: float) -> int:
    """Descongela la fracción superior del backbone, manteniendo BatchNorm congeladas."""
    import tensorflow as tf
    base = modelo.get_layer(nombre_base)
    base.trainable = True
    umbral = int((1 - fraccion) * len(base.layers))
    for i, capa in enumerate(base.layers):
        if i < umbral or isinstance(capa, tf.keras.layers.BatchNormalization):
            capa.trainable = False
    return int(sum(np.prod(w.shape) for w in modelo.trainable_weights))


def entradas_modelo(modelo, imagenes, ambiente):
    """Arma el diccionario de entradas según las que declara el modelo."""
    nombres = [t.name.split(":")[0] for t in modelo.inputs]
    d = {NOMBRE_ENTRADA_IMAGEN: imagenes}
    if NOMBRE_ENTRADA_AMBIENTE in nombres:
        d[NOMBRE_ENTRADA_AMBIENTE] = ambiente
    return d
