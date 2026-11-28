"""Etapa 1: auditoría del dataset original (solo lectura) y diagnóstico de atajos.

No modifica ni mueve archivos. Genera CSV/JSON/PNG en cfg.dir_auditoria.
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from skimage.metrics import structural_similarity

from .config import CLASES, EXTENSIONES, Config
from .preprocesamiento import cargar_rgb

PATRON_NOMBRE = re.compile(r"uva_(\d{4}-\d{2}-\d{2})_(\d{2})-(\d{2})-(\d{2})_(\d+)")
COLORES = {"Pudricion Alta": "#b2182b", "Pudricion leve": "#ef8a62", "Sano": "#1a9850"}
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "font.size": 10})


def _hash_bits(bits: np.ndarray) -> int:
    return int("".join("1" if b else "0" for b in bits.flatten()), 2)


def phash(gris: np.ndarray) -> int:
    dct = cv2.dct(np.float32(cv2.resize(gris, (32, 32), interpolation=cv2.INTER_AREA)))[:8, :8]
    return _hash_bits(dct > np.median(dct[1:, :]))


def dhash(gris: np.ndarray) -> int:
    peq = cv2.resize(gris, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    return _hash_bits(peq[:, 1:] > peq[:, :-1])


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def timestamp_captura(ruta: Path):
    m = PATRON_NOMBRE.search(ruta.name)
    if m:
        fecha, hh, mm, ss, frac = m.groups()
        return datetime.strptime(f"{fecha} {hh}:{mm}:{ss}", "%Y-%m-%d %H:%M:%S"), "nombre_archivo"
    try:
        with Image.open(ruta) as im:
            exif = im.getexif().get(36867) or im.getexif().get(306)
        if exif:
            return datetime.strptime(str(exif), "%Y:%m:%d %H:%M:%S"), "exif"
    except Exception:
        pass
    return datetime.fromtimestamp(ruta.stat().st_mtime), "fecha_modificacion_no_confiable"


def inventario(cfg: Config) -> pd.DataFrame:
    filas, invalidas = [], []
    for clase in CLASES:
        carpeta = cfg.dataset_original / clase
        if not carpeta.is_dir():
            raise FileNotFoundError(f"Falta la carpeta de clase: {carpeta}")
        for ruta in sorted(p for p in carpeta.rglob("*") if p.suffix.lower() in EXTENSIONES):
            try:
                datos = ruta.read_bytes()
                with Image.open(ruta) as im:
                    im.verify()
                rgb = cargar_rgb(ruta)
                gris = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
                ts, fuente = timestamp_captura(ruta)
                filas.append({
                    "image_id": ruta.stem, "image_path": str(ruta), "class_label": clase,
                    "capture_timestamp": ts, "fuente_timestamp": fuente,
                    "ancho": rgb.shape[1], "alto": rgb.shape[0], "bytes": len(datos),
                    "formato": ruta.suffix.lower(),
                    "sha256": hashlib.sha256(datos).hexdigest(),
                    "phash": phash(gris), "dhash": dhash(gris),
                    "brillo": float(gris.mean()), "contraste": float(gris.std()),
                    "saturacion": float(hsv[..., 1].mean()), "tono": float(hsv[..., 0].mean()),
                    "r_medio": float(rgb[..., 0].mean()), "g_medio": float(rgb[..., 1].mean()),
                    "b_medio": float(rgb[..., 2].mean()),
                    "nitidez_laplaciano": float(cv2.Laplacian(gris, cv2.CV_64F).var()),
                    "frac_subexpuesta": float((gris < 20).mean()),
                    "frac_sobreexpuesta": float((gris > 245).mean()),
                    # Descriptivo, NO detector: fracción de píxeles con tono verde-amarillo.
                    "frac_tono_uva": float(((hsv[..., 0] >= 20) & (hsv[..., 0] <= 50)
                                            & (hsv[..., 1] > 60) & (hsv[..., 2] > 50)).mean()),
                })
            except Exception as exc:
                invalidas.append({"image_path": str(ruta), "class_label": clase,
                                  "problema": f"{type(exc).__name__}: {str(exc)[:150]}"})
    df = pd.DataFrame(filas).sort_values("capture_timestamp").reset_index(drop=True)
    pd.DataFrame(invalidas, columns=["image_path", "class_label", "problema"]).to_csv(
        cfg.dir_auditoria / "imagenes_invalidas.csv", index=False, encoding="utf-8-sig")
    return df


def _miniatura(ruta) -> np.ndarray:
    g = cv2.cvtColor(cargar_rgb(ruta), cv2.COLOR_RGB2GRAY)
    return cv2.resize(g, (160, 120), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.


def sesiones_y_escenas(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Sesión = captura continua (hueco > umbral). Escena = colocación estable del racimo.

    La escena es una unidad PROVISIONAL derivada de la imagen: un cambio brusco entre
    fotos consecutivas sugiere que el racimo se movió o se sustituyó. No demuestra
    identidad biológica; debe confirmarse con anotaciones de control de calidad.
    """
    df = df.sort_values("capture_timestamp").reset_index(drop=True)
    dt = df["capture_timestamp"].diff().dt.total_seconds().fillna(np.inf)
    df["delta_prev_s"] = dt.replace(np.inf, np.nan)
    df["session_id"] = "S" + ((dt > cfg.umbral_sesion_s).cumsum()).astype(str).str.zfill(2)
    diffs, ssims, prev = [], [], None
    for ruta, nueva in zip(df["image_path"], dt > cfg.umbral_sesion_s):
        mini = _miniatura(ruta)
        if prev is None or nueva:
            diffs.append(np.nan); ssims.append(np.nan)
        else:
            diffs.append(float(np.abs(mini - prev).mean()))
            ssims.append(float(structural_similarity(mini, prev, data_range=1.0)))
        prev = mini
    df["diff_prev"] = diffs
    df["ssim_prev"] = ssims
    corte = (df["diff_prev"] > cfg.umbral_escena_diff) | df["diff_prev"].isna()
    df["escena_id"] = df["session_id"] + "_E" + corte.cumsum().astype(str).str.zfill(3)
    return df


def duplicados(df: pd.DataFrame, cfg: Config) -> dict:
    # Exactos: SHA-256 (transitividad correcta: bytes idénticos).
    exactos = df[df.duplicated("sha256", keep=False)].sort_values("sha256")
    exactos.to_csv(cfg.dir_auditoria / "duplicados_exactos_sha256.csv", index=False, encoding="utf-8-sig")
    # Visuales: SOLO pares (sin UnionFind). La unión transitiva encadena una sesión entera.
    ph = np.array(df["phash"].map(lambda x: np.frombuffer(int(x).to_bytes(8, "big"), np.uint8)).tolist())
    bits = np.unpackbits(ph, axis=1).astype(np.uint8)
    dist = (bits[:, None, :] != bits[None, :, :]).sum(-1)
    i, j = np.where(np.triu(dist <= 4, k=1))
    pares = pd.DataFrame({
        "img_a": df["image_id"].values[i], "img_b": df["image_id"].values[j],
        "clase_a": df["class_label"].values[i], "clase_b": df["class_label"].values[j],
        "sesion_a": df["session_id"].values[i], "sesion_b": df["session_id"].values[j],
        "hamming_phash": dist[i, j],
    })
    pares["conflicto_etiqueta"] = pares["clase_a"] != pares["clase_b"]
    pares.to_csv(cfg.dir_auditoria / "pares_casi_identicos_phash.csv", index=False, encoding="utf-8-sig")
    pares[pares["conflicto_etiqueta"]].to_csv(
        cfg.dir_auditoria / "conflictos_etiqueta_para_revision.csv", index=False, encoding="utf-8-sig")
    return {"duplicados_exactos_archivos": int(len(exactos)),
            "pares_casi_identicos_hamming_le_4": int(len(pares)),
            "pares_casi_identicos_entre_clases": int(pares["conflicto_etiqueta"].sum())}


def _guardar(fig, ruta):
    fig.tight_layout()
    fig.savefig(ruta, bbox_inches="tight")
    plt.close(fig)


def figuras_imagen(df: pd.DataFrame, cfg: Config) -> None:
    d = cfg.dir_auditoria / "figuras"
    d.mkdir(exist_ok=True)
    # Mosaico por clase en orden temporal.
    filas = []
    for clase in CLASES:
        sub = df[df.class_label == clase].sort_values("capture_timestamp")
        idx = np.linspace(0, len(sub) - 1, 8).astype(int)
        ims = []
        for _, r in sub.iloc[idx].iterrows():
            im = cv2.resize(cargar_rgb(r.image_path), (240, 180))
            cv2.putText(im, r.capture_timestamp.strftime("%d %H:%M"), (4, 16), 0, .5, (255, 255, 0), 1)
            ims.append(im)
        filas.append(np.hstack(ims))
    fig, ax = plt.subplots(figsize=(16, 6.5))
    ax.imshow(np.vstack(filas)); ax.set_yticks([90 + 180 * k for k in range(3)], CLASES); ax.set_xticks([])
    ax.set_title("Muestras equiespaciadas en el tiempo por clase (fecha y hora sobre cada foto)")
    _guardar(fig, d / "mosaico_temporal_por_clase.png")
    # Línea de tiempo: clase, sesión y brillo.
    fig, axs = plt.subplots(2, 1, figsize=(13, 6), sharex=True)
    for clase in CLASES:
        s = df[df.class_label == clase]
        axs[0].scatter(s.capture_timestamp, [clase] * len(s), s=4, color=COLORES[clase])
        axs[1].scatter(s.capture_timestamp, s.brillo, s=4, color=COLORES[clase], label=clase)
    axs[0].set_title("Cronología de captura: cada clase corresponde a un intervalo de tiempo distinto")
    axs[1].set_ylabel("Brillo medio (0-255)"); axs[1].legend(markerscale=3)
    axs[1].set_title("Brillo medio de cada fotografía a lo largo de la captura")
    _guardar(fig, d / "cronologia_clase_brillo.png")
    # Histogramas de brillo y contraste.
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    for k, var in enumerate(["brillo", "contraste", "saturacion"]):
        for clase in CLASES:
            axs[k].hist(df[df.class_label == clase][var], bins=30, alpha=.55, color=COLORES[clase], label=clase)
        axs[k].set_title(f"Distribución de {var} por clase"); axs[k].legend(fontsize=8)
    _guardar(fig, d / "histogramas_brillo_contraste_saturacion.png")
    # Similitud consecutiva.
    fig, ax = plt.subplots(figsize=(10, 4))
    for clase in CLASES:
        ax.hist(df[df.class_label == clase]["diff_prev"].dropna(), bins=60, alpha=.55,
                color=COLORES[clase], label=clase, range=(0, .12))
    ax.axvline(cfg.umbral_escena_diff, ls="--", c="k", label="umbral de cambio de escena")
    ax.set_title("Diferencia media absoluta entre fotografías consecutivas (escala 0-1)")
    ax.legend(); _guardar(fig, d / "similitud_fotos_consecutivas.png")
    # Clase x sesión.
    tab = pd.crosstab(df.session_id, df.class_label)
    fig, ax = plt.subplots(figsize=(6, 1 + .45 * len(tab)))
    ax.imshow(tab.values, cmap="Blues")
    for (a, b), v in np.ndenumerate(tab.values):
        ax.text(b, a, int(v), ha="center", va="center")
    ax.set_xticks(range(tab.shape[1]), tab.columns, rotation=15); ax.set_yticks(range(tab.shape[0]), tab.index)
    ax.set_title("Fotografías por sesión de captura y clase")
    _guardar(fig, d / "matriz_sesion_clase.png")


def auditar_imagenes(cfg: Config) -> pd.DataFrame:
    cfg.dir_auditoria.mkdir(parents=True, exist_ok=True)
    cfg.guardar(cfg.dir_auditoria / "configuracion.json")
    print("[Auditoría] Inventario y métricas de calidad...")
    df = inventario(cfg)
    print(f"  {len(df)} imágenes válidas")
    print("[Auditoría] Sesiones, escenas y similitud consecutiva...")
    df = sesiones_y_escenas(df, cfg)
    resumen_dup = duplicados(df, cfg)
    sesion_clase = pd.crosstab(df.session_id, df.class_label)
    sesiones_monoclase = int((sesion_clase.gt(0).sum(axis=1) == 1).sum())
    sesiones_por_clase = sesion_clase.gt(0).sum(axis=0).to_dict()
    # Rachas: bloques contiguos de una misma clase en orden temporal global. Si cada
    # clase ocupa un único bloque, la etiqueta es una función del instante de captura.
    rachas = int((df.class_label != df.class_label.shift()).sum())
    cortes = df.loc[df.class_label != df.class_label.shift(), ["capture_timestamp", "class_label", "delta_prev_s"]]
    resumen = {
        "imagenes_validas": int(len(df)),
        "imagenes_por_clase": df.class_label.value_counts().to_dict(),
        "dimensiones": df.groupby(["ancho", "alto"]).size().rename("n").reset_index().to_dict("records"),
        "fuente_timestamp": df.fuente_timestamp.value_counts().to_dict(),
        "intervalo_por_clase": {c: [str(g.capture_timestamp.min()), str(g.capture_timestamp.max())]
                                for c, g in df.groupby("class_label")},
        "n_sesiones": int(df.session_id.nunique()),
        "sesiones_monoclase": sesiones_monoclase,
        "sesiones_independientes_por_clase": {k: int(v) for k, v in sesiones_por_clase.items()},
        "n_escenas_provisionales": int(df.escena_id.nunique()),
        "escenas_por_clase": df.groupby("class_label").escena_id.nunique().to_dict(),
        "mediana_diff_consecutiva": float(df.diff_prev.median()),
        "mediana_ssim_consecutiva": float(df.ssim_prev.median()),
        "brillo_medio_por_clase": df.groupby("class_label").brillo.mean().round(2).to_dict(),
        **resumen_dup,
        "rachas_de_clase_en_orden_temporal": rachas,
        "inicio_de_cada_racha": cortes.astype(str).to_dict("records"),
        "clase_confundida_con_tiempo": bool(rachas <= len(CLASES)),
    }
    df.assign(phash=df.phash.map(lambda x: f"{x:016x}"), dhash=df.dhash.map(lambda x: f"{x:016x}")).to_csv(
        cfg.dir_auditoria / "inventario_imagenes.csv", index=False, encoding="utf-8-sig")
    (cfg.dir_auditoria / "resumen_auditoria_imagenes.json").write_text(
        json.dumps(resumen, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    sesion_clase.to_csv(cfg.dir_auditoria / "sesion_por_clase.csv", encoding="utf-8-sig")
    # Plantilla para control de calidad: una fila por escena provisional.
    plantilla = (df.groupby("escena_id").agg(session_id=("session_id", "first"),
                                             clase_carpeta=("class_label", "first"),
                                             desde=("capture_timestamp", "min"),
                                             hasta=("capture_timestamp", "max"),
                                             n_fotos=("image_id", "size"),
                                             foto_ejemplo=("image_id", "first")).reset_index())
    plantilla["bunch_id"] = ""
    plantilla["lote_id"] = ""
    plantilla["etiqueta_revisada_qc"] = ""
    plantilla["revisor"] = ""
    plantilla["observaciones"] = ""
    plantilla.to_csv(cfg.dir_auditoria / "PLANTILLA_anotacion_racimos_QC.csv", index=False, encoding="utf-8-sig")
    print("[Auditoría] Figuras...")
    figuras_imagen(df, cfg)
    print(json.dumps(resumen, indent=2, ensure_ascii=False, default=str))
    return df


# --------------------------------------------------------------------------
# Diagnóstico ambiental y de atajos (requiere el manifiesto de la etapa 2)
# --------------------------------------------------------------------------
def _bal_acc_cv(X, y, grupos=None, n=5, seed=42):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import GroupKFold, StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    modelo = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    divisor = (StratifiedKFold(n, shuffle=True, random_state=seed).split(X, y) if grupos is None
               else GroupKFold(n).split(X, y, grupos))
    pred = np.empty_like(y)
    for tr, te in divisor:
        modelo.fit(X[tr], y[tr])
        pred[te] = modelo.predict(X[te])
    return float(balanced_accuracy_score(y, pred))


def auditar_ambiente_y_atajos(cfg: Config) -> dict:
    """Comprueba si clase, sesión, hora, iluminación y ambiente son separables trivialmente."""
    man = pd.read_csv(cfg.dir_manifiesto / "manifiesto_multimodal.csv",
                      parse_dates=["capture_timestamp", "measurement_timestamp"])
    inv = pd.read_csv(cfg.dir_auditoria / "inventario_imagenes.csv")
    df = man.merge(inv[["image_id", "brillo", "contraste", "saturacion", "tono",
                        "r_medio", "g_medio", "b_medio"]], on="image_id", how="left")
    d = cfg.dir_auditoria / "figuras"
    v = df[df.measurement_valid]
    # Estadística descriptiva.
    desc = v.groupby("class_label")[["temperature_c", "humidity_pct"]].describe().round(3)
    desc.to_csv(cfg.dir_auditoria / "estadistica_ambiental_por_clase.csv", encoding="utf-8-sig")
    # Autocorrelación lag-1: una variable física medida cada 30 s es fuertemente autocorrelada;
    # valores cercanos a 0 indican ruido de cuantización/sensor, no señal ambiental.
    autocorr = {}
    for s, g in v.sort_values("capture_timestamp").groupby("session_id"):
        autocorr[s] = {"temperatura": float(g.temperature_c.autocorr(1)),
                       "humedad": float(g.humidity_pct.autocorr(1)),
                       "valores_unicos_temp": int(g.temperature_c.nunique()),
                       "valores_unicos_hum": int(g.humidity_pct.nunique()),
                       "rango_temp": [float(g.temperature_c.min()), float(g.temperature_c.max())],
                       "rango_hum": [float(g.humidity_pct.min()), float(g.humidity_pct.max())]}
    # Figuras ambientales.
    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    for k, var, tit in [(0, "temperature_c", "Temperatura (°C)"), (1, "humidity_pct", "Humedad relativa (%)")]:
        axs[k].boxplot([v[v.class_label == c][var] for c in CLASES], tick_labels=CLASES)
        axs[k].set_title(f"{tit} por clase (DHT11)")
    _guardar(fig, d / "boxplots_ambientales_por_clase.png")
    fig, ax = plt.subplots(figsize=(7, 5))
    rng = np.random.default_rng(0)
    for c in CLASES:
        s = v[v.class_label == c]
        ax.scatter(s.temperature_c + rng.uniform(-.03, .03, len(s)), s.humidity_pct + rng.uniform(-.15, .15, len(s)),
                   s=6, alpha=.6, color=COLORES[c], label=c)
    ax.set_xlabel("Temperatura (°C)"); ax.set_ylabel("Humedad relativa (%)"); ax.legend()
    ax.set_title("Temperatura vs humedad (con dispersión visual mínima)")
    _guardar(fig, d / "dispersion_temperatura_humedad.png")
    fig, axs = plt.subplots(2, 1, figsize=(13, 6), sharex=True)
    for c in CLASES:
        s = v[v.class_label == c]
        axs[0].plot(s.capture_timestamp, s.temperature_c, ".", ms=2, color=COLORES[c], label=c)
        axs[1].plot(s.capture_timestamp, s.humidity_pct, ".", ms=2, color=COLORES[c])
    axs[0].set_ylabel("°C"); axs[1].set_ylabel("% HR"); axs[0].legend(markerscale=4)
    axs[0].set_title("Serie temporal de temperatura y humedad asociadas a cada fotografía")
    _guardar(fig, d / "serie_temporal_ambiental.png")
    num = df[["temperature_c", "humidity_pct", "brillo", "contraste", "saturacion", "tono"]].copy()
    num["clase_indice"] = df.class_index
    num["horas_desde_inicio"] = (df.capture_timestamp - df.capture_timestamp.min()).dt.total_seconds() / 3600
    corr = num.corr(method="spearman")
    corr.to_csv(cfg.dir_auditoria / "correlacion_spearman.csv", encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(7.5, 6))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=40, ha="right"); ax.set_yticks(range(len(corr)), corr.index)
    for (a, b), val in np.ndenumerate(corr.values):
        ax.text(b, a, f"{val:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im); ax.set_title("Correlación de Spearman entre variables")
    _guardar(fig, d / "mapa_correlacion.png")

    # Atajos: modelos triviales (regresión logística) que NO miran la uva.
    y = v.class_index.to_numpy()
    feats = {
        "solo_hora_de_captura": v[["capture_timestamp"]].apply(
            lambda s: (s - s.min()).dt.total_seconds()).to_numpy(),
        "solo_temperatura": v[["temperature_c"]].to_numpy(),
        "solo_humedad": v[["humidity_pct"]].to_numpy(),
        "temperatura_y_humedad": v[["temperature_c", "humidity_pct"]].to_numpy(),
        "color_global_sin_forma": v[["brillo", "contraste", "saturacion", "tono",
                                     "r_medio", "g_medio", "b_medio"]].to_numpy(),
    }
    bloques = (v.session_id + "_" + v.groupby("session_id").capture_timestamp.rank(pct=True)
               .mul(cfg.n_bloques_por_sesion).clip(upper=cfg.n_bloques_por_sesion - 1).astype(int).astype(str))
    filas = []
    for nombre, X in feats.items():
        filas.append({"caracteristicas": nombre,
                      "bal_acc_division_aleatoria": round(_bal_acc_cv(X, y, seed=cfg.seed), 4),
                      "bal_acc_bloques_temporales_intra_sesion": round(_bal_acc_cv(X, y, bloques.to_numpy()), 4)})
    atajos = pd.DataFrame(filas)
    atajos["azar"] = round(1 / len(CLASES), 4)
    atajos.to_csv(cfg.dir_auditoria / "diagnostico_atajos.csv", index=False, encoding="utf-8-sig")
    resumen = {"n_con_medicion_valida": int(len(v)), "n_sin_medicion_valida": int((~df.measurement_valid).sum()),
               "autocorrelacion_por_sesion": autocorr,
               "atajos_balanced_accuracy": atajos.to_dict("records"),
               "nota": ("Si variables sin información sobre la uva (hora, humedad, color global) "
                        "separan las clases, la partición no puede distinguir pudrición de sesión.")}
    (cfg.dir_auditoria / "resumen_auditoria_ambiental.json").write_text(
        json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    print(atajos.to_string(index=False))
    return resumen
