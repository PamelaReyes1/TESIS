"""Predicción local con el modelo NUEVO: siempre muestra la clase predicha y sus tres probabilidades,
aunque la confianza sea baja (se añade un aviso, nunca se oculta la clase).
Uso: python predecir_nuevo.py <modelo.keras> <imagen o carpeta> [...]"""
import json, os, sys, time
from pathlib import Path
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from comun_nuevo import CLASES, TAM, variantes, mascara_sin_fondo_de_sesion  # noqa: E402

UMBRAL_AVISO = 0.60


def preparar(ruta, entrada, normalizar_luz=False):
    import cv2
    bgr = cv2.imread(str(ruta))
    if bgr is None:
        raise ValueError(f"No se puede leer {ruta}")
    return preparar_bgr(bgr, entrada, normalizar_luz)


def preparar_bgr(bgr, entrada, normalizar_luz=False):
    """Mismo preprocesamiento que preparar(), a partir de una imagen BGR ya decodificada."""
    import cv2
    if max(bgr.shape[:2]) > 1280:                       # fotos de móvil: se reduce antes de segmentar
        f = 1280 / max(bgr.shape[:2]); bgr = cv2.resize(bgr, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    t0 = time.perf_counter()
    m = mascara_sin_fondo_de_sesion(bgr) if entrada != "O" else np.full(bgr.shape[:2], 255, np.uint8)
    t_masc = time.perf_counter() - t0
    O, R, N, M = variantes(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), m)
    x = {"O": O, "R": R, "N": N}[entrada]
    if normalizar_luz:
        from entrenar_cv import normalizar_luz_np
        x = normalizar_luz_np(x[None])[0]
    return cv2.resize(x, (TAM, TAM), interpolation=cv2.INTER_AREA), M, t_masc


def main():
    import keras
    mod = Path(sys.argv[1]); cfg = json.loads((mod.parent / "configuracion.json").read_text(encoding="utf-8"))["args"]
    modelo = keras.models.load_model(mod, compile=False)
    rutas = []
    for a in sys.argv[2:]:
        p = Path(a); rutas += sorted(q for q in p.iterdir() if q.suffix.lower() in (".jpg", ".jpeg", ".png")) if p.is_dir() else [p]
    for r in rutas:
        x, _, tm = preparar(r, cfg["entrada"], cfg.get("normalizar_luz", False))
        t0 = time.perf_counter(); p = modelo.predict(x[None].astype(np.float32), verbose=0)[0]; ti = time.perf_counter() - t0
        k = int(p.argmax())
        aviso = "  (confianza baja: revisar)" if p[k] < UMBRAL_AVISO else ""
        print(f"{r.name}: {CLASES[k]} {p[k]:.1%}{aviso} | " + " | ".join(f"{c} {v:.1%}" for c, v in zip(CLASES, p))
              + f" | máscara {tm * 1000:.0f} ms, modelo {ti * 1000:.0f} ms")


if __name__ == "__main__":
    main()
