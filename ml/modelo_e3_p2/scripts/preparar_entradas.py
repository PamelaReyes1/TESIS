"""Prepara la caché de entradas (256 px) y verifica las particiones ANTES de entrenar.
Para cada foto: O (completa), R (recorte del racimo), N (fondo neutro) con máscara v2 (modelo de mesa, solo
entrenamiento) y con máscara v1 (método aplicable en producción, usado para EVALUAR). Banco de fondos para la
sustitución controlada (mesas vacías de las 3 sesiones + fondos sintéticos). Nada se aumenta aquí."""
import json, sys
from multiprocessing import get_context
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from comun_nuevo import W, CLASES, variantes, mascara_sin_fondo_de_sesion, TAM_CACHE  # noqa

def una(r):
    import cv2
    cv2.setNumThreads(1)
    bgr = cv2.imread(r["ruta"]); rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    out = {}
    if r.get("png2"):
        m2 = cv2.imread(r["png2"], 0); out["v2"] = variantes(rgb, m2)
    m1 = mascara_sin_fondo_de_sesion(bgr); out["v1"] = variantes(rgb, m1)
    return out

def main():
    df = pd.read_csv(W / "01_particiones/particion_cv4.csv")
    df = df[df.excluida.isna() | (df.excluida == "")].reset_index(drop=True)
    df["png2"] = [str(W / "02_mascaras/png2" / (Path(a).stem + ".png")) for a in df.archivo]
    ext = pd.read_csv(W / "01_particiones/conjunto_externo.csv"); ext = ext[ext.incluida].reset_index(drop=True)
    with get_context("spawn").Pool(10) as p:
        R = p.map(una, df[["ruta", "png2"]].to_dict("records"), chunksize=8)
        E = p.map(una, [{"ruta": x, "png2": ""} for x in ext.ruta], chunksize=2)
    C = W / "03_experimentos/cache"; C.mkdir(parents=True, exist_ok=True)
    y = df.clase.map(CLASES.index).values
    np.savez_compressed(C / "dataset.npz", y=y, pliegue=df.pliegue.values, toma=df.toma.values, archivo=df.archivo.values,
                        **{f"{v}_{k}": np.stack([r[k][i] for r in R]) for k in ("v1", "v2") for i, v in enumerate("ORNM")})
    np.savez_compressed(C / "externo.npz", y=ext.clase.map(CLASES.index).values, image_id=ext.image_id.values, grupo=ext.grupo.astype(str).values,
                        **{f"{v}_v1": np.stack([r["v1"][i] for r in E]) for i, v in enumerate("ORNM")})
    # banco de fondos (sin uvas): recortes aleatorios de las 3 mesas vacías + sintéticos
    import cv2
    rng = np.random.default_rng(7); banco = []
    for f in sorted((W / "02_mascaras/fondos").glob("mesa_vacia_*.jpg")):
        mesa = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB); h, w = mesa.shape[:2]
        for _ in range(30):
            l = int(rng.uniform(.35, .9) * h); x, yy = rng.integers(0, w - l), rng.integers(0, h - l)
            banco.append(cv2.resize(mesa[yy:yy + l, x:x + l], (TAM_CACHE, TAM_CACHE), interpolation=cv2.INTER_AREA))
    for _ in range(30):
        c = rng.integers(20, 235, 3); g = np.linspace(0, 1, TAM_CACHE)[None, :, None] * rng.uniform(-40, 40, 3)
        ruido = cv2.GaussianBlur(rng.normal(0, rng.uniform(3, 25), (TAM_CACHE, TAM_CACHE, 3)), (0, 0), rng.uniform(1, 8))
        banco.append(np.clip(c + g + ruido, 0, 255).astype(np.uint8))
    np.savez_compressed(C / "banco_fondos.npz", banco=np.stack(banco))
    # ---- verificaciones de partición
    inv = pd.read_csv(W / "00_auditoria/inventario_dataset.csv").set_index("archivo")
    ver = {}
    ver["toma_en_un_solo_pliegue"] = bool((df.groupby("toma").pliegue.nunique() == 1).all())
    ver["sha256_unicos"] = bool(inv.sha256.is_unique)
    hs = {a: int(inv.loc[a, "phash"], 16) for a in df.archivo}
    pares = 0
    for c, d in df.groupby("clase"):
        a = d.archivo.values; p = d.pliegue.values
        for i in range(len(a)):
            for j in range(i + 1, len(a)):
                if p[i] != p[j] and bin(hs[a[i]] ^ hs[a[j]]).count("1") <= 4: pares += 1
    ver["pares_casi_identicos_phash_le4_entre_pliegues"] = pares
    ver["externas_en_dataset"] = int(len(set(ext.sha256) & set(inv.sha256)))
    ver["fotos"] = int(len(df)); ver["externas"] = int(len(ext)); ver["banco_fondos"] = len(banco)
    ver["fotos_por_pliegue_clase"] = df.groupby(["pliegue", "clase"]).size().unstack().to_dict()
    (C / "verificacion_particiones.json").write_text(json.dumps(ver, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps(ver, indent=1, ensure_ascii=False, default=str))

if __name__ == "__main__":
    main()
