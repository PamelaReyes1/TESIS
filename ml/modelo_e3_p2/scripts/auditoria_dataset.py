"""Fase 1 del modelo nuevo: auditoría de la carpeta dataset (solo lectura). No usa el modelo anterior."""
import hashlib, json, re, sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np, pandas as pd, cv2

from comun_nuevo import PT  # noqa: E402
DS = PT / "dataset"
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
PAT = re.compile(r"uva_(\d{4}-\d{2}-\d{2})_(\d{2})-(\d{2})-(\d{2})_(\d+)\.jpg$", re.I)

def phash(g):
    d = cv2.dct(np.float32(cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA)))[:8, :8]
    return int("".join("1" if v else "0" for v in (d > np.median(d.ravel()[1:])).ravel()), 2)

def ham(a, b): return bin(a ^ b).count("1")

def fila(p):
    b = p.read_bytes(); arr = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
    m = PAT.search(p.name)
    r = dict(clase=p.parent.name, archivo=p.name, ruta=str(p), bytes=len(b), sha256=hashlib.sha256(b).hexdigest(),
             decodifica=arr is not None,
             fecha_hora=datetime.strptime(f"{m[1]} {m[2]}:{m[3]}:{m[4]}", "%Y-%m-%d %H:%M:%S") if m else None)
    if arr is None: return r, None
    h, w = arr.shape[:2]; g = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY); hsv = cv2.cvtColor(arr, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    borde = np.ones((h, w), bool); bh, bw = int(h * .12), int(w * .12); borde[bh:h - bh, bw:w - bw] = False
    madera = (H >= 5) & (H <= 24) & (S >= 60) & (V >= 50) & (V <= 235)     # marrón/anaranjado (heurística)
    verde_uva = (H >= 25) & (H <= 85) & (S >= 45) & (V >= 50)
    oscuro = V < 40
    r.update(ancho=w, alto=h, brillo=float(g.mean()), contraste=float(g.std()),
             nitidez_lap=float(cv2.Laplacian(g, cv2.CV_64F).var()),
             subexpuesta=float((g < 15).mean()), sobreexpuesta=float((g > 245).mean()),
             saturacion=float(S.mean()), r=float(arr[..., 2].mean()), g=float(arr[..., 1].mean()), b=float(arr[..., 0].mean()),
             madera_borde=float(madera[borde].mean()), madera_total=float(madera.mean()),
             oscuro_borde=float(oscuro[borde].mean()), verde_centro=float(verde_uva[~borde].mean()),
             blanco_borde=float(((S < 40) & (V > 170))[borde].mean()),
             phash=f"{phash(g):016x}")
    return r, cv2.resize(g, (64, 48), interpolation=cv2.INTER_AREA).astype(np.float32) / 255

def main():
    fotos = sorted(DS.rglob("*"), key=lambda p: (p.parent.name, p.name))
    otros = [str(p) for p in fotos if p.is_file() and p.suffix.lower() not in (".jpg", ".jpeg")]
    fotos = [p for p in fotos if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg")]
    filas, mini = [], {}
    for p in fotos:
        r, mm = fila(p); filas.append(r); mini[r["archivo"]] = mm
    df = pd.DataFrame(filas).sort_values(["clase", "fecha_hora"]).reset_index(drop=True)
    # consecutivas
    df["delta_s"] = df.groupby("clase").fecha_hora.diff().dt.total_seconds()
    dif = [np.nan]
    for i in range(1, len(df)):
        a, b = df.loc[i - 1], df.loc[i]
        dif.append(np.nan if a.clase != b.clase else float(np.abs(mini[a.archivo] - mini[b.archivo]).mean()))
    df["dif_prev"] = dif
    # duplicados exactos
    df["dup_exacto_de"] = df.sha256.map(df.groupby("sha256").archivo.first()).where(df.sha256.duplicated(keep=False), "")
    # escenas: cambio de toma si salto temporal > 120 s o cambio visual > umbral
    UMBRAL = float(np.nanpercentile(df.dif_prev, 97))
    UMBRAL = max(UMBRAL, .04)
    nueva = df.delta_s.isna() | (df.delta_s > 120) | (df.dif_prev > UMBRAL)
    df["escena"] = (nueva.cumsum()).astype(int)
    df["escena"] = df.clase.str[:4].str.replace(" ", "") + "_E" + df.escena.astype(str).str.zfill(3)
    # grupos visuales: unión de escenas enlazadas por pHash (hamming <= 6) aunque no sean consecutivas
    hs = [int(h, 16) for h in df.phash]; par = list(range(len(df)))
    def f(x):
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    for c, idx in df.groupby("clase").groups.items():
        idx = list(idx)
        for i in idx:
            for j in idx:
                if j > i and ham(hs[i], hs[j]) <= 6: par[f(i)] = f(j)
    # además todas las fotos de una misma escena juntas
    for _, idx in df.groupby("escena").groups.items():
        idx = list(idx)
        for j in idx[1:]: par[f(idx[0])] = f(j)
    raiz = [f(i) for i in range(len(df))]
    mapa = {r: k for k, r in enumerate(dict.fromkeys(raiz))}
    df["grupo_visual"] = [f"{df.clase[i][:4].replace(' ', '')}_G{mapa[r]:03d}" for i, r in enumerate(raiz)]
    pares_entre = sum(ham(hs[i], hs[j]) <= 6 for i in range(len(df)) for j in range(i + 1, len(df)) if df.clase[i] != df.clase[j])
    # calidad
    q = df.nitidez_lap
    df["borrosa"] = q < q.quantile(.05)
    df["exposicion_extrema"] = (df.subexpuesta > .5) | (df.sobreexpuesta > .2) | (df.brillo < 25)
    df.to_csv(OUT / "inventario_dataset.csv", index=False, encoding="utf-8-sig")
    res = dict(
        fecha=datetime.now().isoformat(timespec="seconds"), carpeta=str(DS), archivos_no_jpg=otros,
        fotos_por_clase=df.clase.value_counts().to_dict(), decodifican=int(df.decodifica.sum()),
        resoluciones=df.groupby(["ancho", "alto"]).size().rename("n").reset_index().to_dict("records"),
        duplicados_exactos=int((df.dup_exacto_de != "").sum()),
        intervalo=df.groupby("clase").fecha_hora.agg(["min", "max"]).astype(str).to_dict("index"),
        delta_mediana_s=df.groupby("clase").delta_s.median().to_dict(),
        saltos_mayores_120s=df[df.delta_s > 120].groupby("clase").size().to_dict(),
        umbral_cambio_escena=UMBRAL,
        escenas_por_clase=df.groupby("clase").escena.nunique().to_dict(),
        grupos_visuales_por_clase=df.groupby("clase").grupo_visual.nunique().to_dict(),
        fotos_por_grupo=df.groupby("clase").grupo_visual.value_counts().groupby(level=0).describe()[["min", "50%", "max"]].to_dict("index"),
        pares_phash_le6_entre_clases=int(pares_entre),
        mediana_dif_consecutiva=float(df.dif_prev.median()),
        borrosas_p5=df[df.borrosa].groupby("clase").size().to_dict(),
        exposicion_extrema=df[df.exposicion_extrema].groupby("clase").size().to_dict(),
        medias_por_clase=df.groupby("clase")[["brillo", "contraste", "nitidez_lap", "saturacion", "r", "g", "b", "madera_borde",
                                               "madera_total", "oscuro_borde", "blanco_borde", "verde_centro"]].mean().round(4).to_dict("index"),
        fotos_con_madera_borde_gt20=df[df.madera_borde > .2].groupby("clase").size().to_dict(),
    )
    (OUT / "resumen_auditoria.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps(res, indent=1, ensure_ascii=False, default=str))

if __name__ == "__main__":
    main()
