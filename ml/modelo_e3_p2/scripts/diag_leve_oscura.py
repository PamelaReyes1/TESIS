"""Diagnóstico de las 79 fotos de leve a oscuras (L_T013-T017): paneles con el racimo a resolución completa,
aclarado SOLO para verlo (CLAHE; el modelo nunca recibe esta versión), junto a Sano oscura y leve iluminada.
Incluye la predicción fuera de pliegue de los 8 experimentos y la entrada exacta de E3 (recorte con máscara v1)."""
import sys
from pathlib import Path
import cv2, numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from comun_nuevo import W, CLASES, caja_cuadrada
D = W / "05_diagnostico"; P = D / "paneles"
part = pd.read_csv(W / "01_particiones/particion_cv4.csv"); part = part[part.excluida.isna()]
ilu = pd.read_csv(W / "00_auditoria/iluminacion_por_toma.csv").set_index("toma")
EXP = ["E1_mnv3_O", "E2_mnv3_R", "E3_mnv3_R_fondo", "E4_mnv3_N_fondo", "E5_effv2_R_fondo", "E6_mnv2_R_fondo", "E7_mnv3_R_fondo_luz", "E7b_mnv3_N_fondo_luz"]
oof = {e: pd.read_csv(W / "03_experimentos/cv" / e / "predicciones_fuera_de_pliegue.csv").set_index("archivo") for e in EXP}
cache = np.load(W / "03_experimentos/cache/dataset.npz", allow_pickle=True); idx = {a: i for i, a in enumerate(cache["archivo"])}

def clahe(rgb):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB); lab[..., 0] = cv2.createCLAHE(3.0, (8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

def recorte_hr(r, lado=300):
    rgb = cv2.cvtColor(cv2.imread(r.ruta), cv2.COLOR_BGR2RGB)
    m = cv2.imread(str(W / "02_mascaras/png2" / (Path(r.archivo).stem + ".png")), 0)
    x1, y1, x2, y2 = caja_cuadrada(m, .05)
    return cv2.resize(clahe(rgb[y1:y2, x1:x2]), (lado, lado), interpolation=cv2.INTER_AREA)

def tile(r, lado=300):
    a = recorte_hr(r, lado); p = oof["E3_mnv3_R_fondo"].loc[r.archivo]
    votos = sum(oof[e].loc[r.archivo, "clase_predicha"] == r.clase for e in EXP)
    t1 = f"{r.toma} {r.fecha_hora[11:16]} real:{r.clase[:10]}"
    t2 = f"E3: A{p['p_Pudricion Alta']:.2f} L{p['p_Pudricion leve']:.2f} S{p['p_Sano']:.2f} | {votos}/8 ok"
    cv2.rectangle(a, (0, 0), (lado, 30), (0, 0, 0), -1)
    for k, t in enumerate((t1, t2)): cv2.putText(a, t, (3, 12 + 14 * k), 0, .38, (255, 255, 255), 1)
    return a

def hoja(df, nombre, cols=6):
    t = [tile(r) for r in df.itertuples()]
    while len(t) % cols: t.append(np.zeros_like(t[0]))
    img = np.vstack([np.hstack(t[i:i + cols]) for i in range(0, len(t), cols)])
    cv2.imwrite(str(P / nombre), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])

oscuras_l = [t for t in ilu.index if t.startswith("L_") and ilu.brillo_mesa[t] <= 45]
oscuras_s = [t for t in ilu.index if t.startswith("S_") and ilu.brillo_mesa[t] <= 45]
L = part[part.toma.isin(oscuras_l)].sort_values("fecha_hora")
# todas las 79 en hojas de 36 (6x6)
for k in range(0, len(L), 36): hoja(L.iloc[k:k + 36], f"leve_oscura_{k // 36 + 1}.jpg")
hoja(part[part.toma.isin(oscuras_s)].groupby("toma").head(2).head(24), "comparacion_sano_oscura.jpg")
hoja(part[(part.clase == "Pudricion leve") & ~part.toma.isin(oscuras_l)].groupby("toma").head(1).head(24), "comparacion_leve_iluminada.jpg")
hoja(part[part.clase == "Pudricion Alta"].groupby("toma").head(2).head(24), "comparacion_alta.jpg")
# tabla de las 79
fil = []
for r in L.itertuples():
    f = dict(archivo=r.archivo, toma=r.toma, fecha_hora=r.fecha_hora, brillo_racimo=round(r.brillo_racimo, 1), brillo_mesa=round(r.brillo_mesa, 1))
    for e in EXP:
        o = oof[e].loc[r.archivo]; f[f"{e}_pred"] = o.clase_predicha; f[f"{e}_p_leve"] = round(o["p_Pudricion leve"], 3)
    fil.append(f)
t = pd.DataFrame(fil); t.to_csv(D / "leve_oscura_79.csv", index=False, encoding="utf-8-sig")
print("fotos", len(t), "tomas", t.toma.value_counts().sort_index().to_dict())
print("aciertos por experimento:", {e: int((t[f"{e}_pred"] == "Pudricion leve").sum()) for e in EXP})
print("p_leve mediana E3:", t["E3_mnv3_R_fondo_p_leve"].median(), "max", t["E3_mnv3_R_fondo_p_leve"].max())
# Entrada exacta de E3 para 12 de ellas frente a 12 sanas oscuras (sin aclarar: lo que ve el modelo)
sel = [idx[a] for a in L.archivo.iloc[::7]][:12] + [idx[a] for a in part[part.toma.isin(oscuras_s)].archivo.iloc[::12]][:12]
ent = [cv2.resize(cache["R_v1"][i], (192, 192)) for i in sel]
cv2.imwrite(str(P / "entrada_exacta_E3_leve_oscura_fila1_2_vs_sano_oscura_fila3_4.jpg"),
            cv2.cvtColor(np.vstack([np.hstack(ent[i:i + 6]) for i in range(0, 24, 6)]), cv2.COLOR_RGB2BGR))
