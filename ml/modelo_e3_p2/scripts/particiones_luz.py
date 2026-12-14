"""Partición P2 (11/12/2026): corrige un defecto de diseño de particion_cv4 (P1).
En P1 las 5 tomas de leve a oscuras (L_T013-T017, 79 fotos) caían TODAS en el pliegue 1, y la Sano oscura en 3-4:
ningún modelo se entrenó con 'leve oscura' antes de evaluarse con ella, así que C2 medía una combinación jamás vista.
P2 reparte por separado las tomas oscuras y las iluminadas de leve y Sano en bloques contiguos entre los 4 pliegues.
Alta y la exclusión de A_T010 no cambian. Unidad mínima: la toma. P1 se conserva intacta."""
import hashlib, json
from pathlib import Path
import numpy as np, pandas as pd
from comun_nuevo import W  # noqa: E402
df = pd.read_csv(W / "01_particiones/particion_cv4.csv")
ilu = pd.read_csv(W / "00_auditoria/iluminacion_por_toma.csv").set_index("toma")
df["oscura"] = df.toma.map(lambda t: bool(ilu.brillo_mesa[t] <= 45))
asig = df[df.clase == "Pudricion Alta"].groupby("toma").pliegue.first().to_dict()
def bloques(tomas_tam, k=4):
    """tomas en orden temporal -> k bloques contiguos con tamaños lo más parecidos posible (programación dinámica)."""
    t = list(tomas_tam.index); s = tomas_tam.values.astype(float); n = len(t); obj = s.sum() / k
    if n <= k: return {x: i + 1 for i, x in enumerate(t)}
    cum = np.r_[0, np.cumsum(s)]; INF = 1e18
    C = np.full((k + 1, n + 1), INF); B = np.zeros((k + 1, n + 1), int); C[0, 0] = 0
    for j in range(1, k + 1):
        for i in range(j, n + 1):
            for m in range(j - 1, i):
                v = C[j - 1, m] + (cum[i] - cum[m] - obj) ** 2
                if v < C[j, i]: C[j, i], B[j, i] = v, m
    cortes, i = [], n
    for j in range(k, 0, -1): m = B[j, i]; cortes.append((m, i)); i = m
    out = {}
    for j, (a, b) in enumerate(reversed(cortes)):
        for x in t[a:b]: out[x] = j + 1
    return out
for c in ("Pudricion leve", "Sano"):
    for osc in (True, False):
        sub = df[(df.clase == c) & (df.oscura == osc) & (df.excluida.isna())]
        tam = sub.groupby("toma").size().sort_index()
        b = bloques(tam)
        if c == "Sano" and osc: b = {t: 5 - v for t, v in b.items()}  # sin efecto en el equilibrio; orden inverso al de leve
        asig.update(b)
df["pliegue_P1"] = df.pliegue; df["pliegue"] = df.toma.map(asig)
assert df.pliegue.notna().all()
df.to_csv(W / "01_particiones/particion_cv4_luz.csv", index=False, encoding="utf-8-sig")
usa = df[df.excluida.isna()]
h = hashlib.sha256(df[["archivo", "pliegue", "excluida"]].to_csv(index=False).encode()).hexdigest()
tab = pd.crosstab([usa.clase, usa.oscura], usa.pliegue)
assert (usa.groupby("toma").pliegue.nunique() == 1).all()
res = dict(sha256_particion=h, motivo=__doc__, fotos_por_clase_luz_y_pliegue={f"{a}|{'oscura' if b else 'iluminada'}": r.to_dict() for (a, b), r in tab.iterrows()},
           tomas_por_pliegue={int(k): sorted(v) for k, v in usa.groupby("pliegue").toma.unique().items()})
(W / "01_particiones/particion_cv4_luz.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=int), encoding="utf-8")
print(tab); print(usa.groupby(["pliegue", "clase"]).toma.nunique().unstack()); print("sha256", h[:12])
