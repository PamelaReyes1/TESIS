"""Paneles comparativos + Grad-CAM (EfficientNetB0, última capa convolucional 7x7x1280).

Lee la caché de evaluar_variantes.py (las MISMAS entradas 224x224 evaluadas).
Grad-CAM es una herramienta de diagnóstico: no prueba que el modelo haya visto una lesión.
"""
import json, os, sys, hashlib
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

D = Path(sys.argv[1])
MAX = int(os.environ.get("MAX_PANELES", "260"))
import os  # noqa: E402
SRV = Path(os.environ["UVAS_FASTAPI_DIR"])  # copia local de servicio-ia-uvas
MODELO = SRV / "models/modelo_ganador.keras"
CLASES = json.loads((SRV / "models/metadata_modelo_ganador.json").read_text(encoding="utf-8"))["clases"]
CORTO = {"Pudricion Alta": "P. alta", "Pudricion leve": "P. leve", "Sano": "Sano"}

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import tensorflow as tf

h0 = hashlib.sha256(MODELO.read_bytes()).hexdigest()
modelo = tf.keras.models.load_model(str(MODELO), compile=False)
base = modelo.get_layer("efficientnetb0")
i_base = [l.name for l in modelo.layers].index("efficientnetb0")
cabeza = modelo.layers[i_base + 1:]
print("cabeza:", [l.name for l in cabeza])


def gradcam(x, clase):
    x = tf.convert_to_tensor(x[None].astype(np.float32))
    with tf.GradientTape() as tape:
        f = base(x, training=False)
        tape.watch(f)
        h = f
        for l in cabeza:
            h = l(h, training=False)
        s = h[:, clase]
    g = tape.gradient(s, f)[0].numpy()
    f = f[0].numpy()
    w = g.mean(axis=(0, 1))
    cam = np.maximum((f * w).sum(-1), 0)
    cam = cam / cam.max() if cam.max() > 0 else cam
    cam = np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize((224, 224), Image.BILINEAR)) / 255.
    return cam, h[0].numpy()


c = np.load(D / "_cache_entradas.npz")
rutas = json.loads((D / "_rutas.json").read_text(encoding="utf-8"))
y = c["y"]
P = {k[2:]: c[k] for k in c.files if k.startswith("p_")}
pred_sg, pred_gc = P["sin_grabcut"].argmax(1), P["con_grabcut"].argmax(1)

# Comprobación: la cabeza reconstruida reproduce la salida del modelo.
_, chk = gradcam(c["sg"][0], 0)
assert np.allclose(chk, P["sin_grabcut"][0], atol=5e-3)  # diferencias numéricas GPU-lote / ejecución individual, (chk, P["sin_grabcut"][0])

sel = []
if (y < 0).all():  # fotos sin etiqueta: panel para todas, agrupadas por acuerdo entre métodos
    sel = [(i, "coinciden_metodos" if pred_sg[i] == pred_gc[i] else "difieren_metodos") for i in range(len(y))]
for i in range(len(y) if (y >= 0).all() else 0):
    e_sg, e_gc = pred_sg[i] != y[i], pred_gc[i] != y[i]
    if e_sg or e_gc:
        cat = ("fallan_ambas" if e_sg and e_gc else "solo_falla_sin_grabcut" if e_sg else "solo_falla_con_grabcut")
        sel.append((i, cat))
rng = np.random.default_rng(0)
for k in (range(len(CLASES)) if (y >= 0).all() else []):
    ok = [i for i in range(len(y)) if y[i] == k and pred_sg[i] == y[i] and pred_gc[i] == y[i]]
    for i in rng.choice(ok, min(4, len(ok)), replace=False) if ok else []:
        sel.append((int(i), "aciertan_ambas_referencia"))
sel = sel[:MAX]

resumen = []
for n, (i, cat) in enumerate(sel, 1):
    sg, gc, mk = c["sg"][i], c["gc"][i], c["mask"][i]
    cam_sg, _ = gradcam(sg, int(pred_sg[i]))
    cam_gc, _ = gradcam(gc, int(pred_gc[i]))
    # Fracción de la "atención" de Grad-CAM que cae fuera del racimo (según la máscara GrabCut no aplica a SG):
    # para SG se mide la fracción en el marco gris del letterbox y en el 15 % exterior de la imagen.
    borde = np.ones((224, 224), bool); borde[34:190, 34:190] = False
    gris = np.all(np.abs(sg.astype(int) - 127) <= 2, axis=-1)
    frac_borde_sg = float(cam_sg[borde].sum() / max(cam_sg.sum(), 1e-9))
    frac_gris_sg = float(cam_sg[gris].sum() / max(cam_sg.sum(), 1e-9))
    frac_fuera_gc = float(cam_gc[mk == 0].sum() / max(cam_gc.sum(), 1e-9))
    orig = Image.open(rutas[i]).convert("RGB")

    fig, ax = plt.subplots(2, 4, figsize=(17, 8.2))
    real = CLASES[y[i]] if y[i] >= 0 else "SIN ETIQUETA"
    fig.suptitle(f"{Path(rutas[i]).name}  |  REAL: {real}  |  SIN GrabCut: {CLASES[pred_sg[i]]} "
                 f"({P['sin_grabcut'][i].max()*100:.1f} %)  |  CON GrabCut: {CLASES[pred_gc[i]]} "
                 f"({P['con_grabcut'][i].max()*100:.1f} %)", fontsize=11, fontweight="bold")
    paneles = [(orig, "1. Original"), (sg, "2. Entrada SIN GrabCut 224x224"), (gc, "3. Entrada CON GrabCut 224x224"),
               (mk * 255, "4. Mascara GrabCut")]
    for a, (im, t) in zip(ax[0], paneles):
        a.imshow(im, cmap="gray" if t.startswith("4") else None); a.set_title(t, fontsize=10); a.axis("off")
    ax[1, 0].imshow(sg); ax[1, 0].imshow(cam_sg, cmap="jet", alpha=.45)
    ax[1, 0].set_title(f"5/7. Grad-CAM SIN GrabCut ({CORTO[CLASES[pred_sg[i]]]})\nborde 15 %: {frac_borde_sg*100:.0f} % | marco gris: {frac_gris_sg*100:.0f} %", fontsize=9)
    ax[1, 1].imshow(gc); ax[1, 1].imshow(cam_gc, cmap="jet", alpha=.45)
    ax[1, 1].set_title(f"6/7. Grad-CAM CON GrabCut ({CORTO[CLASES[pred_gc[i]]]})\nfuera de la mascara: {frac_fuera_gc*100:.0f} %", fontsize=9)
    ax[1, 0].axis("off"); ax[1, 1].axis("off")
    ax[1, 2].remove(); ax[1, 3].remove()
    b = fig.add_subplot(2, 2, 4)
    xs = np.arange(len(CLASES)); w = .2
    for j, (k, col) in enumerate([("sin_grabcut", "#1f77b4"), ("sin_grabcut_tta", "#9ecae1"),
                                  ("con_grabcut", "#d62728"), ("con_grabcut_tta", "#fc9272")]):
        b.bar(xs + (j - 1.5) * w, P[k][i] * 100, w, label=k.replace("_", " "), color=col)
    b.set_xticks(xs); b.set_xticklabels([("★ " if k == y[i] else "") + CLASES[k] for k in range(len(CLASES))])
    b.set_ylim(0, 100); b.set_ylabel("%"); b.legend(fontsize=8); b.set_title("8. Probabilidades (★ = clase real)", fontsize=10)
    fig.text(.5, .005, "Grad-CAM es una herramienta de diagnostico; no demuestra que el modelo haya reconocido una lesion.",
             ha="center", fontsize=8, style="italic")
    destino = D / "visualizaciones" / cat
    destino.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino / f"{n:03d}_real_{real.replace(' ', '_')}_{Path(rutas[i]).stem}.png", dpi=80, bbox_inches="tight")
    plt.close(fig)
    resumen.append({"archivo": Path(rutas[i]).name, "categoria": cat, "real": real,
                    "pred_sin_grabcut": CLASES[pred_sg[i]], "pred_con_grabcut": CLASES[pred_gc[i]],
                    "gradcam_sg_frac_borde": round(frac_borde_sg, 3), "gradcam_sg_frac_marco_gris": round(frac_gris_sg, 3),
                    "gradcam_gc_frac_fuera_mascara": round(frac_fuera_gc, 3)})
    if n % 25 == 0:
        print(n, "paneles", flush=True)

import csv
with open(D / "visualizaciones" / "resumen_gradcam.csv", "w", newline="", encoding="utf-8-sig") as fh:
    w = csv.DictWriter(fh, fieldnames=list(resumen[0].keys())); w.writeheader(); w.writerows(resumen)
agg = {}
for cat in sorted({r["categoria"] for r in resumen}):
    rs = [r for r in resumen if r["categoria"] == cat]
    agg[cat] = {"n": len(rs), **{k: float(np.median([r[k] for r in rs])) for k in
                                 ("gradcam_sg_frac_borde", "gradcam_sg_frac_marco_gris", "gradcam_gc_frac_fuera_mascara")}}
(D / "visualizaciones" / "resumen_gradcam.json").write_text(json.dumps(agg, indent=2, ensure_ascii=False), encoding="utf-8")
assert hashlib.sha256(MODELO.read_bytes()).hexdigest() == h0
print("OK paneles:", len(resumen), json.dumps(agg, indent=1, ensure_ascii=False))
