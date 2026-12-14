"""Paso 2: pruebas N0/N1/N2/S1/S2/M1 con el modelo ORIGINAL (solo lectura), atribución y paneles.
Uso: python paso2_pruebas.py <carpeta_fase1>   (requiere el paso 1)"""
import csv, json, os, sys, time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from comun import (CLASES, EXT, MODELO, a640, ajustar, cargar_modelo, entrada_desde_mascara, entrada_produccion,
                   fondo_inpaint, leer_csv, pegar, predecir, proyectar, resolver_externa, rgb_from_path, sha)  # noqa

D = Path(sys.argv[1])
N_POR_CLASE = int(os.environ.get("N_POR_CLASE", "50"))
VERDE = np.array([60, 140, 60], np.uint8)
VARS = ["N0_produccion", "N1_gris", "N1_negro", "N1_blanco", "N1_desenfoque", "N1p_foto_fondo_gris",
        "N2a_solo_fondo_inpaint", "N2b_racimo_tapado_gris", "S1_donante_1", "S1_donante_2", "S1_control_misma_clase",
        "S2_ext_1", "S2_ext_2", "S2_ext_3", "S2_ext_4", "S2_verde"]


def mask(id_, suf):
    import cv2
    p = D / "mascaras" / f"{id_}_{suf}.png"
    return cv2.imread(str(p), 0) if p.exists() else None


def valida(r):
    """Máscara utilizable: v3 solo si se refinó (sin madera); externas salvo la captura de pantalla de Grad-CAM."""
    if r["ok_racimo"] != "True" or "gradcam" in r["ruta"].lower():
        return False
    return r["fuente"] != "v3" or r.get("refinado") == "refinado"


def seleccionar(idx):
    """v3 holdout (test + reserva): N_POR_CLASE por clase repartidos entre grupos (ronda por grupo). + externas."""
    rng = np.random.default_rng(42)
    sel = []
    for c in CLASES:
        por_g = defaultdict(list)
        for r in idx:
            if r["fuente"] == "v3" and r["particion"] in ("test", "reserva_manual") and r["clase"] == c and valida(r):
                por_g[r["grupo"]].append(r)
        for v in por_g.values():
            rng.shuffle(v)
        gs = sorted(por_g); k = 0
        while len([s for s in sel if s["clase"] == c and s["fuente"] == "v3"]) < N_POR_CLASE and any(por_g.values()):
            g = gs[k % len(gs)]; k += 1
            if por_g[g]:
                sel.append(por_g[g].pop())
    sel += [r for r in idx if r["fuente"] == "externa" and valida(r)][:int(os.environ.get("MAX_EXT", "999"))]
    return sel


def fondos_externos(n=4):
    """Fotos externas etiquetadas 'No contiene uvas' (fondos reales nunca vistos)."""
    rs = [r for r in leer_csv(EXT) if r["etiqueta"] == "No contiene uvas"]
    rng = np.random.default_rng(7)
    out = []
    for i in rng.permutation(len(rs)):
        p = resolver_externa(rs[i]["image_path"])
        if p:
            out.append(p)
        if len(out) == n:
            break
    return out


def trabajo(arg):
    import cv2
    cv2.setNumThreads(1)
    f, donantes, ctrl, ext_fondos = arg
    comp = a640(rgb_from_path(f["ruta"]))
    mr = mask(f["id"], "racimo2")
    X, info = {}, {}
    x0, m0_224, caja0, mp = entrada_produccion(comp)
    X["N0_produccion"] = x0
    info["caja0"] = caja0
    info["racimo_en_N0"] = proyectar(mr, caja0) if caja0 else None
    info["madera_en_N0"] = proyectar(((mp > 0) & ~(mr > 0)).astype(np.uint8) * 255, caja0) if caja0 else None
    info["frac_prod_fuera_racimo"] = float(((mp > 0) & ~(mr > 0)).sum() / max((mp > 0).sum(), 1)) if mp is not None else None
    for nom, fondo in (("N1_gris", 127), ("N1_negro", 0), ("N1_blanco", 255), ("N1_desenfoque", cv2.GaussianBlur(comp, (0, 0), 25))):
        X[nom], m224, _ = entrada_desde_mascara(comp, mr, fondo)
        if nom == "N1_gris":
            info["racimo_en_N1"] = m224
    gris = np.full_like(comp, 127)
    X["N1p_foto_fondo_gris"] = entrada_produccion(pegar(comp, mr, gris))[0]
    X["N2a_solo_fondo_inpaint"] = entrada_produccion(fondo_inpaint(comp, mr))[0]
    X["N2b_racimo_tapado_gris"] = entrada_produccion(pegar(gris, mr, comp))[0]
    for nom, (ruta_d, id_d) in zip(["S1_donante_1", "S1_donante_2", "S1_control_misma_clase"], donantes + [ctrl]):
        cd = a640(rgb_from_path(ruta_d))
        fondo_d = ajustar(fondo_inpaint(cd, mask(id_d, "racimo2")), comp.shape)
        X[nom] = entrada_produccion(pegar(comp, mr, fondo_d))[0]
    for j, ruta_e in enumerate(ext_fondos, 1):
        X[f"S2_ext_{j}"] = entrada_produccion(pegar(comp, mr, ajustar(a640(rgb_from_path(ruta_e)), comp.shape)))[0]
    X["S2_verde"] = entrada_produccion(pegar(comp, mr, np.broadcast_to(VERDE, comp.shape).copy()))[0]
    return X, info


def gradcam_factory(modelo):
    import tensorflow as tf
    base = modelo.get_layer("efficientnetb0")
    cabeza = modelo.layers[[l.name for l in modelo.layers].index("efficientnetb0") + 1:]

    def gradcam(x, clase):
        from PIL import Image
        t = tf.convert_to_tensor(x[None].astype(np.float32))
        with tf.GradientTape() as tape:
            f = base(t, training=False); tape.watch(f); h = f
            for l in cabeza:
                h = l(h, training=False)
            s = h[:, clase]
        g = tape.gradient(s, f)[0].numpy(); f = f[0].numpy()
        cam = np.maximum((f * g.mean(axis=(0, 1))).sum(-1), 0)
        cam = cam / cam.max() if cam.max() > 0 else cam
        return np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize((224, 224), Image.BILINEAR)) / 255.
    return gradcam


def oclusion(modelo, x, clase, parche=32, paso=16):
    """Caída de la probabilidad de 'clase' al tapar cada parche con gris 127 (sin TTA)."""
    pos = [(i, j) for i in range(0, 224 - parche + 1, paso) for j in range(0, 224 - parche + 1, paso)]
    lote = np.repeat(x[None].astype(np.float32), len(pos), 0)
    for k, (i, j) in enumerate(pos):
        lote[k, i:i + parche, j:j + parche] = 127
    base_p = float(modelo.predict(x[None].astype(np.float32), verbose=0)[0, clase])
    p = modelo.predict(lote, batch_size=64, verbose=0)[:, clase]
    mapa = np.zeros((224, 224)); cnt = np.zeros((224, 224))
    for k, (i, j) in enumerate(pos):
        mapa[i:i + parche, j:j + parche] += max(base_p - p[k], 0); cnt[i:i + parche, j:j + parche] += 1
    return mapa / np.maximum(cnt, 1)


def frac_en(mapa, m):
    return float(mapa[m].sum() / max(mapa.sum(), 1e-9)) if m is not None else None


def main():
    h0 = sha(MODELO)
    idx = leer_csv(D / "indice_mascaras.csv")
    sel = seleccionar(idx)
    v3h = [r for r in idx if r["fuente"] == "v3" and r["particion"] in ("test", "reserva_manual") and valida(r)]
    rng = np.random.default_rng(1)
    ext_fondos = fondos_externos()
    args = []
    for f in sel:
        otras = [c for c in CLASES if c != f["clase"]]
        don = []
        for c in otras:
            cand = [r for r in v3h if r["clase"] == c]
            d = cand[rng.integers(len(cand))]; don.append((d["ruta"], d["id"]))
        cand = [r for r in v3h if r["clase"] == f["clase"] and r["grupo"] != f["grupo"]] or [r for r in v3h if r["clase"] == f["clase"]]
        c = cand[rng.integers(len(cand))]
        args.append((f, don, (c["ruta"], c["id"]), ext_fondos))
        f["donante_1_clase"], f["donante_2_clase"] = otras
    print(f"Seleccion: {Counter((f['fuente'], f['clase']) for f in sel)} | fondos externos: {[Path(p).name for p in ext_fondos]}", flush=True)
    t0 = time.time()
    with Pool(11) as p:
        R = p.map(trabajo, args, chunksize=1)
    print(f"Composiciones + GrabCut: {time.time() - t0:.0f}s", flush=True)

    modelo = cargar_modelo()
    P = {v: predecir(modelo, np.stack([r[0][v] for r in R])) for v in VARS}
    y = np.array([CLASES.index(f["clase"]) for f in sel])
    fuente = np.array([f["fuente"] for f in sel])
    p0 = P["N0_produccion"].argmax(1)

    # ---------- Tabla por foto: clase predicha + 3 probabilidades por variante ----------
    with open(D / "tabla_pruebas_fondo.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        cab = ["id", "archivo", "fuente", "clase_real", "etiqueta_estado", "grupo", "donante_1_clase", "donante_2_clase", "frac_mascara_prod_fuera_racimo"]
        for v in VARS:
            cab += [f"{v}_pred", f"{v}_conf"] + [f"{v}_p_{c}" for c in CLASES]
        w.writerow(cab)
        for i, f in enumerate(sel):
            fila = [f["id"], Path(f["ruta"]).name, f["fuente"], f["clase"], f["etiqueta_estado"], f["grupo"], f["donante_1_clase"],
                    f["donante_2_clase"], R[i][1]["frac_prod_fuera_racimo"]]
            for v in VARS:
                k = int(P[v][i].argmax()); fila += [CLASES[k], round(float(P[v][i, k]), 4)] + [round(float(x), 4) for x in P[v][i]]
            w.writerow(fila)

    # ---------- Métricas ----------
    res = {"modelo_sha256": h0, "n": {f"{a}|{b}": n for (a, b), n in Counter((f["fuente"], f["clase"]) for f in sel).items()},
           "fondos_externos": [Path(p).name for p in ext_fondos], "por_fuente": {}}
    for fu in ("v3", "externa"):
        s = fuente == fu
        if not s.any():
            continue
        r = {}
        for v in VARS:
            pv = P[v][s].argmax(1); conf = P[v][s].max(1)
            d = {"accuracy": round(float((pv == y[s]).mean()), 4),
                 "igual_que_N0_pct": round(float((pv == p0[s]).mean() * 100), 1),
                 "confianza_media": round(float(conf.mean()), 3), "conf_>=0.8_pct": round(float((conf >= .8).mean() * 100), 1),
                 "distribucion_pred": {CLASES[k]: int((pv == k).sum()) for k in range(3)}}
            por_clase = {}
            for k, c in enumerate(CLASES):
                m = y[s] == k
                if m.any():
                    por_clase[c] = {"recall": round(float((pv[m] == k).mean()), 3), "pred": {CLASES[j]: int((pv[m] == j).sum()) for j in range(3)}}
            d["por_clase_real"] = por_clase
            if v.startswith("S1_donante"):
                col = "donante_1_clase" if v.endswith("1") else "donante_2_clase"
                dc = np.array([CLASES.index(f[col]) for f, ss in zip(sel, s) if ss])
                d["sigue_al_donante_pct"] = round(float((pv == dc).mean() * 100), 1)
                d["sigue_al_donante_por_clase_donante"] = {CLASES[k]: round(float((pv[dc == k] == k).mean() * 100), 1) for k in range(3) if (dc == k).any()}
            r[v] = d
        S = ["S1_donante_1", "S1_donante_2", "S1_control_misma_clase", "S2_ext_1", "S2_ext_2", "S2_ext_3", "S2_ext_4", "S2_verde"]
        cons = np.all([P[v][s].argmax(1) == P["N1_gris"][s].argmax(1) for v in S], axis=0)
        r["consistencia_todos_los_fondos_vs_N1_gris_pct"] = round(float(cons.mean() * 100), 1)
        cons0 = np.all([P[v][s].argmax(1) == p0[s] for v in S], axis=0)
        r["consistencia_todos_los_fondos_vs_N0_pct"] = round(float(cons0.mean() * 100), 1)
        res["por_fuente"][fu] = r

    # ---------- M1: madera / fondo dentro de la máscara de producción ----------
    fr = np.array([R[i][1]["frac_prod_fuera_racimo"] if R[i][1]["frac_prod_fuera_racimo"] is not None else np.nan for i in range(len(sel))])
    m1 = {}
    for fu in ("v3", "externa"):
        for k, c in enumerate(CLASES):
            m = (fuente == fu) & (y == k)
            if m.any():
                ok0 = p0[m] == k; okg = P["N1_gris"][m].argmax(1) == k
                m1[f"{fu}|{c}"] = {"mediana_frac_mascara_prod_fuera_racimo": round(float(np.nanmedian(fr[m])), 3),
                                   "acc_N0_produccion": round(float(ok0.mean()), 3), "acc_N1_solo_racimo_gris": round(float(okg.mean()), 3)}
    res["M1_mascara_produccion"] = m1

    # ---------- Atribución: Grad-CAM + oclusión en N0 y N1_gris ----------
    gradcam = gradcam_factory(modelo)
    att = []
    t0 = time.time()
    for i, f in enumerate(sel):
        inf = R[i][1]; fila = {"id": f["id"], "fuente": f["fuente"], "clase": f["clase"]}
        for v, mk, md in (("N0_produccion", inf["racimo_en_N0"], inf["madera_en_N0"]), ("N1_gris", inf["racimo_en_N1"], None)):
            x = R[i][0][v]; k = int(P[v][i].argmax())
            gc = gradcam(x, k); oc = oclusion(modelo, x, k)
            fila[f"{v}_gradcam_en_racimo"] = frac_en(gc, mk); fila[f"{v}_oclusion_en_racimo"] = frac_en(oc, mk)
            if md is not None:
                fila[f"{v}_gradcam_en_fondo_dentro_mascara_prod"] = frac_en(gc, md); fila[f"{v}_oclusion_en_fondo_dentro_mascara_prod"] = frac_en(oc, md)
            if i < 400:
                R[i][1][f"gc_{v}"] = gc; R[i][1][f"oc_{v}"] = oc
        att.append(fila)
    print(f"Atribucion: {time.time() - t0:.0f}s", flush=True)
    with open(D / "atribucion.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(att[0].keys())); w.writeheader(); w.writerows(att)
    res["atribucion_mediana"] = {}
    for fu in ("v3", "externa"):
        for c in CLASES + ["todas"]:
            s = [a for a in att if a["fuente"] == fu and (c == "todas" or a["clase"] == c)]
            if s:
                res["atribucion_mediana"][f"{fu}|{c}"] = {k: round(float(np.nanmedian([a[k] if a[k] is not None else np.nan for a in s])), 3)
                                                         for k in s[0] if k not in ("id", "fuente", "clase")}

    # ---------- Errores de N0 ----------
    err = {}
    for fu in ("v3", "externa"):
        s = fuente == fu
        ok = p0[s] == y[s]
        err[fu] = {"errores": int((~ok).sum()), "n": int(s.sum()),
                   "confusiones": {f"{CLASES[a]}->{CLASES[b]}": int(((y[s] == a) & (p0[s] == b)).sum()) for a in range(3) for b in range(3) if a != b and ((y[s] == a) & (p0[s] == b)).any()},
                   "frac_mascara_fuera_racimo_mediana_aciertos": round(float(np.nanmedian(fr[s][ok])), 3) if ok.any() else None,
                   "frac_mascara_fuera_racimo_mediana_errores": round(float(np.nanmedian(fr[s][~ok])), 3) if (~ok).any() else None,
                   "errores_N0_que_N1_gris_corrige": int(((~ok) & (P["N1_gris"][s].argmax(1) == y[s])).sum()),
                   "aciertos_N0_que_N1_gris_rompe": int((ok & (P["N1_gris"][s].argmax(1) != y[s])).sum())}
    res["errores_N0"] = err
    (D / "metricas_fase1.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

    # ---------- Paneles ----------
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    def ttl(v, i):
        k = int(P[v][i].argmax()); pr = " / ".join(f"{CLASES[j].replace('Pudricion ', 'P.')[:7]} {P[v][i, j]*100:.0f}" for j in range(3))
        return f"{v}\n{CLASES[k]} ({P[v][i, k]*100:.0f}%)\n{pr}"
    rng = np.random.default_rng(3)
    elegidas = []
    for fu in ("v3", "externa"):
        for k in range(3):
            ii = np.where((fuente == fu) & (y == k))[0]
            elegidas += list(rng.choice(ii, min(6 if fu == "v3" else 5, len(ii)), replace=False))
    for i in elegidas:
        f = sel[i]; inf = R[i][1]
        comp = a640(rgb_from_path(f["ruta"]))
        fig, ax = plt.subplots(3, 7, figsize=(24, 11.5))
        for a in ax.ravel():
            a.axis("off")
        fig.suptitle(f"{Path(f['ruta']).name} | fuente: {f['fuente']} | REAL: {f['clase']} ({f['etiqueta_estado']}) | "
                     f"fraccion de la mascara de produccion fuera del racimo: {inf['frac_prod_fuera_racimo'] or 0:.0%}", fontsize=12, fontweight="bold")
        mr = mask(f["id"], "racimo2") > 0
        aisl = comp.copy(); aisl[~mr] = (aisl[~mr] * .3).astype(np.uint8)
        fila0 = [(comp, "Original"), (aisl, "Racimo aislado (mascara aprox.)"), (R[i][0]["N0_produccion"], ttl("N0_produccion", i)),
                 (R[i][0]["N1_gris"], ttl("N1_gris", i))]
        for a, (im, t) in zip(ax[0], fila0):
            a.imshow(im); a.set_title(t, fontsize=8)
        for a, v, tipo in ((ax[0, 4], "N0_produccion", "gc"), (ax[0, 5], "N0_produccion", "oc"), (ax[0, 6], "N1_gris", "gc")):
            a.imshow(R[i][0][v]); a.imshow(inf[f"{tipo}_{v}"], cmap="jet", alpha=.45)
            a.set_title(f"{'Grad-CAM' if tipo == 'gc' else 'Oclusion'} {v}", fontsize=8)
        for a, v in zip(ax[1], ["N1_negro", "N1_blanco", "N1_desenfoque", "N1p_foto_fondo_gris", "N2a_solo_fondo_inpaint", "N2b_racimo_tapado_gris", "S1_control_misma_clase"]):
            a.imshow(R[i][0][v]); a.set_title(ttl(v, i), fontsize=8)
        for a, v in zip(ax[2], ["S1_donante_1", "S1_donante_2", "S2_ext_1", "S2_ext_2", "S2_ext_3", "S2_ext_4", "S2_verde"]):
            a.imshow(R[i][0][v])
            extra = f" (fondo de {f['donante_1_clase'] if v.endswith('_1') and v.startswith('S1') else f['donante_2_clase']})" if v.startswith("S1_d") else ""
            a.set_title(ttl(v, i) + extra, fontsize=8)
        fig.text(.5, .005, "Siempre se muestra la clase predicha y sus 3 probabilidades. Grad-CAM/oclusion son diagnosticos, no prueban que el modelo vea una lesion. "
                 "La mascara solo-racimo es aproximada (GrabCut 320 + refinado por color de baya) y debe verificarse.", ha="center", fontsize=9, style="italic")
        dd = D / "paneles" / f"{f['fuente']}_{f['clase'].replace(' ', '_')}"; dd.mkdir(parents=True, exist_ok=True)
        fig.savefig(dd / f"{Path(f['ruta']).stem}.png", dpi=62, bbox_inches="tight"); plt.close(fig)
    assert sha(MODELO) == h0, "EL MODELO CAMBIO"
    print("OK modelo intacto")
    print(json.dumps(res, indent=1, ensure_ascii=False)[:9000])


if __name__ == "__main__":
    main()
