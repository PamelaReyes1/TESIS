"""Auditoría del dataset v4 ANTES de cualquier entrenamiento.

    from dataset_v4.auditoria_v4 import AuditoriaV4
    a = AuditoriaV4("/mnt/c/Users/ASUS/Desktop/Pamela Tesis/dataset_v4")
    d = a.ejecutar()          # escribe auditoria/<fecha>/... y devuelve el dictamen

El dictamen NUNCA autoriza el entrenamiento por sí solo. Como máximo indica
«CUMPLE_CRITERIOS_TECNICOS: requiere aprobación humana». Los umbrales son propuestas del protocolo v4
(ver CRITERIOS) y deben confirmarse antes de usarse en la tesis.
Reutiliza phash/dhash/hamming del pipeline v3 (uvas_ml.auditoria).
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import esquema as E

CRITERIOS = {
    "min_racimos_verificados_por_clase": 50,      # objetivo completo; piloto: 9
    "min_sesiones_entrenamiento_validacion": 6,
    "min_sesiones_test_reservadas": 2,
    "min_racimos_por_clase_y_sesion": 2,
    "max_cramer_v_clase_vs_condicion": 0.20,       # fondo, soporte, cámara, iluminación, ángulo, distancia
    "max_bal_acc_atajo_dejando_sesion_fuera": 0.50,  # azar = 0.333; además p < 0,05 por permutación de racimos
    "min_frac_racimos_verificados_QC": 0.90,
    "max_racimos_en_disputa": 0,
    "min_frac_fotos_con_medicion_multimodal": 0.80,
    "max_hamming_phash_casi_identicas": 6,
}
CRITERIOS_PILOTO = {**CRITERIOS, "min_racimos_verificados_por_clase": 9, "min_sesiones_entrenamiento_validacion": 2,
                    "min_sesiones_test_reservadas": 1}
CONDICIONES = ["fondo", "soporte", "camara", "iluminacion", "angulo", "distancia_cm"]


def cramer_v(a: pd.Series, b: pd.Series) -> tuple[float, float]:
    from scipy.stats import chi2_contingency
    t = pd.crosstab(a, b)
    if t.shape[0] < 2 or t.shape[1] < 2:
        return 0.0 if t.shape[1] < 2 else 1.0, float("nan")
    chi2, p, _, _ = chi2_contingency(t, correction=False)
    n = t.values.sum(); k = min(t.shape) - 1
    return float(np.sqrt(chi2 / (n * k))), float(p)


def caracteristicas_globales(ruta: str) -> dict:
    """Estadísticas que NO describen la lesión: si bastan para predecir la clase, hay un atajo."""
    import cv2
    from uvas_ml.auditoria import dhash, phash
    from uvas_ml.preprocesamiento import cargar_rgb
    rgb = cargar_rgb(ruta); h, w = rgb.shape[:2]
    f = 640 / max(h, w)
    if f < 1:
        rgb = cv2.resize(rgb, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY); hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    b = max(2, int(.08 * min(g.shape)))
    borde = np.zeros(g.shape, bool); borde[:b] = borde[-b:] = True; borde[:, :b] = borde[:, -b:] = True
    return {"brillo": float(g.mean()), "contraste": float(g.std()), "saturacion": float(hsv[..., 1].mean()),
            "tono": float(hsv[..., 0].mean()), "r": float(rgb[..., 0].mean()), "g": float(rgb[..., 1].mean()),
            "b": float(rgb[..., 2].mean()), "brillo_borde": float(g[borde].mean()),
            "sat_borde": float(hsv[..., 1][borde].mean()), "nitidez": float(cv2.Laplacian(g, cv2.CV_64F).var()),
            "megapixeles": h * w / 1e6, "phash": f"{phash(g):016x}", "dhash": f"{dhash(g):016x}"}


def _bal_acc_agrupado(X: np.ndarray, y: np.ndarray, grupos: np.ndarray) -> float:
    """Balanced accuracy con validación cruzada que deja fuera grupos completos (sesión o racimo)."""
    import warnings
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
    ng = len(np.unique(grupos))
    if ng < 2:
        return float("nan")
    div = LeaveOneGroupOut() if ng <= 12 else GroupKFold(min(10, ng))
    pred = np.full_like(y, -1)
    for tr, te in div.split(X, y, grupos):
        if len(np.unique(y[tr])) < 2:
            continue
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
    ok = pred >= 0
    return float(balanced_accuracy_score(y[ok], pred[ok])) if ok.any() else float("nan")


def _permutar_por_racimo(y, racimos, rng):
    """Permuta las clases entre RACIMOS (todas las fotos de un racimo conservan la misma clase).
    La permutación es global, de modo que la hipótesis nula rompe también la asociación clase–sesión."""
    df = pd.DataFrame({"y": y, "b": racimos})
    cl = df.groupby("b").y.first()
    perm = dict(zip(cl.index, rng.permutation(cl.values)))
    return df.b.map(perm).to_numpy()


class AuditoriaV4:
    def __init__(self, raiz: str | Path, piloto: bool = False, criterios: dict | None = None):
        self.raiz = Path(raiz)
        self.criterios = criterios or (CRITERIOS_PILOTO if piloto else CRITERIOS)
        self.piloto = piloto
        cap = pd.read_csv(self.raiz / "registro/registro_capturas.csv", dtype=str, keep_default_na=False)
        self.cap = cap[cap.tipo_foto == "dataset"].reset_index(drop=True)
        self.rac = pd.read_csv(self.raiz / "registro/registro_racimos.csv", dtype=str, keep_default_na=False)
        self.ses = pd.read_csv(self.raiz / "registro/registro_sesiones.csv", dtype=str, keep_default_na=False)
        self.feat: pd.DataFrame | None = None

    # ------------------------------------------------------------------ funciones individuales
    def formato(self) -> list[str]:
        return E.validar_capturas(self.cap)

    def distribucion_clases(self) -> pd.DataFrame:
        c = self.cap[self.cap.clase_real.isin(E.CLASES)]
        return pd.DataFrame({"fotos": c.groupby("clase_real").size(), "racimos": c.groupby("clase_real").bunch_id.nunique(),
                             "sesiones": c.groupby("clase_real").session_id.nunique()}).reindex(E.CLASES).fillna(0).astype(int)

    def racimos_y_sesiones(self) -> dict:
        c = self.cap[self.cap.clase_real.isin(E.CLASES)]
        t = pd.crosstab(c.session_id, c.clase_real).reindex(columns=E.CLASES, fill_value=0)
        tr = c.groupby(["session_id", "clase_real"]).bunch_id.nunique().unstack(fill_value=0).reindex(columns=E.CLASES, fill_value=0)
        fotos_por_racimo = c.groupby("bunch_id").size()
        return {"fotos_por_sesion_y_clase": t, "racimos_por_sesion_y_clase": tr,
                "sesiones_sin_las_tres_clases": t.index[(t == 0).any(axis=1)].tolist(),
                "n_sesiones": int(c.session_id.nunique()), "n_racimos": int(c.bunch_id.nunique()),
                "fotos_por_racimo": fotos_por_racimo.describe().round(2).to_dict(),
                "racimos_en_varias_sesiones": c.groupby("bunch_id").session_id.nunique().pipe(lambda s: s[s > 1].index.tolist()),
                "racimos_con_varias_clases": c.groupby("bunch_id").clase_real.nunique().pipe(lambda s: s[s > 1].index.tolist())}

    def calcular_caracteristicas(self) -> pd.DataFrame:
        cache = self.raiz / "auditoria/caracteristicas_globales.csv"
        prev = pd.read_csv(cache, dtype={"image_id": str, "sha256": str, "phash": str, "dhash": str}) if cache.exists() else pd.DataFrame(columns=["image_id", "sha256"])
        hechos = set(zip(prev.image_id, prev.sha256))
        nuevas = []
        for r in self.cap.itertuples():
            if (r.image_id, r.sha256) in hechos:
                continue
            try:
                nuevas.append({"image_id": r.image_id, "sha256": r.sha256, **caracteristicas_globales(r.ruta_conservada)})
            except Exception as exc:
                nuevas.append({"image_id": r.image_id, "sha256": r.sha256, "error": f"{type(exc).__name__}: {exc}"})
        f = pd.concat([prev, pd.DataFrame(nuevas)], ignore_index=True) if nuevas else prev
        f.to_csv(cache, index=False, encoding="utf-8-sig")
        self.feat = self.cap[["image_id", "sha256", "bunch_id", "session_id", "clase_real", "fecha_hora_captura"]].merge(
            f.drop(columns=["sha256"]), on="image_id", how="left")
        return self.feat

    def duplicados(self) -> dict:
        from uvas_ml.auditoria import hamming
        f = self.feat if self.feat is not None else self.calcular_caracteristicas()
        exactos = self.cap[self.cap.sha256.duplicated(keep=False)][["image_id", "bunch_id", "sha256"]]
        f = f.dropna(subset=["phash"]).reset_index(drop=True)
        ph = f.phash.map(lambda x: int(str(x), 16)).to_numpy()
        pares = []
        lim = self.criterios["max_hamming_phash_casi_identicas"]
        for i in range(len(f)):
            for j in range(i + 1, len(f)):
                d = hamming(int(ph[i]), int(ph[j]))
                if d <= lim and f.bunch_id[i] != f.bunch_id[j]:
                    pares.append({"foto_a": f.image_id[i], "foto_b": f.image_id[j], "bunch_a": f.bunch_id[i],
                                  "bunch_b": f.bunch_id[j], "clase_a": f.clase_real[i], "clase_b": f.clase_real[j],
                                  "hamming_phash": d})
        p = pd.DataFrame(pares, columns=["foto_a", "foto_b", "bunch_a", "bunch_b", "clase_a", "clase_b", "hamming_phash"])
        return {"duplicados_exactos": exactos, "casi_identicas_entre_racimos_distintos": p}

    def similitud_consecutiva(self) -> pd.DataFrame:
        """Distancia pHash entre fotos consecutivas del mismo racimo: valores ~0 indican fotos repetidas
        que no aportan información nueva (deberían variar cara, ángulo o distancia)."""
        from uvas_ml.auditoria import hamming
        f = (self.feat if self.feat is not None else self.calcular_caracteristicas()).dropna(subset=["phash"])
        f = f.sort_values(["bunch_id", "fecha_hora_captura"])
        filas = []
        for b, g in f.groupby("bunch_id"):
            h = g.phash.map(lambda x: int(str(x), 16)).tolist()
            d = [hamming(h[k], h[k + 1]) for k in range(len(h) - 1)]
            filas.append({"bunch_id": b, "clase_real": g.clase_real.iloc[0], "fotos": len(g),
                          "hamming_consecutivo_mediana": float(np.median(d)) if d else np.nan,
                          "pares_casi_iguales": int(sum(x <= 2 for x in d))})
        return pd.DataFrame(filas)

    def color_brillo_por_clase(self) -> pd.DataFrame:
        f = self.feat if self.feat is not None else self.calcular_caracteristicas()
        cols = ["brillo", "contraste", "saturacion", "tono", "r", "g", "b", "brillo_borde", "sat_borde", "nitidez", "megapixeles"]
        return f.groupby("clase_real")[cols].median().round(2)

    def asociaciones_condicion(self) -> pd.DataFrame:
        c = self.cap[self.cap.clase_real.isin(E.CLASES)]
        filas = []
        for v in CONDICIONES + ["session_id"]:
            cv, p = cramer_v(c.clase_real, c[v].replace("", "sin_dato"))
            lim = self.criterios["max_cramer_v_clase_vs_condicion"]
            filas.append({"variable": v, "cramer_v": round(cv, 3), "p_valor_chi2": p,
                          "cumple": (cv <= lim) if v != "session_id" else (cv <= lim),
                          "tabla": pd.crosstab(c[v], c.clase_real).to_dict()})
        return pd.DataFrame(filas)

    def ambiente(self) -> dict:
        c = self.cap[self.cap.clase_real.isin(E.CLASES)].copy()
        v = c[c.medicion_valida == "True"].copy()
        for k in ("temperature_c", "humidity_pct"):
            v[k] = pd.to_numeric(v[k], errors="coerce")
        r = {"frac_fotos_con_medicion": float(len(v) / max(1, len(c))),
             "desfase_abs_mediana_s": float(pd.to_numeric(c.desfase_medicion_s, errors="coerce").abs().median()) if len(c) else np.nan,
             "por_clase": {}}
        if len(v):
            d = v.groupby("clase_real")[["temperature_c", "humidity_pct"]].describe().round(2)
            d.columns = ["_".join(c) for c in d.columns]
            r["por_clase"] = d.to_dict(orient="index")
        if len(v) and v.clase_real.nunique() > 1:
            from scipy.stats import kruskal
            for k in ("temperature_c", "humidity_pct"):
                grupos = [g[k].dropna().to_numpy() for _, g in v.groupby("clase_real")]
                try:
                    r[f"kruskal_{k}_p"] = float(kruskal(*grupos).pvalue)
                except ValueError:
                    r[f"kruskal_{k}_p"] = np.nan
        return r

    def calidad_etiquetas(self) -> dict:
        r = self.rac[self.rac.clase_real.isin(E.CLASES)]
        n = max(1, len(r))
        out = {"racimos": int(len(r)), "verificados_QC": int((r.estado_verificacion == "verificada_QC").sum()),
               "frac_verificados_QC": float((r.estado_verificacion == "verificada_QC").sum() / n),
               "en_disputa": r[r.estado_verificacion == "en_disputa"].bunch_id.tolist(),
               "provisionales": int((r.estado_verificacion == "provisional").sum()),
               "con_segunda_opinion": int((r.segunda_opinion != "").sum())}
        rev = r[r.acuerdo_revisores != ""]
        out["acuerdo_etiquetador_vs_QC"] = float((rev.acuerdo_revisores == "True").mean()) if len(rev) else None
        out["verificados_QC_por_clase"] = r[r.estado_verificacion == "verificada_QC"].clase_real.value_counts().reindex(E.CLASES, fill_value=0).to_dict()
        return out

    def atajos(self, n_permutaciones: int = 200) -> pd.DataFrame:
        """Balanced accuracy de clasificadores triviales evaluados DEJANDO UNA SESIÓN FUERA.
        Si variables que no describen la lesión predicen la clase, el dataset no sirve para demostrar
        que una CNN reconoce el deterioro."""
        f = self.feat if self.feat is not None else self.calcular_caracteristicas()
        f = f[f.clase_real.isin(E.CLASES)].dropna(subset=["brillo"]).merge(
            self.cap[["image_id", "fondo", "soporte", "camara", "iluminacion", "temperature_c", "humidity_pct", "medicion_valida"]],
            on="image_id", how="left")
        if f.empty:
            return pd.DataFrame()
        y = f.clase_real.map(E.CLASES.index).to_numpy(); s = f.session_id.to_numpy()
        t = pd.to_datetime(f.fecha_hora_captura, errors="coerce")
        conjuntos = {
            "color_global_sin_forma": f[["brillo", "contraste", "saturacion", "tono", "r", "g", "b"]].to_numpy(),
            "solo_borde_fondo": f[["brillo_borde", "sat_borde"]].to_numpy(),
            "hora_del_dia": np.c_[t.dt.hour + t.dt.minute / 60],
            "orden_en_sesion": np.c_[f.groupby("session_id").fecha_hora_captura.rank(pct=True).to_numpy()],
            "condiciones_registradas": pd.get_dummies(f[["fondo", "soporte", "camara", "iluminacion"]]).to_numpy(float),
            "nitidez_y_resolucion": f[["nitidez", "megapixeles"]].to_numpy(),
        }
        v = f.medicion_valida == "True"
        if v.mean() > .5:
            conjuntos["temperatura_humedad"] = f.loc[v, ["temperature_c", "humidity_pct"]].astype(float).to_numpy()
        lim = self.criterios["max_bal_acc_atajo_dejando_sesion_fuera"]
        b = f.bunch_id.to_numpy()
        tabla = pd.crosstab(f.session_id, f.clase_real)
        por_sesion = tabla.shape[0] >= 2 and bool((tabla.reindex(columns=E.CLASES, fill_value=0) > 0).all(axis=1).all())
        grupos = s if por_sesion else b
        esquema = "dejando_una_sesion_fuera" if por_sesion else "agrupada_por_racimo (las sesiones no contienen las tres clases)"
        rng = np.random.default_rng(0)
        filas = []
        for nombre, X in conjuntos.items():
            idx = v.to_numpy() if nombre == "temperatura_humedad" else np.ones(len(f), bool)
            X = np.asarray(X, float); yy, gg, bb, ss = y[idx], grupos[idx], b[idx], s[idx]
            ba = _bal_acc_agrupado(X, yy, gg)
            nulos = [_bal_acc_agrupado(X, _permutar_por_racimo(yy, bb, rng), gg) for _ in range(n_permutaciones)]
            nulos = np.array([x for x in nulos if not np.isnan(x)])
            p = float((1 + (nulos >= ba).sum()) / (1 + len(nulos))) if len(nulos) and not np.isnan(ba) else float("nan")
            filas.append({"atajo": nombre, "esquema_validacion": esquema, "bal_acc": round(ba, 4), "azar": round(1 / 3, 4),
                          "p95_nulo_permutando_racimos": round(float(np.percentile(nulos, 95)), 4) if len(nulos) else np.nan,
                          "p_valor_permutacion": round(p, 4),
                          "alfa_bonferroni": round(.05 / len(conjuntos), 4),
                          # advertencia: supera el umbral y el percentil 95 del azar (revisión humana obligatoria)
                          "advertencia": bool(ba > lim and len(nulos) and ba > np.percentile(nulos, 95)) if not np.isnan(ba) else None,
                          # atajo confirmado: además significativo con corrección de Bonferroni (bloquea el entrenamiento)
                          "atajo_confirmado": bool(ba > lim and p < .05 / len(conjuntos)) if not np.isnan(ba) else None})
        return pd.DataFrame(filas)

    def independencia_particion(self, particion: pd.DataFrame | None = None) -> dict:
        """particion: columnas image_id, split. Comprueba que ningún racimo ni sesión de test aparezca
        en train/validation y que ninguna foto esté en dos conjuntos."""
        if particion is None:
            ps = sorted((self.raiz / "particiones").glob("particion_*.csv"))
            if not ps:
                return {"estado": "sin_particion"}
            particion = pd.read_csv(ps[-1], dtype=str)
        p = particion[["image_id", "split"]].merge(self.cap[["image_id", "bunch_id", "session_id", "sha256"]], on="image_id", how="left")
        r = {"fotos_en_varios_splits": int(p.groupby("image_id").split.nunique().gt(1).sum()),
             "racimos_en_varios_splits": p.groupby("bunch_id").split.nunique().pipe(lambda s: s[s > 1].index.tolist()),
             "sha_en_varios_splits": int(p.groupby("sha256").split.nunique().gt(1).sum())}
        ses_test = set(p[p.split == "test"].session_id)
        r["sesiones_test_compartidas"] = sorted(ses_test & set(p[p.split != "test"].session_id))
        r["aumentadas_fuera_de_train"] = int(p[(p.split != "train") & p.image_id.str.contains("_aug")].shape[0])
        r["independiente"] = not (r["fotos_en_varios_splits"] or r["racimos_en_varios_splits"] or r["sha_en_varios_splits"]
                                  or r["sesiones_test_compartidas"] or r["aumentadas_fuera_de_train"])
        return r

    # ------------------------------------------------------------------ dictamen
    def ejecutar(self, guardar: bool = True) -> dict:
        C = self.criterios
        fmt = self.formato()
        dist = self.distribucion_clases(); rs = self.racimos_y_sesiones()
        self.calcular_caracteristicas()
        dup = self.duplicados(); cons = self.similitud_consecutiva(); col = self.color_brillo_por_clase()
        aso = self.asociaciones_condicion(); amb = self.ambiente(); et = self.calidad_etiquetas()
        at = self.atajos(); ind = self.independencia_particion()
        ses_part = self.ses.set_index("session_id").particion_asignada if len(self.ses) else pd.Series(dtype=str)
        n_test = int((ses_part == "test").sum())
        checks = [
            ("formato_registro_correcto", not fmt, "; ".join(fmt)),
            ("racimos_verificados_QC_por_clase", min(et["verificados_QC_por_clase"].values() or [0]) >= C["min_racimos_verificados_por_clase"],
             str(et["verificados_QC_por_clase"])),
            ("todas_las_sesiones_con_las_tres_clases", not rs["sesiones_sin_las_tres_clases"], str(rs["sesiones_sin_las_tres_clases"])),
            ("min_racimos_por_clase_y_sesion", bool((rs["racimos_por_sesion_y_clase"] >= C["min_racimos_por_clase_y_sesion"]).all().all()) if rs["n_sesiones"] else False,
             rs["racimos_por_sesion_y_clase"].to_dict().__repr__()[:200]),
            ("sesiones_suficientes", rs["n_sesiones"] - n_test >= C["min_sesiones_entrenamiento_validacion"],
             f"{rs['n_sesiones']} sesiones, {n_test} reservadas para test"),
            ("sesiones_test_reservadas", n_test >= C["min_sesiones_test_reservadas"], f"{n_test}"),
            ("racimo_en_una_sola_sesion", not rs["racimos_en_varias_sesiones"], str(rs["racimos_en_varias_sesiones"])),
            ("sin_duplicados_exactos", dup["duplicados_exactos"].empty, f"{len(dup['duplicados_exactos'])}"),
            ("sin_casi_identicas_entre_racimos", dup["casi_identicas_entre_racimos_distintos"].empty,
             f"{len(dup['casi_identicas_entre_racimos_distintos'])} pares"),
            ("condiciones_no_asociadas_a_clase", bool(aso[aso.variable != "session_id"].cumple.all()),
             aso[["variable", "cramer_v"]].to_dict("records").__repr__()),
            ("sin_atajos_triviales_confirmados", bool(not at.empty and not at.atajo_confirmado.fillna(False).any()),
             at[["atajo", "bal_acc", "p_valor_permutacion"]].to_dict("records").__repr__() if not at.empty else "sin datos"),
            ("etiquetas_QC_suficientes", et["frac_verificados_QC"] >= C["min_frac_racimos_verificados_QC"], f"{et['frac_verificados_QC']:.2f}"),
            ("sin_racimos_en_disputa", len(et["en_disputa"]) <= C["max_racimos_en_disputa"], str(et["en_disputa"])),
            ("particion_independiente", ind.get("independiente", False) if ind.get("estado") != "sin_particion" else None,
             str(ind)),
        ]
        multimodal_ok = amb["frac_fotos_con_medicion"] >= C["min_frac_fotos_con_medicion_multimodal"]
        tabla = pd.DataFrame(checks, columns=["criterio", "cumple", "detalle"])
        obligatorios = tabla[tabla.criterio != "particion_independiente"]
        apto = bool(obligatorios.cumple.all())
        advertencias = []
        if not at.empty and at.advertencia.fillna(False).any():
            conf = at[at.atajo_confirmado.fillna(False)].atajo.tolist()
            advertencias.append("ADVERTENCIA METODOLÓGICA: la clase puede predecirse con variables que no describen la lesión ("
                                + ", ".join(at[at.advertencia.fillna(False)].atajo) + ")"
                                + (f"; confirmado estadísticamente: {', '.join(conf)}. Corrija la adquisición antes de entrenar."
                                   if conf else ". No es concluyente con el número actual de racimos: revíselo antes de entrenar."))
        if not at.empty and len(set(self.cap.bunch_id)) < 30:
            advertencias.append("Con menos de 30 racimos la prueba de atajos tiene poca potencia: un resultado sin advertencia no demuestra ausencia de atajos.")
        if not aso[aso.variable != "session_id"].cumple.all():
            advertencias.append("ADVERTENCIA METODOLÓGICA: alguna condición de captura está asociada a la clase ("
                                + ", ".join(aso[~aso.cumple & (aso.variable != 'session_id')].variable) + ").")
        dictamen = {
            "fecha": datetime.now().isoformat(timespec="seconds"), "modo": "piloto" if self.piloto else "completo",
            "estado": ("CUMPLE_CRITERIOS_TECNICOS: requiere aprobación humana (responsable de tesis y QC de PIAGPRA)"
                       if apto else "NO_APTO_PARA_ENTRENAR"),
            "multimodal_permitido": bool(multimodal_ok and apto),
            "nota": "El número de fotografías no autoriza el entrenamiento. Este dictamen no sustituye la revisión humana.",
            "advertencias": advertencias, "criterios": C,
            "resumen": {"fotos": int(len(self.cap)), "racimos": rs["n_racimos"], "sesiones": rs["n_sesiones"],
                        "frac_con_medicion": round(amb["frac_fotos_con_medicion"], 3)},
        }
        if guardar:
            out = self.raiz / "auditoria" / datetime.now().strftime("%Y%m%d_%H%M%S")
            out.mkdir(parents=True, exist_ok=True)
            tabla.to_csv(out / "criterios_aceptacion.csv", index=False, encoding="utf-8-sig")
            dist.to_csv(out / "distribucion_clases.csv", encoding="utf-8-sig")
            rs["racimos_por_sesion_y_clase"].to_csv(out / "racimos_por_sesion_y_clase.csv", encoding="utf-8-sig")
            dup["casi_identicas_entre_racimos_distintos"].to_csv(out / "casi_identicas_entre_racimos.csv", index=False, encoding="utf-8-sig")
            dup["duplicados_exactos"].to_csv(out / "duplicados_exactos.csv", index=False, encoding="utf-8-sig")
            cons.to_csv(out / "similitud_consecutiva_por_racimo.csv", index=False, encoding="utf-8-sig")
            col.to_csv(out / "color_brillo_por_clase.csv", encoding="utf-8-sig")
            aso.drop(columns=["tabla"]).to_csv(out / "asociacion_clase_condiciones.csv", index=False, encoding="utf-8-sig")
            at.to_csv(out / "atajos_clasificadores_triviales.csv", index=False, encoding="utf-8-sig")
            (out / "dictamen.json").write_text(json.dumps({**dictamen, "ambiente": amb, "etiquetas": et,
                                                           "independencia": ind, "criterios_tabla": tabla.to_dict("records")},
                                                          indent=2, ensure_ascii=False, default=str), encoding="utf-8")
            dictamen["carpeta"] = str(out)
        print(tabla.to_string(index=False, max_colwidth=70))
        print("\n" + dictamen["estado"])
        for a in advertencias:
            print(a)
        return dictamen


# ---------------------------------------------------------------------- partición por sesión y racimo
def proponer_particion(raiz: str | Path, frac_validacion: float = 0.2, seed: int = 42) -> pd.DataFrame:
    """test = sesiones marcadas 'test' en registro_sesiones (reservadas ANTES de capturar).
    El resto se divide en train/validation por RACIMO, estratificado por clase. Nunca sobrescribe."""
    raiz = Path(raiz)
    cap = pd.read_csv(raiz / "registro/registro_capturas.csv", dtype=str, keep_default_na=False)
    cap = cap[(cap.tipo_foto == "dataset") & cap.clase_real.isin(E.CLASES) & (cap.estado_verificacion == "verificada_QC")]
    ses = pd.read_csv(raiz / "registro/registro_sesiones.csv", dtype=str, keep_default_na=False)
    test_ses = set(ses[ses.particion_asignada == "test"].session_id)
    if not test_ses:
        raise RuntimeError("Marque al menos una sesión con particion_asignada='test' antes de capturarla")
    rng = np.random.default_rng(seed)
    split = pd.Series("train", index=cap.index)
    split[cap.session_id.isin(test_ses)] = "test"
    resto = cap[~cap.session_id.isin(test_ses)]
    for clase, g in resto.groupby("clase_real"):
        b = np.array(sorted(g.bunch_id.unique())); rng.shuffle(b)
        nv = max(1, int(round(frac_validacion * len(b))))
        split[cap.bunch_id.isin(b[:nv])] = "validation"
    p = cap[["image_id", "bunch_id", "session_id", "clase_real", "sha256"]].assign(split=split.values)
    destino = raiz / "particiones" / f"particion_{datetime.now():%Y%m%d_%H%M%S}_seed{seed}.csv"
    if destino.exists():
        raise FileExistsError(destino)
    p.to_csv(destino, index=False, encoding="utf-8-sig")
    print(p.groupby(["split", "clase_real"]).agg(fotos=("image_id", "size"), racimos=("bunch_id", "nunique")).to_string())
    print(f"Guardada en {destino}. Las aumentaciones se generan DESPUÉS y solo sobre train.")
    return p
