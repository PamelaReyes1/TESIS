"""Registro de capturas del dataset v4. Funciona sin conexión y sin el servicio de IA.

    from dataset_v4.registro import RegistroV4
    reg = RegistroV4("/mnt/c/Users/ASUS/Desktop/Pamela Tesis/dataset_v4")
    reg.registrar_sesion("S4-001", fecha="2026-12-02", responsable="Pamela Reyes", camara="ESP32-CAM_OV2640", ...)
    reg.registrar_racimo("R4-0001", "S4-001", clase_real="Sano", etiquetador="Pamela Reyes")
    reg.registrar_foto("/ruta/esp32_1785000000000.jpg", "R4-0001", soporte="bandeja_gris_estandar", ...)

Reglas:
* El archivo de origen NUNCA se modifica ni se mueve: se copia a `originales/<sesión>/<racimo>/` y la copia
  queda de solo lectura. Se guarda el SHA-256 de la copia y se rechaza una foto ya registrada.
* La clase la decide una persona ANTES de cualquier predicción. Ninguna función de este módulo llama a un modelo.
* La temperatura y la humedad solo se asocian si existe una medición real con desfase <= max_desfase_s.
  Si no, quedan vacías (`medicion_valida = False`). Nunca se imputan.
* Cada operación se añade a `registro/historial_registro.jsonl` (trazabilidad).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import esquema as E

PATRONES_NOMBRE = [
    (re.compile(r"(?:esp32|imagen)[-_](\d{13})"), "epoch_ms"),
    (re.compile(r"(\d{4}-\d{2}-\d{2})_(\d{2})-(\d{2})-(\d{2})"), "fecha_guiones"),
    (re.compile(r"(?:IMG|VID|PXL)_(\d{8})_(\d{6})"), "fecha_compacta"),
]
ZONA_LOCAL = timedelta(hours=-5)   # Ecuador continental (UTC-5); los epoch del nombre están en UTC


def _ahora() -> str:
    return datetime.now().isoformat(timespec="seconds")


def sha256(ruta: Path) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fecha_captura(ruta: Path) -> tuple[datetime | None, str]:
    """Fecha y hora de captura: EXIF, luego el nombre del archivo. Nunca la fecha de modificación
    como dato fiable (se marca como no confiable)."""
    try:
        from PIL import Image
        with Image.open(ruta) as im:
            ex = im.getexif()
            v = ex.get_ifd(0x8769).get(36867) if hasattr(ex, "get_ifd") else None
            v = v or ex.get(306)
        if v:
            return datetime.strptime(str(v), "%Y:%m:%d %H:%M:%S"), "exif"
    except Exception:
        pass
    for pat, tipo in PATRONES_NOMBRE:
        m = pat.search(ruta.name)
        if not m:
            continue
        if tipo == "epoch_ms":
            return datetime.fromtimestamp(int(m.group(1)) / 1000, timezone.utc).replace(tzinfo=None) + ZONA_LOCAL, "nombre_archivo"
        if tipo == "fecha_guiones":
            f, hh, mm, ss = m.groups()
            return datetime.strptime(f"{f} {hh}:{mm}:{ss}", "%Y-%m-%d %H:%M:%S"), "nombre_archivo"
        f, h = m.groups()
        return datetime.strptime(f + h, "%Y%m%d%H%M%S"), "nombre_archivo"
    return datetime.fromtimestamp(ruta.stat().st_mtime), "fecha_modificacion_no_confiable"


class RegistroV4:
    def __init__(self, raiz: str | Path):
        self.raiz = Path(raiz)
        self.dir_reg = self.raiz / "registro"
        self.dir_orig = self.raiz / "originales"
        self.f_capturas = self.dir_reg / "registro_capturas.csv"
        self.f_racimos = self.dir_reg / "registro_racimos.csv"
        self.f_sesiones = self.dir_reg / "registro_sesiones.csv"
        self.f_log = self.dir_reg / "historial_registro.jsonl"
        self.crear_estructura()

    # ------------------------------------------------------------------ estructura y E/S
    def crear_estructura(self):
        for d in ("registro", "originales", "planes_sesion", "ingreso_pendiente", "mediciones", "auditoria",
                  "particiones", "revision_qc", "fotos_identificacion"):
            (self.raiz / d).mkdir(parents=True, exist_ok=True)
        for f, cols in ((self.f_capturas, E.COLUMNAS_CAPTURAS), (self.f_racimos, E.COLUMNAS_RACIMOS),
                        (self.f_sesiones, E.COLUMNAS_SESIONES)):
            if not f.exists():
                pd.DataFrame(columns=cols).to_csv(f, index=False, encoding="utf-8-sig")

    def _leer(self, f) -> pd.DataFrame:
        return pd.read_csv(f, dtype=str, keep_default_na=False)

    def _escribir(self, df: pd.DataFrame, f: Path, accion: str, detalle: dict):
        # copia de seguridad antes de cada escritura, escritura atómica y entrada en el historial
        if f.exists():
            bk = self.dir_reg / "copias" / f"{f.stem}_{datetime.now():%Y%m%d_%H%M%S_%f}.csv"
            bk.parent.mkdir(exist_ok=True); shutil.copy2(f, bk)
        tmp = f.with_suffix(".tmp")
        df.to_csv(tmp, index=False, encoding="utf-8-sig"); os.replace(tmp, f)
        with open(self.f_log, "a", encoding="utf-8") as h:
            h.write(json.dumps({"fecha": _ahora(), "accion": accion, **detalle}, ensure_ascii=False, default=str) + "\n")

    capturas = property(lambda self: self._leer(self.f_capturas))
    racimos = property(lambda self: self._leer(self.f_racimos))
    sesiones = property(lambda self: self._leer(self.f_sesiones))

    # ------------------------------------------------------------------ sesiones y racimos
    def registrar_sesion(self, session_id: str, fecha: str, responsable: str, camara: str, iluminacion: str,
                         soporte_principal: str = "bandeja_gris_estandar", fondos_usados: str = "", lugar: str = "",
                         sensor_ambiental: str = "", reloj_sincronizado: bool = False, foto_sincronizacion: str = "",
                         particion_asignada: str = "", observaciones: str = "", **extra):
        if not E.PATRON_ID["session_id"].match(session_id):
            raise ValueError("session_id debe tener el formato S4-001")
        if camara not in E.CAMARAS or iluminacion not in E.ILUMINACION:
            raise ValueError(f"camara ∈ {E.CAMARAS}; iluminacion ∈ {E.ILUMINACION}")
        df = self.sesiones
        fila = {c: "" for c in E.COLUMNAS_SESIONES} | dict(
            session_id=session_id, fecha=fecha, responsable=responsable, camara=camara, iluminacion=iluminacion,
            soporte_principal=soporte_principal, fondos_usados=fondos_usados, lugar=lugar,
            sensor_ambiental=sensor_ambiental, reloj_sincronizado=str(bool(reloj_sincronizado)),
            foto_sincronizacion=foto_sincronizacion, particion_asignada=particion_asignada,
            observaciones=observaciones, **{k: str(v) for k, v in extra.items() if k in E.COLUMNAS_SESIONES})
        df = pd.concat([df[df.session_id != session_id], pd.DataFrame([fila])], ignore_index=True)
        self._escribir(df, self.f_sesiones, "registrar_sesion", fila)

    def registrar_racimo(self, bunch_id: str, session_id: str, clase_real: str, etiquetador: str,
                         estado_verificacion: str = "provisional", **campos):
        """La clase se registra aquí, por una persona, antes de fotografiar y antes de cualquier predicción."""
        if not E.PATRON_ID["bunch_id"].match(bunch_id):
            raise ValueError("bunch_id debe tener el formato R4-0001")
        if clase_real not in E.CLASES + E.ETIQUETAS_NO_CLASE:
            raise ValueError(f"clase_real ∈ {E.CLASES + E.ETIQUETAS_NO_CLASE}")
        if session_id not in set(self.sesiones.session_id):
            raise ValueError(f"Registre primero la sesión {session_id}")
        df = self.racimos
        if bunch_id in set(df.bunch_id) and df.loc[df.bunch_id == bunch_id, "session_id"].iloc[0] != session_id:
            raise ValueError(f"{bunch_id} ya pertenece a otra sesión: un racimo físico no se reutiliza entre sesiones")
        fila = {c: "" for c in E.COLUMNAS_RACIMOS} | dict(
            bunch_id=bunch_id, session_id=session_id, clase_real=clase_real, estado_verificacion=estado_verificacion,
            etiquetador=etiquetador, **{k: str(v) for k, v in campos.items() if k in E.COLUMNAS_RACIMOS})
        df = pd.concat([df[df.bunch_id != bunch_id], pd.DataFrame([fila])], ignore_index=True)
        self._escribir(df, self.f_racimos, "registrar_racimo", fila)

    def verificar_racimo(self, bunch_id: str, revisor_qc: str, clase_qc: str, segunda_opinion: str = "",
                         observaciones: str = ""):
        """Revisión de control de calidad. Si la clase QC difiere de la registrada, el racimo queda
        'en_disputa' y NO se corrige en silencio: decide el responsable de QC."""
        df = self.racimos; i = df.index[df.bunch_id == bunch_id]
        if not len(i):
            raise KeyError(bunch_id)
        i = i[0]; previa = df.at[i, "clase_real"]
        estado = "verificada_QC" if clase_qc == previa else "en_disputa"
        df.loc[i, ["revisor_qc", "estado_verificacion", "segunda_opinion"]] = [revisor_qc, estado, segunda_opinion]
        df.loc[i, "acuerdo_revisores"] = str(clase_qc == previa)
        if observaciones:
            df.loc[i, "observaciones"] = (df.at[i, "observaciones"] + " | QC: " + observaciones).strip(" |")
        self._escribir(df, self.f_racimos, "verificar_racimo",
                       {"bunch_id": bunch_id, "clase_registrada": previa, "clase_qc": clase_qc, "estado": estado,
                        "revisor_qc": revisor_qc})
        cap = self.capturas; m = cap.bunch_id == bunch_id
        cap.loc[m, ["estado_verificacion", "revisor_qc", "fecha_revision_qc"]] = [estado, revisor_qc, _ahora()]
        self._escribir(cap, self.f_capturas, "propagar_verificacion", {"bunch_id": bunch_id, "n_fotos": int(m.sum())})
        return estado

    # ------------------------------------------------------------------ fotografías
    def registrar_foto(self, ruta_origen: str | Path, bunch_id: str, soporte: str, fondo: str, distancia_cm: float,
                       angulo: str, iluminacion: str | None = None, camara: str | None = None,
                       cara_racimo: str = "", tipo_foto: str = "dataset", fecha_hora: str | None = None,
                       correccion_reloj_s: float = 0.0, observaciones: str = "", registrado_por: str = "") -> dict:
        ruta = Path(ruta_origen)
        if not ruta.is_file():
            raise FileNotFoundError(ruta)
        rac = self.racimos.set_index("bunch_id")
        if bunch_id not in rac.index:
            raise ValueError(f"Registre primero el racimo {bunch_id} (con su clase) antes de sus fotos")
        r = rac.loc[bunch_id]; ses = self.sesiones.set_index("session_id").loc[r.session_id]
        camara = camara or ses.camara; iluminacion = iluminacion or ses.iluminacion
        for v, ops, n in ((soporte, E.SOPORTES, "soporte"), (fondo, E.FONDOS, "fondo"), (angulo, E.ANGULOS, "angulo"),
                          (camara, E.CAMARAS, "camara"), (iluminacion, E.ILUMINACION, "iluminacion"),
                          (tipo_foto, E.TIPOS_FOTO, "tipo_foto")):
            if v not in ops:
                raise ValueError(f"{n} ∈ {ops}")
        h = sha256(ruta)
        cap = self.capturas
        if h in set(cap.sha256):
            raise ValueError(f"Esta foto ya está registrada como {cap.loc[cap.sha256 == h, 'image_id'].iloc[0]}")
        if fecha_hora:
            ts, fuente = datetime.fromisoformat(fecha_hora), "manual"
        else:
            ts, fuente = fecha_captura(ruta)
        ts = ts + timedelta(seconds=float(correccion_reloj_s))
        n = int((cap.bunch_id == bunch_id).sum()) + 1
        image_id = f"{r.session_id}_{bunch_id}_{n:02d}"
        destino_dir = (self.dir_orig if tipo_foto == "dataset" else self.raiz / "fotos_identificacion") / r.session_id / bunch_id
        destino_dir.mkdir(parents=True, exist_ok=True)
        destino = destino_dir / f"{image_id}{ruta.suffix.lower()}"
        shutil.copy2(ruta, destino)
        os.chmod(destino, stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH)
        if sha256(destino) != h:
            raise IOError("La copia no coincide con el original (SHA-256 distinto)")
        try:
            from PIL import Image
            with Image.open(destino) as im:
                res = f"{im.width}x{im.height}"
        except Exception:
            res = ""
        fila = {c: "" for c in E.COLUMNAS_CAPTURAS} | dict(
            image_id=image_id, bunch_id=bunch_id, session_id=r.session_id, tipo_foto=tipo_foto,
            orden_en_sesion=str(len(cap[cap.session_id == r.session_id]) + 1), clase_real=r.clase_real,
            estado_verificacion=r.estado_verificacion, etiquetador=r.etiquetador, fecha_etiqueta=_ahora(),
            revisor_qc=r.revisor_qc, fecha_hora_captura=ts.isoformat(timespec="seconds"), fuente_timestamp=fuente,
            camara=camara, resolucion=res, medicion_valida="False", iluminacion=iluminacion, soporte=soporte,
            fondo=fondo, distancia_cm=str(distancia_cm), angulo=angulo, cara_racimo=cara_racimo,
            observaciones=observaciones, archivo_original=str(ruta), ruta_conservada=str(destino), sha256=h,
            bytes=str(ruta.stat().st_size), fecha_registro=_ahora(), registrado_por=registrado_por)
        self._escribir(pd.concat([cap, pd.DataFrame([fila])], ignore_index=True), self.f_capturas,
                       "registrar_foto", {k: fila[k] for k in ("image_id", "bunch_id", "sha256", "archivo_original")})
        return fila

    def marcar_lesion_visible(self, image_id: str, valor: str, revisor: str):
        """Revisión por foto: ¿se ve en ESTA foto el signo que justifica la clase del racimo?
        Para Leve/Alta, las fotos con 'no' se excluyen de las métricas por foto (se conservan)."""
        if valor not in E.LESION_VISIBLE:
            raise ValueError(f"valor ∈ {E.LESION_VISIBLE}")
        cap = self.capturas
        if image_id not in set(cap.image_id):
            raise KeyError(image_id)
        previo = cap.loc[cap.image_id == image_id, "lesion_visible"].iloc[0]
        cap.loc[cap.image_id == image_id, "lesion_visible"] = valor
        self._escribir(cap, self.f_capturas, "marcar_lesion_visible",
                       {"image_id": image_id, "previo": previo, "nuevo": valor, "revisor": revisor})

    def importar_carpeta(self, carpeta: str | Path, bunch_id: str, **campos) -> pd.DataFrame:
        """Registra todas las fotos de una carpeta como fotos de UN racimo (mismos campos)."""
        exts = {".jpg", ".jpeg", ".png"}
        filas = [self.registrar_foto(p, bunch_id, **campos)
                 for p in sorted(Path(carpeta).iterdir()) if p.suffix.lower() in exts]
        return pd.DataFrame(filas)

    def importar_desde_log(self, log_csv: str | Path, registrado_por: str = "",
                           correccion_reloj_s: float = 0.0) -> pd.DataFrame:
        """Registra las fotos de una sesión usando la bitácora de `captura_guiada.py`: cada foto con SUS
        propios fondo, soporte, ángulo, distancia, cara y hora de captura (no los mismos para toda la carpeta).
        Solo las fotos ligadas a un racimo (dataset, identificacion, detalle_lesion); las de sesión
        (sincronización, control, fondo vacío, referencia de color) quedan en su carpeta y en la bitácora.
        Idempotente: una foto ya registrada (mismo SHA-256) se omite y se informa."""
        log = pd.read_csv(log_csv, dtype=str, keep_default_na=False)
        log = log[(log.estado == "capturada") & (log.bunch_id != "")]
        ya = set(self.capturas.sha256)
        filas, omitidas = [], []
        for r in log.itertuples(index=False):
            if r.sha256 in ya:  # ya registrada, o repetida dentro de la bitácora (p. ej. fotograma viejo)
                omitidas.append(r.archivo); continue
            ya.add(r.sha256)
            filas.append(self.registrar_foto(
                r.archivo, r.bunch_id, soporte=r.soporte, fondo=r.fondo, distancia_cm=float(r.distancia_cm or 0),
                angulo=r.angulo, cara_racimo=r.cara_racimo, tipo_foto=r.tipo_foto, fecha_hora=r.fecha_hora_captura,
                correccion_reloj_s=correccion_reloj_s, observaciones=r.observaciones, registrado_por=registrado_por))
        if omitidas:
            print(f"{len(omitidas)} fotos omitidas por SHA-256 repetido (ya registradas o idénticas a otra de la "
                  f"bitácora; revise si son fotogramas viejos): {[Path(o).name for o in omitidas[:5]]}")
        print(f"Registradas: {len(filas)}")
        return pd.DataFrame(filas)

    # ------------------------------------------------------------------ mediciones ambientales
    def asociar_mediciones(self, mediciones_csv: str | Path, max_desfase_s: float = 60.0,
                           correccion_reloj_bd_s: float = 0.0, columnas=("id_medicion", "temperatura", "humedad", "fecha_hora")):
        """Asocia a cada foto la medición más cercana en el tiempo (exportación CSV de la tabla `mediciones`).
        Solo se acepta si |desfase| <= max_desfase_s. Lecturas 0/0 o fuera de rango físico se descartan.
        correccion_reloj_bd_s: segundos a SUMAR a la hora de la BD para llevarla a la hora local de captura
        (en la exportación del 28/11/2026 la BD estaba en UTC+1 → -21600 s respecto a UTC-5)."""
        idc, tc, hc, fc = columnas
        m = pd.read_csv(mediciones_csv)
        m["t"] = pd.to_datetime(m[fc]) + pd.to_timedelta(correccion_reloj_bd_s, unit="s")
        m = m[(m[hc] > 0) & (m[hc] <= 100) & (m[tc] > -10) & (m[tc] < 60)].sort_values("t")
        cap = self.capturas
        t = pd.to_datetime(cap.fecha_hora_captura)
        pos = np.searchsorted(m.t.values, t.values)
        n_ok = 0
        for k, (i, p) in enumerate(zip(cap.index, pos)):
            cands = [j for j in (p - 1, p) if 0 <= j < len(m)]
            if not cands or pd.isna(t.iloc[k]):
                continue
            j = min(cands, key=lambda j: abs((m.t.iloc[j] - t.iloc[k]).total_seconds()))
            d = (m.t.iloc[j] - t.iloc[k]).total_seconds()
            ok = abs(d) <= max_desfase_s
            cap.loc[i, ["desfase_medicion_s", "medicion_valida"]] = [f"{d:.0f}", str(ok)]
            if ok:
                cap.loc[i, ["temperature_c", "humidity_pct", "measurement_id", "measurement_timestamp"]] = [
                    str(m[tc].iloc[j]), str(m[hc].iloc[j]), str(m[idc].iloc[j]), m.t.iloc[j].isoformat()]
                n_ok += 1
            else:
                cap.loc[i, ["temperature_c", "humidity_pct", "measurement_id", "measurement_timestamp"]] = ["", "", "", ""]
        self._escribir(cap, self.f_capturas, "asociar_mediciones",
                       {"archivo": str(mediciones_csv), "max_desfase_s": max_desfase_s, "con_medicion": n_ok,
                        "sin_medicion": int(len(cap) - n_ok)})
        print(f"Fotos con medición sincronizada (|desfase| <= {max_desfase_s:.0f} s): {n_ok}/{len(cap)}")
        return cap

    # ------------------------------------------------------------------ resumen
    def resumen(self) -> pd.DataFrame:
        cap = self.capturas; cap = cap[cap.tipo_foto == "dataset"]
        if cap.empty:
            return pd.DataFrame()
        return (cap.groupby(["session_id", "clase_real"])
                .agg(racimos=("bunch_id", "nunique"), fotos=("image_id", "size"),
                     verificadas_QC=("estado_verificacion", lambda s: int((s == "verificada_QC").sum())),
                     con_medicion=("medicion_valida", lambda s: int((s == "True").sum())))
                .reset_index())


# ---------------------------------------------------------------------- plan de sesión
def planificar_sesion(session_id: str, racimos: dict[str, list[str]], fotos_por_racimo: int = 10,
                      fondos_secundarios=("linea_empaque", "cajas"), fotos_fondo_secundario: int = 4,
                      angulos=("superior_90", "oblicuo_45", "lateral_0"), distancias_cm=(25, 35, 45),
                      seed: int = 0, destino: str | Path | None = None) -> pd.DataFrame:
    """Orden de captura intercalado y contrabalanceado.

    racimos = {"Sano": ["R4-0001", ...], "Pudricion leve": [...], "Pudricion Alta": [...]}
    * Rondas: en cada ronda se fotografía un racimo de cada clase, en orden aleatorio.
    * Cada racimo se fotografía en dos pasadas separadas en el tiempo (mitad de sus fotos en cada una).
    * Las mismas combinaciones de fondo, ángulo y distancia se asignan a todas las clases.
    """
    rng = np.random.default_rng(seed)
    clases = list(racimos)
    n = min(len(v) for v in racimos.values())
    if any(len(v) != n for v in racimos.values()):
        raise ValueError("Use el mismo número de racimos por clase en cada sesión")
    # plantilla de condiciones por foto, idéntica para todas las clases
    cond = []
    for k in range(fotos_por_racimo):
        fondo = "neutro_gris" if k < fotos_por_racimo - fotos_fondo_secundario else \
            fondos_secundarios[(k - (fotos_por_racimo - fotos_fondo_secundario)) % len(fondos_secundarios)]
        soporte = "bandeja_gris_estandar" if fondo == "neutro_gris" else {
            "linea_empaque": "mesa_linea_empaque", "cajas": "caja_carton", "madera": "mesa_madera",
            "oscuro": "superficie_oscura"}.get(fondo, "otro")
        cond.append({"foto": k + 1, "fondo": fondo, "soporte": soporte, "angulo": angulos[k % len(angulos)],
                     "distancia_cm": distancias_cm[(k // len(angulos)) % len(distancias_cm)],
                     "cara_racimo": "A" if k % 2 == 0 else "B"})
    mitad = fotos_por_racimo // 2
    filas, orden = [], 0
    for pasada, fotos in ((1, cond[:mitad]), (2, cond[mitad:])):
        for ronda in range(n):
            for clase in rng.permutation(clases):
                b = racimos[clase][ronda]
                for c in fotos:
                    orden += 1
                    filas.append({"session_id": session_id, "orden": orden, "pasada": pasada, "ronda": ronda + 1,
                                  "bunch_id": b, "clase_real": clase, **c})
    plan = pd.DataFrame(filas)
    if destino:
        Path(destino).parent.mkdir(parents=True, exist_ok=True)
        plan.to_csv(destino, index=False, encoding="utf-8-sig")
    return plan
