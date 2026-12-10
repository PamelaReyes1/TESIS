"""Captura guiada de una sesión v4 con la ESP32-CAM por la red local (GET /capture), siguiendo el plan intercalado.

* Solo hace peticiones GET a la cámara de la LAN. Nunca llama a Render, FastAPI ni MariaDB, y no clasifica nada.
* Guarda el JPEG tal como lo envía la cámara (sin recomprimir) y una bitácora CSV con las condiciones de cada foto.
* Descarta fotogramas antes de guardar: con fb_count=1 y CAMERA_GRAB_WHEN_EMPTY, la primera respuesta puede ser
  un fotograma VIEJO (tomado antes de recolocar el racimo).
* Reanudable: si se interrumpe, al volver a ejecutarla continúa en el primer paso no capturado.
* Después de la sesión: RegistroV4(raiz).importar_desde_log(<bitácora>) registra las fotos con su racimo.

Uso (PowerShell, en el PC conectado a la misma red Wi-Fi que la cámara):
    python captura_guiada.py --plan "...\\planes_sesion\\plan_S4-001.csv" --raiz "...\\dataset_v4" --url http://192.168.1.50/capture
Prueba sin cámara:
    python captura_guiada.py --plan plan.csv --raiz C:\\tmp\\dataset_prueba --simular C:\\carpeta_con_jpgs --automatico
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import itertools
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

CAMPOS = ["paso", "session_id", "bunch_id", "clase_real", "tipo_foto", "pasada", "ronda", "foto_plan", "fondo", "soporte",
          "angulo", "distancia_cm", "cara_racimo", "instruccion", "estado", "archivo", "sha256", "bytes", "resolucion",
          "fecha_hora_captura", "fotogramas_descartados", "advertencias", "observaciones"]
FONDOS_SOPORTE = {"neutro_gris": "bandeja_gris_estandar", "linea_empaque": "mesa_linea_empaque", "cajas": "caja_carton",
                  "madera": "mesa_madera", "oscuro": "superficie_oscura"}
RES_ESPERADA = "640x480"
ANGULO_TXT = {"superior_90": "desde arriba (90°)", "oblicuo_45": "oblicuo (45°)", "lateral_0": "lateral (0°)"}


def pasos_de_sesion(plan: list[dict], fotos_detalle: int = 1) -> list[dict]:
    """Expande el plan intercalado con los pasos de sesión y de racimo que no entran al dataset."""
    s = plan[0]["session_id"]
    fondos = list(dict.fromkeys(r["fondo"] for r in plan))
    pasos = [dict(tipo_foto="sincronizacion_reloj", instruccion="Fotografíe la hora de la plataforma IoT / reloj con segundos"),
             dict(tipo_foto="referencia_color", fondo="neutro_gris", instruccion="Tarjeta gris/blanca sobre la bandeja, bajo la luz de la sesión"),
             dict(tipo_foto="control_vacio", fondo="neutro_gris", instruccion="Bandeja vacía, sin uvas"),
             dict(tipo_foto="control_vacio", fondo="neutro_gris", instruccion="Mano con guante sobre la bandeja, sin uvas"),
             dict(tipo_foto="control_vacio", fondo="cajas", instruccion="Caja de cartón vacía, sin uvas")]
    for f in fondos:
        for ang in ("superior_90", "oblicuo_45"):
            pasos.append(dict(tipo_foto="fondo_vacio", fondo=f, angulo=ang,
                              instruccion=f"Fondo '{f}' SIN uvas, {ANGULO_TXT[ang]}, misma luz"))
    ultimo = {}
    for i, r in enumerate(plan):
        ultimo[r["bunch_id"]] = i
    vistos = set()
    for i, r in enumerate(plan):
        b = r["bunch_id"]
        if b not in vistos:
            vistos.add(b)
            pasos.append(dict(tipo_foto="identificacion", bunch_id=b, clase_real=r["clase_real"], fondo="neutro_gris",
                              angulo="superior_90", distancia_cm="35",
                              instruccion=f"Racimo {b} JUNTO a su tarjeta {b}. Después RETIRE la tarjeta"))
        pasos.append(dict(tipo_foto="dataset", **{k: r[k] for k in ("bunch_id", "clase_real", "pasada", "ronda", "fondo",
                                                                     "angulo", "distancia_cm", "cara_racimo")},
                          foto_plan=r["foto"],
                          instruccion=(f"Racimo {b}: fondo '{r['fondo']}', {ANGULO_TXT.get(r['angulo'], r['angulo'])}, "
                                       f"{r['distancia_cm']} cm, cara {r['cara_racimo']}. Sin tarjeta, sin manos")))
        if i == ultimo[b] and r["clase_real"] != "Sano":
            for _ in range(fotos_detalle):
                pasos.append(dict(tipo_foto="detalle_lesion", bunch_id=b, clase_real=r["clase_real"], fondo="neutro_gris",
                                  angulo="superior_90", distancia_cm="15",
                                  instruccion=f"Racimo {b}: PRIMER PLANO (≈15 cm) de la zona con el signo de pudrición más claro"))
    pasos.append(dict(tipo_foto="referencia_color", fondo="neutro_gris",
                      instruccion="Tarjeta gris/blanca otra vez (comprueba si la luz cambió durante la sesión)"))
    out = []
    for n, p in enumerate(pasos, 1):
        f = p.get("fondo", "")
        out.append({c: "" for c in CAMPOS} | {"paso": f"{n:03d}", "session_id": s, "soporte": FONDOS_SOPORTE.get(f, "")}
                   | {k: str(v) for k, v in p.items()})
    return out


class Camara:
    def __init__(self, url: str | None, simular: Path | None, descartar: int, pausa: float, timeout: float = 15):
        self.url, self.descartar, self.pausa, self.timeout = url, descartar, pausa, timeout
        self.sim = itertools.cycle(sorted(p for p in simular.iterdir() if p.suffix.lower() in (".jpg", ".jpeg"))) if simular else None

    def _get(self) -> bytes:
        if self.sim:
            return next(self.sim).read_bytes()
        with urllib.request.urlopen(self.url, timeout=self.timeout) as r:
            if r.status != 200 or "image/jpeg" not in r.headers.get("Content-Type", ""):
                raise IOError(f"Respuesta inesperada de la cámara: {r.status} {r.headers.get('Content-Type')}")
            return r.read()

    def capturar(self) -> bytes:
        for _ in range(self.descartar):
            self._get(); time.sleep(self.pausa)
        datos = self._get()
        if not datos.startswith(b"\xff\xd8"):
            raise IOError("La respuesta no es un JPEG")
        return datos


def resolucion(datos: bytes) -> str:
    try:
        from PIL import Image
        with Image.open(io.BytesIO(datos)) as im:
            return f"{im.width}x{im.height}"
    except Exception:
        return ""


def leer_bitacora(f: Path) -> list[dict]:
    with open(f, encoding="utf-8-sig", newline="") as h:
        return list(csv.DictReader(h))


def escribir_bitacora(f: Path, filas: list[dict]):
    tmp = f.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8-sig", newline="") as h:
        w = csv.DictWriter(h, fieldnames=CAMPOS); w.writeheader(); w.writerows(filas)
    tmp.replace(f)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", required=True, help="CSV de planificar_sesion()")
    ap.add_argument("--raiz", required=True, help="Carpeta dataset_v4")
    ap.add_argument("--url", help="p. ej. http://esp32cam.local/capture o http://<IP>/capture")
    ap.add_argument("--simular", type=Path, help="Carpeta con JPEG para probar sin cámara")
    ap.add_argument("--descartar", type=int, default=2, help="Fotogramas descartados antes de guardar (defecto 2)")
    ap.add_argument("--pausa", type=float, default=0.6, help="Segundos entre fotogramas descartados")
    ap.add_argument("--detalle", type=int, default=1, help="Fotos de detalle de lesión por racimo leve/alta")
    ap.add_argument("--automatico", action="store_true", help="Sin preguntas (solo para pruebas con --simular)")
    a = ap.parse_args(argv)
    for flujo in (sys.stdout, sys.stderr):  # consola de Windows (cp1252): nunca fallar por un carácter
        try:
            flujo.reconfigure(errors="replace")
        except AttributeError:
            pass
    if not (a.url or a.simular):
        ap.error("Indique --url (cámara) o --simular (prueba)")
    if a.automatico and not a.simular:
        ap.error("--automatico solo se permite con --simular: en una sesión real cada foto se confirma")

    with open(a.plan, encoding="utf-8-sig", newline="") as h:
        plan = list(csv.DictReader(h))
    sesion = plan[0]["session_id"]
    base = Path(a.raiz) / "ingreso_pendiente" / sesion
    base.mkdir(parents=True, exist_ok=True)
    fbit = base / f"bitacora_captura_{sesion}.csv"
    pasos = leer_bitacora(fbit) if fbit.exists() else pasos_de_sesion(plan, a.detalle)
    if not fbit.exists():
        escribir_bitacora(fbit, pasos)
    cam = Camara(a.url, a.simular, a.descartar, a.pausa)
    anterior_sha = None
    pend = [p for p in pasos if p["estado"] not in ("capturada", "omitida")]
    print(f"Sesión {sesion}: {len(pasos)} pasos, {len(pend)} pendientes. Bitácora: {fbit}")
    print("Teclas: [Enter] capturar | r = repetir la anterior | s = saltar | q = salir (se puede reanudar)\n")
    i = 0
    while i < len(pasos):
        p = pasos[i]
        if p["estado"] in ("capturada", "omitida"):
            i += 1; continue
        hechos = sum(x["estado"] == "capturada" for x in pasos)
        print(f"[{hechos + 1}/{len(pasos)}] paso {p['paso']} | {p['tipo_foto'].upper()}"
              + (f" | {p['bunch_id']} ({p['clase_real']})" if p["bunch_id"] else ""))
        print(f"   -> {p['instruccion']}")
        op = "" if a.automatico else input("   ").strip().lower()
        if op == "q":
            print("Interrumpido. Vuelva a ejecutar el mismo comando para continuar."); break
        if op == "s":
            p["estado"] = "omitida"; p["observaciones"] = input("   motivo: ") if not a.automatico else "omitida"
            escribir_bitacora(fbit, pasos); i += 1; continue
        if op == "r":
            previos = [k for k in range(i) if pasos[k]["estado"] == "capturada"]
            if previos:
                k = previos[-1]
                pasos[k]["estado"] = "repetir"; pasos[k]["observaciones"] = "repetida por el operador"
                i = k; continue
        try:
            datos = cam.capturar()
        except Exception as e:  # cámara apagada, Wi-Fi, tiempo agotado
            print(f"   ERROR: no se pudo capturar: {e}. Revise la cámara y pulse Enter para reintentar.")
            continue
        h = hashlib.sha256(datos).hexdigest()
        adv = []
        res = resolucion(datos)
        if res and res != RES_ESPERADA and p["tipo_foto"] == "dataset":
            adv.append(f"resolucion {res} (se esperaba {RES_ESPERADA}: ¿PSRAM?)")
        if h == anterior_sha and not a.simular:
            adv.append("IDENTICA a la foto anterior (posible fotograma viejo)")
        if len(datos) < 8000:
            adv.append(f"archivo muy pequeño ({len(datos)} B): ¿escena muy oscura?")
        carpeta = base / (p["bunch_id"] or "_sesion")
        carpeta.mkdir(parents=True, exist_ok=True)
        nombre = f"{sesion}_{p['bunch_id'] + '_' if p['bunch_id'] else ''}p{p['paso']}_{p['tipo_foto']}.jpg"
        destino = carpeta / nombre
        if destino.exists():  # una repetición conserva la versión anterior
            destino.rename(destino.with_name(destino.stem + f"_descartada_{datetime.now():%H%M%S}.jpg"))
        destino.write_bytes(datos)
        p.update(estado="capturada", archivo=str(destino), sha256=h, bytes=str(len(datos)), resolucion=res,
                 fecha_hora_captura=datetime.now().isoformat(timespec="seconds"),
                 fotogramas_descartados=str(a.descartar), advertencias="; ".join(adv))
        escribir_bitacora(fbit, pasos)
        anterior_sha = h
        print(f"   OK {nombre} ({len(datos) // 1024} KB{', ' + res if res else ''})" + (f"  ATENCION: {'; '.join(adv)}" if adv else ""))
        i += 1
    falt = [p for p in pasos if p["estado"] not in ("capturada", "omitida")]
    print(f"\nCapturadas: {sum(p['estado'] == 'capturada' for p in pasos)} | omitidas: "
          f"{sum(p['estado'] == 'omitida' for p in pasos)} | pendientes: {len(falt)}")
    if not falt:
        print(f"Sesión completa. Siguiente paso: RegistroV4(raiz).importar_desde_log(r'{fbit}')")
    return 0


if __name__ == "__main__":
    sys.exit(main())
