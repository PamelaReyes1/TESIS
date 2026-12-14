"""Flujo LOCAL de demostración: ESP32-CAM -> E3_P2 -> contexto ambiental del DHT11 (sin depender de Render para clasificar).

Qué hace (no modifica firmware, Render, FastAPI ni MariaDB):
 1. Captura: GET http://<camara>/capture (ruta LAN que ya existe en ESP32CAM_Remota.ino; no sube nada a la nube).
    Por defecto descarta el primer fotograma (--descartar 1): con fb_count=1 y CAMERA_GRAB_WHEN_EMPTY el primer
    buffer puede haberse llenado tiempo antes de la petición.  Alternativa: --archivo <foto> para analizar una foto ya tomada.
 2. Guarda el JPEG original intacto (con su SHA-256) en 07_demostracion/capturas/.
 3. Clasifica con E3_P2: la clase predicha SIEMPRE, sus 3 probabilidades, la entrada exacta y el Grad-CAM.
    Una confianza < 60 % añade un aviso; nunca sustituye la clase.
 4. Contexto ambiental (opcional): lee GET /mediciones (solo lectura) y asocia la medición más cercana SOLO si
    está dentro de ±60 s de la captura, usando el desfase horario VERIFICADO de la base de datos
    (07_demostracion/desfase_verificado.json, ver --verificar-desfase). Sin desfase verificado o fuera de la ventana:
    "sin medición asociada". Marca las lecturas fuera del rango del DHT11. El ambiente NUNCA cambia la clase.
 5. Añade una fila a 07_demostracion/registro_pruebas.csv y guarda un panel PNG.

Uso (WSL):
  python3 scripts/capturar_y_clasificar.py --camara http://esp32cam.local
  python3 scripts/capturar_y_clasificar.py --camara http://<IP-de-la-camara> --etiqueta "Sano" --nota "racimo 3, luz de lámpara"
  python3 scripts/capturar_y_clasificar.py --archivo foto.jpg --sin-ambiente
  python3 scripts/capturar_y_clasificar.py --verificar-desfase          (con el NodeMCU enviando cada 30 s)"""
import argparse, base64, csv, hashlib, json, os, sys, time, urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from comun_nuevo import W, CLASES  # noqa: E402

DEMO = W / "07_demostracion"
API = "https://api-tesis-pamela.onrender.com"
ECUADOR = timezone(timedelta(hours=-5))
VENTANA_S = 60
DHT11 = dict(temp_min=0.0, temp_max=50.0, hum_min=20.0, hum_max=90.0)   # rango de medida del fabricante
DESFASE = DEMO / "desfase_verificado.json"
CAMPOS = ["fecha_utc", "fecha_ecuador", "fuente", "archivo", "sha256", "ancho", "alto", "ms_captura", "clase_predicha", "confianza",
          "p_Pudricion Alta", "p_Pudricion leve", "p_Sano", "aviso_confianza_baja", "fraccion_mascara", "ms_mascara", "ms_modelo",
          "estado_ambiente", "id_medicion", "temperatura", "humedad", "diferencia_s", "avisos_sensor", "modelo_sha256",
          "etiqueta_real_qc", "nota"]


def http_get(url, timeout=20):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "demo-local-tesis"}), timeout=timeout) as r:
        return r.read(), r.headers


def mediciones(api):
    datos, cab = http_get(f"{api.rstrip('/')}/mediciones", timeout=90)
    return json.loads(datos), cab.get("Date")


def instante_bd(x):
    """fecha_hora tal como la serializa el backend (el sufijo Z no garantiza que sea UTC real)."""
    return datetime.fromisoformat(str(x["fecha_hora"]).replace("Z", "+00:00"))


def avisos_dht11(t, h):
    a = []
    if t == 0 and h == 0 or h == 0: a.append("lectura_fallida_probable(humedad=0)")
    if not DHT11["hum_min"] <= h <= DHT11["hum_max"] and h != 0: a.append(f"humedad_fuera_de_rango_DHT11({h:g}%>{DHT11['hum_max']:g}%)" if h > DHT11["hum_max"] else f"humedad_fuera_de_rango_DHT11({h:g}%)")
    if not DHT11["temp_min"] <= t <= DHT11["temp_max"]: a.append(f"temperatura_fuera_de_rango_DHT11({t:g}C)")
    if t == 0 and h != 0: a.append("temperatura_0_sospechosa")
    return a


def verificar_desfase(api, espera_max=120):
    """Con el NodeMCU enviando cada 30 s: detecta la llegada de una medición NUEVA y compara su fecha_hora con la hora UTC
    real (reloj del PC sincronizado por NTP) en que apareció. Desfase = fecha_bd - UTC real, redondeado a la hora."""
    datos, _ = mediciones(api); ult = max(x["id_medicion"] for x in datos); t0 = time.time()
    print(f"Última medición id {ult}; esperando una nueva (máx {espera_max} s)…", flush=True)
    while time.time() - t0 < espera_max:
        time.sleep(5)
        antes = datetime.now(timezone.utc); datos, _ = mediciones(api); despues = datetime.now(timezone.utc)
        nuevas = [x for x in datos if x["id_medicion"] > ult]
        if nuevas:
            x = min(nuevas, key=lambda z: z["id_medicion"])
            real = antes + (despues - antes) / 2
            bruto = (instante_bd(x) - real).total_seconds()
            horas = round(bruto / 3600)
            res = dict(fecha_verificacion_utc=real.isoformat(timespec="seconds"), id_medicion=x["id_medicion"], fecha_hora_bd=x["fecha_hora"],
                       diferencia_bruta_s=round(bruto, 1), desfase_horas=horas, residuo_s=round(bruto - horas * 3600, 1),
                       nota="desfase = fecha_hora de la BD - UTC real; la medición pudo insertarse hasta 5 s antes de detectarse")
            if abs(res["residuo_s"]) > 300:
                print("El residuo supera 5 min: el reloj de la BD no difiere en horas enteras. NO se guarda.", res); return None
            DEMO.mkdir(exist_ok=True); DESFASE.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
            print("Desfase verificado y guardado:", res); return res
    print("No llegó ninguna medición nueva: el NodeMCU no está enviando. No se puede verificar el desfase."); return None


def contexto_ambiental(api, t_captura_utc):
    if not DESFASE.exists():
        return dict(estado_ambiente="sin_medicion_asociada: desfase horario de la BD no verificado (ejecute --verificar-desfase)")
    d = json.loads(DESFASE.read_text(encoding="utf-8"))
    try:
        datos, _ = mediciones(api)
    except Exception as e:
        return dict(estado_ambiente=f"sin_medicion_asociada: API no disponible ({str(e)[:80]})")
    mejor = None
    for x in datos:
        t_real = instante_bd(x) - timedelta(hours=d["desfase_horas"])
        dif = (t_real - t_captura_utc).total_seconds()
        if mejor is None or abs(dif) < abs(mejor[1]): mejor = (x, dif)
    if mejor is None or abs(mejor[1]) > VENTANA_S:
        extra = f" (la más cercana está a {mejor[1]:+.0f} s)" if mejor else ""
        return dict(estado_ambiente=f"sin_medicion_asociada: ninguna dentro de ±{VENTANA_S} s{extra}")
    x, dif = mejor; t, h = float(x["temperatura"]), float(x["humedad"])
    return dict(estado_ambiente="asociada", id_medicion=x["id_medicion"], temperatura=t, humedad=h, diferencia_s=round(dif, 1),
                avisos_sensor=";".join(avisos_dht11(t, h)))


def panel(fila, r, destino):
    import cv2, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    dec = lambda b: cv2.cvtColor(cv2.imdecode(np.frombuffer(base64.b64decode(b), np.uint8), 1), cv2.COLOR_BGR2RGB)
    fig, ax = plt.subplots(1, 3, figsize=(11, 4.1))
    for a, k, t in zip(ax, ("original", "entrada", "gradcam"), ("original", "entrada exacta del modelo", "Grad-CAM (clase predicha)")):
        a.imshow(dec(r[k])); a.set_title(t, fontsize=9); a.axis("off")
    aviso = "  (confianza baja: revisar)" if r["confianza_baja"] else ""
    amb = (f"T {fila['temperatura']:g} °C, HR {fila['humedad']:g} % (Δ {fila['diferencia_s']:+.0f} s) {fila.get('avisos_sensor') or ''}"
           if fila["estado_ambiente"] == "asociada" else fila["estado_ambiente"])
    fig.suptitle(f"Predicción: {r['clase']} {r['confianza']:.1%}{aviso}   |   " +
                 "  ".join(f"{c}: {v:.1%}" for c, v in zip(CLASES, r["probabilidades"])) +
                 f"\nContexto ambiental (no interviene en la clase): {amb}\n{fila['fecha_ecuador']} (UTC−5) · {fila['fuente']} · "
                 f"modelo {r['ms_modelo']} ms · máscara {r['ms_mascara']} ms", fontsize=9)
    fig.savefig(destino, dpi=90, bbox_inches="tight"); plt.close(fig)


def main():
    a = argparse.ArgumentParser()
    g = a.add_mutually_exclusive_group(required=True)
    g.add_argument("--camara", help="URL base de la ESP32-CAM en la LAN, p. ej. http://esp32cam.local")
    g.add_argument("--archivo", help="analizar una foto ya tomada")
    g.add_argument("--verificar-desfase", action="store_true")
    a.add_argument("--descartar", type=int, default=1, help="fotogramas que se descartan antes del válido")
    a.add_argument("--api", default=API, help="backend para LEER mediciones (GET /mediciones)")
    a.add_argument("--sin-ambiente", action="store_true")
    a.add_argument("--etiqueta", default="", help="clase real si QC la conoce (no se usa para predecir)")
    a.add_argument("--nota", default="")
    a.add_argument("--modelo", default=str(W / "03_experimentos/final/FINAL_E3_P2"))
    a = a.parse_args()
    if a.verificar_desfase:
        verificar_desfase(a.api); return
    (DEMO / "capturas").mkdir(parents=True, exist_ok=True); (DEMO / "paneles").mkdir(exist_ok=True)
    ms_cap = ""
    if a.camara:
        base = a.camara.rstrip("/")
        try:
            for _ in range(a.descartar): http_get(f"{base}/capture", timeout=15)
        except Exception as e:
            raise SystemExit(f"No se pudo contactar con la cámara en {base}: {e}. Compruebe que la ESP32-CAM está encendida, en la misma red y use su IP (el monitor serie la muestra) si .local no resuelve.")
        t0 = time.perf_counter(); datos, _ = http_get(f"{base}/capture", timeout=15); ms_cap = round(1000 * (time.perf_counter() - t0))
        t_cap = datetime.now(timezone.utc); fuente = f"esp32cam {base}"
    else:
        datos = Path(a.archivo).read_bytes(); t_cap = datetime.now(timezone.utc); fuente = f"archivo {Path(a.archivo).name}"
    if datos[:2] != b"\xff\xd8":
        raise SystemExit("La respuesta no es un JPEG (¿la URL es la cámara?)")
    nombre = f"{t_cap.astimezone(ECUADOR):%Y%m%d_%H%M%S}_{'esp32' if a.camara else 'archivo'}.jpg"
    (DEMO / "capturas" / nombre).write_bytes(datos)
    from herramienta_prueba import Motor
    motor = Motor(Path(a.modelo)); r = motor.predecir(datos)
    fila = dict(fecha_utc=t_cap.isoformat(timespec="seconds"), fecha_ecuador=f"{t_cap.astimezone(ECUADOR):%Y-%m-%d %H:%M:%S}",
                fuente=fuente, archivo=f"capturas/{nombre}", sha256=hashlib.sha256(datos).hexdigest(), ancho=r["ancho"], alto=r["alto"],
                ms_captura=ms_cap, clase_predicha=r["clase"], confianza=round(r["confianza"], 4),
                **{f"p_{c}": round(v, 4) for c, v in zip(CLASES, r["probabilidades"])}, aviso_confianza_baja=r["confianza_baja"],
                fraccion_mascara=round(r["fraccion_mascara"], 3), ms_mascara=r["ms_mascara"], ms_modelo=r["ms_modelo"],
                modelo_sha256=motor.sha[:16], etiqueta_real_qc=a.etiqueta, nota=a.nota)
    if a.sin_ambiente:
        fila["estado_ambiente"] = "no_consultado (--sin-ambiente)"
    elif a.archivo:
        fila["estado_ambiente"] = "no_aplica: foto de archivo sin hora de captura verificada"
    else:
        fila.update(contexto_ambiental(a.api, t_cap))
    reg = DEMO / "registro_pruebas.csv"; nuevo = not reg.exists()
    with open(reg, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=CAMPOS); nuevo and w.writeheader(); w.writerow({k: fila.get(k, "") for k in CAMPOS})
    panel(fila, r, DEMO / "paneles" / nombre.replace(".jpg", ".png"))
    print(f"{fila['fecha_ecuador']} | {fuente} | {r['ancho']}x{r['alto']} | captura {ms_cap or '-'} ms")
    print(f"Clase predicha: {r['clase']} {r['confianza']:.1%}{'  (confianza baja: revisar)' if r['confianza_baja'] else ''} | " +
          " | ".join(f"{c} {v:.1%}" for c, v in zip(CLASES, r["probabilidades"])) + f" | modelo {r['ms_modelo']} ms, máscara {r['ms_mascara']} ms")
    print("Ambiente:", {k: fila.get(k) for k in ("estado_ambiente", "id_medicion", "temperatura", "humedad", "diferencia_s", "avisos_sensor") if fila.get(k) not in (None, "")})
    print("Guardado:", DEMO / "capturas" / nombre, "| panel y fila en registro_pruebas.csv")


if __name__ == "__main__":
    main()
