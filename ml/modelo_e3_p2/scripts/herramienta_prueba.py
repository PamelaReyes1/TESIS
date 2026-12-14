"""Herramienta visual LOCAL de prueba del modelo E3_P2 (solo 127.0.0.1; no toca Render, FastAPI ni MariaDB).

Permite elegir una o varias fotografías desde el navegador y muestra, para cada una:
  - la clase predicha SIEMPRE (con aviso si la confianza es < 60 %, nunca se oculta),
  - las tres probabilidades,
  - la entrada exacta que recibe el modelo (recorte del racimo, 224 x 224),
  - el mapa de atribución Grad-CAM de la clase predicha,
  - el estado de la máscara y los tiempos.
Por defecto las fotos se procesan en memoria. Con --guardar se conservan la entrada, el Grad-CAM y una fila por
predicción (nombre, SHA-256, clase, tres probabilidades y tiempos) en la carpeta indicada; la foto original no se copia.

Uso (WSL):  python3 scripts/herramienta_prueba.py [--modelo <carpeta final>] [--puerto 8765] [--guardar <carpeta>]
Después abrir http://127.0.0.1:8765 en el navegador de Windows."""
import argparse, base64, csv, hashlib, json, os, sys, time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import unquote
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from comun_nuevo import W, CLASES, TAM  # noqa: E402
from predecir_nuevo import preparar_bgr, UMBRAL_AVISO  # noqa: E402
from evaluar_final import gradcam_mapas  # noqa: E402

MAX_BYTES = 15 * 2**20
PAGINA = r"""<!DOCTYPE html><html lang="es"><head><meta charset="utf-8"><title>Prueba local E3_P2</title>
<style>
body{font-family:system-ui,Segoe UI,sans-serif;margin:0;background:#f4f5f2;color:#1d1f1c}
header{background:#24402b;color:#fff;padding:14px 22px}header h1{margin:0;font-size:19px}
header p{margin:4px 0 0;font-size:13px;opacity:.85}
main{padding:18px 22px;max-width:1250px}
.aviso{background:#fff6df;border:1px solid #e6cf8f;padding:9px 12px;border-radius:6px;font-size:13px;margin-bottom:14px}
.controles{display:flex;gap:12px;align-items:center;margin-bottom:16px}
label.boton{background:#2f6b3b;color:#fff;padding:9px 16px;border-radius:6px;cursor:pointer;font-size:14px}
input[type=file]{display:none}
.tarjeta{background:#fff;border-radius:8px;box-shadow:0 1px 3px #0002;margin-bottom:16px;padding:14px}
.cab{display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:8px}
.clase{font-size:20px;font-weight:600}.baja{color:#9a5b00;font-size:13px;font-weight:600}
.nombre{font-size:12px;color:#666;word-break:break-all}
.imgs{display:flex;gap:12px;margin:10px 0;flex-wrap:wrap}
figure{margin:0}figure img{height:224px;border-radius:4px;border:1px solid #ddd;display:block}
figcaption{font-size:12px;color:#555;margin-top:4px;text-align:center}
.barras div.f{display:grid;grid-template-columns:130px 1fr 58px;align-items:center;gap:8px;font-size:13px;margin:3px 0}
.pista{background:#e8ebe6;border-radius:3px;height:13px}.relleno{height:13px;border-radius:3px;background:#7d8c79}
.sel .relleno{background:#2f6b3b}.sel{font-weight:600}
.meta{font-size:12px;color:#555;margin-top:6px}.error{color:#a3261b}
</style></head><body>
<header><h1>Prueba local del modelo E3_P2 (MobileNetV3Large, recorte del racimo)</h1>
<p>Modelo: __MODELO__ · SHA-256 __SHA__…</p></header>
<main>
<div class="aviso"><b>Uso experimental.</b> El modelo se validó con racimos sueltos sobre la mesa de madera del dataset
(F1 interno 0,91). Con fotos de otras escenas acertó alrededor del 50 % (evaluación externa exploratoria).
La clase se muestra siempre; una confianza alta <b>no</b> demuestra que la predicción sea correcta. Temperatura y humedad no intervienen.</div>
<div class="controles"><label class="boton">Elegir fotografías…<input id="f" type="file" accept="image/*" multiple></label>
<span id="estado" style="font-size:13px;color:#555"></span></div>
<div id="res"></div>
</main>
<script>
const CL = __CLASES__;
document.getElementById('f').addEventListener('change', async ev => {
  const files = [...ev.target.files]; const est = document.getElementById('estado');
  for (let i = 0; i < files.length; i++) {
    est.textContent = `Procesando ${i + 1} de ${files.length}…`;
    const f = files[i]; const card = document.createElement('div'); card.className = 'tarjeta';
    document.getElementById('res').prepend(card);
    try {
      const r = await fetch('/predecir', {method: 'POST', body: f, headers: {'X-Nombre': encodeURIComponent(f.name)}});
      const d = await r.json(); if (!r.ok) throw new Error(d.error || r.status);
      const k = d.probabilidades.indexOf(Math.max(...d.probabilidades));
      card.innerHTML = `<div class="cab"><div><span class="clase">${d.clase}</span> ${(100 * d.confianza).toFixed(1)} %
        ${d.confianza_baja ? '<span class="baja"> · confianza baja: revisar</span>' : ''}</div>
        <div class="nombre">${f.name}</div></div>
        <div class="imgs"><figure><img src="data:image/jpeg;base64,${d.original}"><figcaption>original</figcaption></figure>
        <figure><img src="data:image/jpeg;base64,${d.entrada}"><figcaption>entrada exacta del modelo (224×224)</figcaption></figure>
        <figure><img src="data:image/jpeg;base64,${d.gradcam}"><figcaption>Grad-CAM de la clase predicha</figcaption></figure></div>
        <div class="barras">${CL.map((c, j) => `<div class="f ${j === k ? 'sel' : ''}"><span>${c}</span>
          <div class="pista"><div class="relleno" style="width:${(100 * d.probabilidades[j]).toFixed(1)}%"></div></div>
          <span>${(100 * d.probabilidades[j]).toFixed(1)} %</span></div>`).join('')}</div>
        <div class="meta">Racimo segmentado: ${(100 * d.fraccion_mascara).toFixed(1)} % de la imagen${d.fraccion_mascara < 0.02 ? ' (casi nada: la entrada puede no contener un racimo)' : ''}
         · máscara ${d.ms_mascara} ms · modelo ${d.ms_modelo} ms · ${d.ancho}×${d.alto} px</div>`;
    } catch (e) { card.innerHTML = `<div class="error">${f.name}: ${e.message}</div>`; }
  }
  est.textContent = `${files.length} foto(s) procesada(s).`; ev.target.value = '';
});
</script></body></html>"""


def jpg64(rgb, lado=None):
    import cv2
    if lado:
        f = lado / max(rgb.shape[:2]); rgb = cv2.resize(rgb, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    ok, b = cv2.imencode(".jpg", cv2.cvtColor(np.asarray(rgb, np.uint8), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return base64.b64encode(b.tobytes()).decode()


class Motor:
    def __init__(self, carpeta):
        import keras
        if not (carpeta / "configuracion.json").exists():
            raise SystemExit(f"Falta configuracion.json en {carpeta}")
        cfg = json.loads((carpeta / "configuracion.json").read_text(encoding="utf-8"))
        self.ruta = carpeta / cfg["modelo"]; self.args = cfg["args"]
        if not self.ruta.exists():
            raise SystemExit(f"Falta el modelo {self.ruta}. No está en este repositorio: copie el .keras desde el repositorio privado "
                             "servicio-ia-uvas (models/) o indique su carpeta con --modelo")
        self.sha = hashlib.sha256(self.ruta.read_bytes()).hexdigest()
        if self.sha != cfg["sha256_modelo"]:
            raise SystemExit("El SHA-256 del modelo no coincide con su configuracion.json")
        self.modelo = keras.models.load_model(self.ruta, compile=False); self.lock = Lock()
        self.modelo.predict(np.zeros((1, TAM, TAM, 3), np.float32), verbose=0)   # calentamiento: el tiempo mostrado es el de régimen

    def predecir(self, datos):
        import cv2
        bgr = cv2.imdecode(np.frombuffer(datos, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("El archivo no es una imagen válida")
        x, M, tm = preparar_bgr(bgr, self.args["entrada"], self.args.get("normalizar_luz", False))
        with self.lock:
            t0 = time.perf_counter(); p = self.modelo.predict(x[None].astype(np.float32), verbose=0)[0]; ti = time.perf_counter() - t0
            cam = gradcam_mapas(self.modelo, x[None])[0]
        k = int(p.argmax())
        mapa = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)[..., ::-1]
        sup = np.uint8(.55 * x + .45 * mapa)
        return dict(clase=CLASES[k], confianza=float(p[k]), confianza_baja=bool(p[k] < UMBRAL_AVISO),
                    probabilidades=[float(v) for v in p], original=jpg64(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), 420),
                    entrada=jpg64(x), gradcam=jpg64(sup), fraccion_mascara=float((np.asarray(M) > 127).mean()),
                    ms_mascara=round(1000 * tm), ms_modelo=round(1000 * ti), ancho=int(bgr.shape[1]), alto=int(bgr.shape[0]))


def guardar(carpeta, nombre, datos, r, motor):
    """Añade una fila a registro_herramienta.csv y guarda la entrada exacta y el Grad-CAM. Nunca sobrescribe filas."""
    carpeta.mkdir(parents=True, exist_ok=True); ahora = datetime.now(); sha = hashlib.sha256(datos).hexdigest()
    base = f"{ahora:%Y%m%d_%H%M%S_%f}_{sha[:8]}"
    for k in ("entrada", "gradcam"):
        (carpeta / f"{base}_{k}.jpg").write_bytes(base64.b64decode(r[k]))
    fila = {"fecha": ahora.isoformat(timespec="seconds"), "archivo": nombre, "sha256": sha, "clase_predicha": r["clase"],
            "confianza": round(r["confianza"], 4), **{f"p_{c}": round(v, 4) for c, v in zip(CLASES, r["probabilidades"])},
            "aviso_confianza_baja": r["confianza_baja"], "fraccion_mascara": round(r["fraccion_mascara"], 3),
            "ms_mascara": r["ms_mascara"], "ms_modelo": r["ms_modelo"], "modelo_sha256": motor.sha, "imagenes": base}
    reg = carpeta / "registro_herramienta.csv"; nuevo = not reg.exists()
    with open(reg, "a", newline="", encoding="utf-8-sig" if nuevo else "utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(fila)); nuevo and w.writeheader(); w.writerow(fila)


def servidor(motor, puerto, destino=None):
    candado = Lock()
    pagina = (PAGINA.replace("__MODELO__", motor.ruta.name).replace("__SHA__", motor.sha[:16])
              .replace("__CLASES__", json.dumps(CLASES))).encode("utf-8")

    class H(BaseHTTPRequestHandler):
        def _resp(self, cod, cuerpo, tipo):
            self.send_response(cod); self.send_header("Content-Type", tipo); self.send_header("Content-Length", str(len(cuerpo)))
            self.end_headers(); self.wfile.write(cuerpo)

        def do_GET(self):
            if self.path in ("/", "/index.html"): self._resp(200, pagina, "text/html; charset=utf-8")
            else: self._resp(404, b"no encontrado", "text/plain")

        def do_POST(self):
            if self.path != "/predecir": return self._resp(404, b"{}", "application/json")
            n = int(self.headers.get("Content-Length", 0))
            if not 0 < n <= MAX_BYTES:
                return self._resp(413, json.dumps({"error": "Imagen vacía o mayor de 15 MB"}).encode(), "application/json")
            try:
                datos = self.rfile.read(n); r = motor.predecir(datos); cod = 200
                if destino:
                    with candado: guardar(destino, Path(unquote(self.headers.get("X-Nombre", ""))).name, datos, r, motor)
            except Exception as e:  # el error se muestra tal cual al usuario
                r, cod = {"error": str(e)[:300]}, 400
            self._resp(cod, json.dumps(r).encode(), "application/json")

        def log_message(self, fmt, *a):
            sys.stderr.write("%s %s\n" % (self.command, self.path))

    print(f"Herramienta lista en http://127.0.0.1:{puerto}  (modelo {motor.ruta.name}, SHA-256 {motor.sha[:12]}…)", flush=True)
    ThreadingHTTPServer(("127.0.0.1", puerto), H).serve_forever()


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--modelo", default=str(W / "03_experimentos/final/FINAL_E3_P2"))
    a.add_argument("--puerto", type=int, default=8765)
    a.add_argument("--guardar", help="carpeta donde se registran las predicciones (por defecto no se guarda nada)")
    a = a.parse_args()
    servidor(Motor(Path(a.modelo)), a.puerto, Path(a.guardar) if a.guardar else None)
