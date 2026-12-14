"""Auditoría de la asociación foto <-> medición en el sistema publicado (SOLO LECTURA: GET /imagenes y GET /mediciones).

Las dos fechas (imagenes.fecha_hora y mediciones.fecha_hora) proceden del MISMO reloj de MariaDB (DEFAULT
CURRENT_TIMESTAMP), así que su diferencia es válida aunque el desfase con la hora real no esté verificado.
Para cada foto con medición asociada calcula cuántos segundos las separan y qué haría la regla propuesta
(medición más cercana dentro de ±60 s; si no, "sin medición"). Limitación: GET /mediciones solo devuelve las
50 últimas; una medición fuera de esa lista se marca como 'fuera_de_la_lista'."""
import json, sys, urllib.request
from datetime import datetime
from pathlib import Path
import pandas as pd
from comun_nuevo import W  # noqa: E402
API = "https://api-tesis-pamela.onrender.com"
sys.path.insert(0, str(W / "scripts"))
from capturar_y_clasificar import avisos_dht11  # noqa: E402


def get(r):
    with urllib.request.urlopen(urllib.request.Request(f"{API}{r}", headers={"User-Agent": "auditoria-tesis"}), timeout=90) as x:
        return json.loads(x.read()), x.headers.get("Date")


t = lambda s: datetime.fromisoformat(str(s).replace("Z", "+00:00"))
imgs, fecha_img = get("/imagenes"); meds, fecha_med = get("/mediciones")
M = {m["id_medicion"]: m for m in meds}
filas = []
for i in imgs:
    ti = t(i["fecha_hora"]); f = dict(id_imagen=i["id_imagen"], fecha_hora_imagen_bd=i["fecha_hora"], modelo=i["modelo_cnn"],
                                       resultado_mostrado=i["resultado"], clase_propuesta=i["clase_propuesta"], estado_decision=i["estado_decision"],
                                       id_medicion_asociada=i["id_medicion"], temperatura=i["temperatura"], humedad=i["humedad"])
    if i["id_medicion"] is not None:
        m = M.get(i["id_medicion"])
        if m:
            f["diferencia_s_asociada"] = round((t(m["fecha_hora"]) - ti).total_seconds())
        else:
            antes = [x for x in meds if x["id_medicion"] < i["id_medicion"]]
            f["diferencia_s_asociada"] = "fuera_de_la_lista"
    if ti < t(meds[0]["fecha_hora"]) - pd.Timedelta(seconds=60):
        f["regla_propuesta"] = "no evaluable: anterior a las 50 mediciones que devuelve GET /mediciones"; filas.append(f); continue
    cerca = min(meds, key=lambda x: abs((t(x["fecha_hora"]) - ti).total_seconds()))
    d = (t(cerca["fecha_hora"]) - ti).total_seconds()
    f["regla_propuesta"] = (f"asociar id {cerca['id_medicion']} (Δ {d:+.0f} s)" if abs(d) <= 60 else "sin medición (ninguna en ±60 s)")
    if abs(d) <= 60: f["avisos_sensor_regla"] = ";".join(avisos_dht11(float(cerca["temperatura"]), float(cerca["humedad"])))
    filas.append(f)
df = pd.DataFrame(filas)
out = W / "07_demostracion"; out.mkdir(exist_ok=True)
df.to_csv(out / "auditoria_asociacion_ambiental.csv", index=False, encoding="utf-8-sig")
hum = pd.Series([float(m["humedad"]) for m in meds]); tem = pd.Series([float(m["temperatura"]) for m in meds])
res = dict(consultado_utc=fecha_img, imagenes=len(imgs), con_medicion_asociada=int(df.id_medicion_asociada.notna().sum()),
           mostradas_como_revision_manual=int((df.resultado_mostrado == "Revision manual").sum()),
           mediciones_en_lista=len(meds), rango_lista=[meds[0]["fecha_hora"], meds[-1]["fecha_hora"]],
           humedad_fuera_rango_DHT11=int(((hum > 90) | (hum < 20)).sum()), humedad_cero=int((hum == 0).sum()),
           temperatura_rango=[float(tem.min()), float(tem.max())],
           asociaciones=df[df.id_medicion_asociada.notna()][["id_imagen", "fecha_hora_imagen_bd", "id_medicion_asociada", "diferencia_s_asociada",
                                                              "regla_propuesta"]].head(15).to_dict("records"))
(out / "auditoria_asociacion_ambiental.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
print(json.dumps({k: v for k, v in res.items() if k != "asociaciones"}, indent=1, ensure_ascii=False))
print(df[df.id_medicion_asociada.notna()][["id_imagen", "fecha_hora_imagen_bd", "id_medicion_asociada", "diferencia_s_asociada", "regla_propuesta"]].head(26).to_string())
