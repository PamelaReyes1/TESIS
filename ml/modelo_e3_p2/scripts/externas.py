"""Lista del conjunto externo (fotos de fuera de las 3 sesiones) con etiqueta de clase provisional.
Solo lectura. Nunca se usa para entrenar ni para elegir configuraciones del modelo nuevo."""
import hashlib, sys
from pathlib import Path
import pandas as pd, cv2
from comun_nuevo import W, PT  # noqa: E402
ext = pd.read_csv(PT / "validacion_mobilenetv2_v3/15_etiquetado_externo/etiquetas_externas.csv", dtype=str, keep_default_na=False)
inv = pd.read_csv(W / "00_auditoria/inventario_dataset.csv")
def resolver(r):
    p = Path(r); q = PT / "pruebas_manual/entrada" / p.name
    return str(p) if p.exists() else (str(q) if q.exists() else "")
ext = ext[ext.etiqueta.isin(["Sano", "Pudricion leve", "Pudricion Alta"])].copy()
ext["ruta"] = ext.image_path.map(resolver)
filas = []
for r in ext.itertuples():
    f = dict(image_id=r.image_id, clase=r.etiqueta, estado_etiqueta=r.estado_etiqueta, grupo=r.grupo_racimo_provisional or r.image_id,
             ruta=r.ruta, observaciones=r.observaciones, incluida=True, motivo="")
    if not r.ruta: f.update(incluida=False, motivo="archivo no encontrado")
    elif "resultado_gradcam" in Path(r.ruta).name: f.update(incluida=False, motivo="captura de pantalla, no es foto (etiqueta errónea)")
    else:
        b = Path(r.ruta).read_bytes(); f["sha256"] = hashlib.sha256(b).hexdigest()
        im = cv2.imread(r.ruta); f.update(ancho=im.shape[1], alto=im.shape[0]) if im is not None else f.update(incluida=False, motivo="no decodifica")
        if f["sha256"] in set(inv.sha256): f.update(incluida=False, motivo="es una foto del dataset de entrenamiento")
    filas.append(f)
df = pd.DataFrame(filas)
dup = df[df.incluida].sha256.duplicated(keep="first")
df.loc[dup[dup].index, ["incluida", "motivo"]] = [False, "duplicado exacto de otra externa"]
out = PT / "modelo_nuevo_20261210/01_particiones/conjunto_externo.csv"; df.to_csv(out, index=False, encoding="utf-8-sig")
print(df.groupby(["clase", "incluida"]).size()); print(df[~df.incluida][["image_id", "motivo"]].to_string())
print("grupos por clase:", df[df.incluida].groupby("clase").grupo.nunique().to_dict())
print(df[df.incluida].groupby(["ancho", "alto"]).size().sort_values().tail(6))
