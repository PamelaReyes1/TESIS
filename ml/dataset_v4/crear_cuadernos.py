"""Genera los cuadernos Jupyter del protocolo v4 (sin ejecutarlos).

    python -m dataset_v4.crear_cuadernos "/mnt/c/Users/ASUS/Desktop/Pamela Tesis/protocolo_dataset_v4/cuadernos"
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

RAIZ_ML = "/mnt/c/Users/ASUS/Desktop/tesisPamela-github/ml"


def _nb(celdas):
    cells = []
    for tipo, texto in celdas:
        src = texto.strip("\n").splitlines(keepends=True)
        c = {"cell_type": tipo, "metadata": {}, "source": src}
        if tipo == "code":
            c.update(execution_count=None, outputs=[])
        cells.append(c)
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3 (WSL danielt)", "language": "python",
                                                         "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


ETIQUETADO = [
    ("markdown", """
# Etiquetado ciego de las 318 fotos externas (B = plataforma, C = históricas)

* **No se muestran predicciones** durante el etiquetado.
* **provisional** = etiqueta de la autora; **verificada_QC** = confirmada por control de calidad de PIAGPRA.
* Los grupos **B** y **C** se etiquetan y evalúan **por separado**. El grupo **D** (19 fotos casi idénticas a la sesión de
  Pudrición Alta) **no está** en esta herramienta y nunca se mezcla con B ni C.
* No se introducen temperatura ni humedad: ninguna de estas fotos tiene medición sincronizada.
* Todo se guarda solo, tras cada clic, en `validacion_mobilenetv2_v3/15_etiquetado_externo/etiquetas_externas.csv`.
"""),
    ("markdown", "## 1. Importar la herramienta"),
    ("code", f"""
import sys
sys.path.insert(0, "{RAIZ_ML}")
from validacion.etiquetador import Etiquetador
from validacion import etiquetado_utilidades as EU
EVALUADOR = "Pamela Reyes"          # <- su nombre (o el de la persona de QC)
EU.CSV                               # archivo de trabajo
"""),
    ("markdown", """
## 2. Abrir el etiquetador
Empiece por el grupo **C** (22 fotos) para familiarizarse y luego pase al **B** (296 fotos).
Botones: Sano · Pudrición leve · Pudrición alta · Dudoso · No contiene uvas · Calidad insuficiente.
Elija **provisional** o **verificada_QC** antes de pulsar la clase. Escriba un `bunch_id` (p. ej. `EXT-001`) si reconoce
el mismo racimo físico en varias fotos.
"""),
    ("code", """
et = Etiquetador(evaluador=EVALUADOR, solo_grupo="C")
et.mostrar()
"""),
    ("markdown", """
## 3. Continuar una sesión de etiquetado
Vuelva a ejecutar la celda: la herramienta abre la **primera foto sin etiqueta**. Para corregir, use «Anterior» o
«Ir a #»: cada corrección queda en `historial_etiquetado.jsonl`.
"""),
    ("code", """
et = Etiquetador(evaluador=EVALUADOR, solo_grupo="B")   # o "C"
et.mostrar()
"""),
    ("markdown", "## 4. Consultar el progreso"),
    ("code", "EU.progreso()"),
    ("markdown", "## 5. Exportar las etiquetas (copia fechada CSV + Excel; no modifica el archivo de trabajo)"),
    ("code", "EU.exportar()"),
    ("markdown", """
## 6. Revisar posibles racimos repetidos
Muestra las fotos de cada grupo provisional (similitud + cercanía temporal), **sin predicciones**. Si son el mismo racimo
físico, vuelva al etiquetador y escriba el **mismo `bunch_id`** en todas ellas.
"""),
    ("code", """
grupos = EU.revisar_repetidos(max_grupos=10)          # o EU.revisar_repetidos(grupo_provisional="PR012")
"""),
    ("code", """
pares = EU.tabla_repetidos()                           # pares casi idénticos (pHash <= 6)
problemas = EU.coherencia_bunch_id()                   # bunch_id con etiquetas distintas, B y C mezclados, etc.
problemas["bunch_id_con_etiquetas_distintas"]
"""),
    ("markdown", """
## 7. Evaluación externa: SOLO cuando el etiquetado del grupo haya terminado
Esta celda **sí** usa las predicciones guardadas de los modelos. Después de verla **no vuelva a etiquetar** las mismas
fotos (sesgo de confirmación). Si encuentra un error de etiqueta, corríjalo y explíquelo en `observaciones`.
"""),
    ("code", """
CONFIRMO_QUE_TERMINE_DE_ETIQUETAR = False     # <- cambie a True a conciencia
assert CONFIRMO_QUE_TERMINE_DE_ETIQUETAR, "Termine el etiquetado antes de ver métricas"
from validacion.evaluacion_externa import evaluar_etiquetadas
r_qc = evaluar_etiquetadas(solo_verificadas=True)       # métricas principales: solo verificada_QC
r_prov = evaluar_etiquetadas(solo_verificadas=False)    # incluye provisionales (se informan como tales)
{"B": r_qc["B"], "C": r_qc["C"]}
"""),
]

REGISTRO = [
    ("markdown", """
# Dataset v4: registro de capturas, plan de sesión y auditoría previa
No entrena modelos ni llama al servicio de IA. La clase se registra **antes** de fotografiar.
"""),
    ("code", f"""
import sys
sys.path.insert(0, "{RAIZ_ML}")
from dataset_v4.registro import RegistroV4, planificar_sesion
from dataset_v4.auditoria_v4 import AuditoriaV4, proponer_particion
RAIZ = "/mnt/c/Users/ASUS/Desktop/Pamela Tesis/dataset_v4"
reg = RegistroV4(RAIZ)          # crea las carpetas y los registros vacíos si no existen
"""),
    ("markdown", "## 1. Registrar la sesión (marque `particion_asignada='test'` en las sesiones reservadas ANTES de capturarlas)"),
    ("code", """
reg.registrar_sesion("S4-001", fecha="2026-12-02", responsable="Pamela Reyes", camara="ESP32-CAM_OV2640",
                     iluminacion="led_blanca", soporte_principal="bandeja_gris_estandar",
                     fondos_usados="neutro_gris;linea_empaque;cajas", lugar="Área de empaque PIAGPRA",
                     sensor_ambiental="DHT11 (NodeMCU)", reloj_sincronizado=True,
                     foto_sincronizacion="sync_S4-001.jpg", particion_asignada="")
reg.sesiones
"""),
    ("markdown", "## 2. Registrar los racimos y su clase (decisión humana, antes de fotografiar)"),
    ("code", """
racimos = {"Sano": ["R4-0001", "R4-0002", "R4-0003"],
           "Pudricion leve": ["R4-0004", "R4-0005", "R4-0006"],
           "Pudricion Alta": ["R4-0007", "R4-0008", "R4-0009"]}
for clase, ids in racimos.items():
    for b in ids:
        reg.registrar_racimo(b, "S4-001", clase_real=clase, etiquetador="Pamela Reyes",
                             variedad="", origen_lote="", descripcion_signos="")
reg.racimos
"""),
    ("markdown", "## 3. Generar e imprimir el plan de captura intercalado"),
    ("code", """
plan = planificar_sesion("S4-001", racimos, fotos_por_racimo=10, seed=1,
                         destino=f"{RAIZ}/planes_sesion/plan_S4-001.csv")
plan.head(15)
"""),
    ("markdown", """
## 4. Registrar las fotos
Copie las fotos de la cámara a `ingreso_pendiente/S4-001/R4-0001/` (una carpeta por racimo). El registro hace una copia de
solo lectura en `originales/` y **no toca** el archivo de origen. Use los mismos valores que indica el plan.
"""),
    ("code", """
# Ejemplo: una foto con sus condiciones (repita según el plan)
# reg.registrar_foto(f"{RAIZ}/ingreso_pendiente/S4-001/R4-0001/esp32_1785000000000.jpg", "R4-0001",
#                    soporte="bandeja_gris_estandar", fondo="neutro_gris", distancia_cm=25, angulo="superior_90",
#                    cara_racimo="A", correccion_reloj_s=0, registrado_por="Pamela Reyes")
reg.resumen()
"""),
    ("markdown", """
## 5. Asociar temperatura y humedad reales (opcional)
Exporte la tabla `mediciones` desde phpMyAdmin a CSV (solo lectura) y guárdela en `mediciones/`. Solo se aceptan
mediciones con desfase <= 60 s. Sin medición, los campos quedan vacíos: **no se imputan**.
"""),
    ("code", """
# reg.asociar_mediciones(f"{RAIZ}/mediciones/mediciones_2026-12-02.csv", max_desfase_s=60,
#                        correccion_reloj_bd_s=-21600)   # BD en UTC+1 -> hora local UTC-5 (verifíquelo con la foto de sincronización)
"""),
    ("markdown", "## 6. Verificación de control de calidad (por racimo) y visibilidad de la lesión (por foto)"),
    ("code", """
# reg.verificar_racimo("R4-0004", revisor_qc="Nombre QC PIAGPRA", clase_qc="Pudricion leve")
# reg.marcar_lesion_visible("S4-001_R4-0004_03", "no", revisor="Nombre QC PIAGPRA")
reg.racimos[["bunch_id", "clase_real", "estado_verificacion", "revisor_qc", "acuerdo_revisores"]]
"""),
    ("markdown", """
## 7. Auditoría previa (modo piloto o completo)
El dictamen **nunca autoriza** el entrenamiento por sí solo; las advertencias metodológicas deben resolverse.
"""),
    ("code", """
aud = AuditoriaV4(RAIZ, piloto=True)
dictamen = aud.ejecutar()
aud.atajos()
"""),
    ("markdown", "## 8. Partición por sesión y racimo (solo después de una auditoría aprobada por las personas responsables)"),
    ("code", """
# p = proponer_particion(RAIZ, frac_validacion=0.2, seed=42)
# AuditoriaV4(RAIZ).independencia_particion()
"""),
]


def main(destino: str):
    d = Path(destino); d.mkdir(parents=True, exist_ok=True)
    for nombre, celdas in (("01_etiquetado_318_fotos_externas.ipynb", ETIQUETADO),
                           ("02_registro_y_auditoria_dataset_v4.ipynb", REGISTRO)):
        (d / nombre).write_text(json.dumps(_nb(celdas), indent=1, ensure_ascii=False), encoding="utf-8")
        print("escrito", d / nombre)


if __name__ == "__main__":
    main(sys.argv[1])
