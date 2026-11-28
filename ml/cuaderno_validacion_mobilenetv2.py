# Celdas para Jupyter (WSL). Copie cada bloque "# %%" en una celda. Sin comandos de shell.

# %% 0. Rutas
import sys, subprocess
ML = "/mnt/c/Users/ASUS/Desktop/tesisPamela-github/ml"
sys.path.insert(0, ML)
PY = sys.executable

# %% 1. Ejecutar TODA la validación en subprocesos (un modelo por proceso; protege la VRAM de 4 GB)
#     Las etapas ya hechas se pueden repetir: el criterio congelado no se sobrescribe.
r = subprocess.run([PY, f"{ML}/validar_mobilenetv2.py", "todo"], capture_output=True, text=True)
print(r.stdout[-6000:]); print(r.stderr[-2000:])

# %% 1b. O bien una etapa concreta
def etapa(nombre, modelo=None):
    cmd = [PY, f"{ML}/validar_mobilenetv2.py", nombre] + (["--modelo", modelo] if modelo else [])
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(r.stdout[-4000:]); print(r.stderr[-1500:] if r.returncode else "")

etapa("analizar")

# %% 2. Resultados principales
import json, pandas as pd
from validacion import comun as C
print(json.dumps(C.leer_json(C.SALIDA / "11_comparacion_estadistica/comparacion_emparejada.json")["test"], indent=1, ensure_ascii=False))
pd.read_csv(C.SALIDA / "02_test_diagnostico/comparacion_validacion_vs_test.csv", header=[0, 1], index_col=0)

# %% 3. Herramienta manual (carga ambos modelos en este kernel; reinicie el kernel al terminar)
from validacion.herramienta_manual import Probador
pr = Probador()
fila = pr.analizar_imagen("/mnt/c/Users/ASUS/Desktop/Pamela Tesis/tesisPamela-main/Modelos entrenados/Imagenes de prueba/imagen-1785211303328.jpeg")
fila

# %% 3b. Con medición real (solo si existe una lectura sincronizada <= 60 s)
# pr.analizar_imagen(".../foto.jpg", temperatura=24.1, humedad=81.0, medicion_real=True)

# %% 3c. Carpeta completa y registro posterior de la etiqueta REAL (por una persona)
# df = pr.analizar_carpeta(".../validacion_mobilenetv2_v3/03_dataset_externo/ingreso_nuevas_fotos/Sano")
# pr.registrar_etiqueta("<id_prueba>", "Sano", evaluador="QC PIAGPRA")
# pr.metricas_etiquetadas()
pr.historial().tail()

# %% 4. Etiquetado ciego de las fotos externas (NO muestra predicciones; se guarda solo y se reanuda)
#    Ejecutar en un kernel NUEVO, sin la herramienta manual cargada.
from validacion.etiquetador import Etiquetador
Etiquetador(evaluador="Nombre del evaluador").mostrar()
# Etiquetador(evaluador="...", solo_grupo="C").mostrar()   # solo las 22 históricas

# %% 5. Evaluación externa, SOLO después de etiquetar (B y C por separado)
from validacion.evaluacion_externa import evaluar_etiquetadas
r_qc = evaluar_etiquetadas(solo_verificadas=True)
r_prov = evaluar_etiquetadas(solo_verificadas=False)   # incluye provisionales, reportadas como tales
r_qc["B"], r_qc["C"]

# %% 6. Análisis del sesgo hacia Pudrición Alta (observaciones y asociaciones, no causas)
from validacion import sesgo
res_sesgo = sesgo.analizar()
res_sesgo
