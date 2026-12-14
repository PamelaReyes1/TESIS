"""Panel de control de aumentos: original (sin aumento) y 5 versiones aumentadas de 4 fotos de Pudrición alta."""
import sys
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, str(Path(__file__).parent))
import entrenar_cv as E
class A: entrada = "R"; fondo = .5; normalizar_luz = False; lote = 6
datos, banco = E.cargar(A)
idx = [i for i in np.where(datos["y"] == 0)[0][::60]][:4]
filas = []
for i in idx:
    ds = E.dataset_tf(np.repeat(datos["x_ent"][i:i + 1], 6, 0), np.zeros(6, int), np.repeat(datos["m_ent"][i:i + 1], 6, 0),
                      np.repeat(datos["r_ent"][i:i + 1], 6, 0), banco, A, True, 1)
    x = next(iter(ds))[0].numpy().astype(np.uint8)
    orig = cv2.resize(datos["x_eval"][i], (224, 224))
    filas.append(np.hstack([orig] + list(x)))
cv2.imwrite(str(E.W / "03_experimentos/control_aumentos.jpg"), cv2.cvtColor(np.vstack(filas), cv2.COLOR_RGB2BGR))
print("ok")
