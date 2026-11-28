"""Etiquetador ciego para Jupyter (ipywidgets). NO muestra predicciones ni probabilidades.

    import sys; sys.path.insert(0, "/mnt/c/Users/ASUS/Desktop/tesisPamela-github/ml")
    from validacion.etiquetador import Etiquetador
    Etiquetador(evaluador="Nombre Apellido").mostrar()

* Guarda en `15_etiquetado_externo/etiquetas_externas.csv` tras cada acción (escritura atómica).
* Reanuda en la primera foto sin etiqueta.
* Cada cambio queda además en `historial_etiquetado.jsonl` (auditoría de correcciones).
"""
from __future__ import annotations

import io
import json
import os
from datetime import datetime
from pathlib import Path

import pandas as pd

from . import comun as C

DIR = C.SALIDA / "15_etiquetado_externo"
ETIQUETAS = ["Sano", "Pudricion leve", "Pudricion Alta", "Dudoso", "No contiene uvas", "Calidad insuficiente"]
COLUMNAS = ["etiqueta", "estado_etiqueta", "evaluador", "bunch_id", "posible_duplicado_de", "iluminacion",
            "soporte_fondo", "observaciones", "fecha_revision"]


class Etiquetador:
    def __init__(self, evaluador: str, ruta_csv: Path | None = None, solo_grupo: str | None = None):
        if not evaluador.strip():
            raise ValueError("Indique el nombre del evaluador")
        self.evaluador = evaluador.strip()
        self.ruta = Path(ruta_csv or DIR / "etiquetas_externas.csv")
        self.df = pd.read_csv(self.ruta, dtype=str, keep_default_na=False)
        for c in COLUMNAS:
            if c not in self.df:
                self.df[c] = ""
        man = pd.read_csv(DIR / "manifiesto_externo_ampliado.csv", dtype=str, keep_default_na=False).set_index("image_id")
        self.meta = man
        self.orden = [i for i in range(len(self.df)) if not solo_grupo or self.df.grupo[i] == solo_grupo]
        pend = [k for k, i in enumerate(self.orden) if not self.df.etiqueta[i]]
        self.pos = pend[0] if pend else 0
        self.log = DIR / "historial_etiquetado.jsonl"

    # ------------------------------------------------------------------
    def _guardar(self, i, cambios):
        tmp = self.ruta.with_suffix(".tmp.csv")
        self.df.to_csv(tmp, index=False, encoding="utf-8-sig")
        os.replace(tmp, self.ruta)
        with open(self.log, "a", encoding="utf-8") as f:
            f.write(json.dumps({"fecha": datetime.now().isoformat(timespec="seconds"), "evaluador": self.evaluador,
                                "image_id": self.df.image_id[i], **cambios}, ensure_ascii=False) + "\n")

    def mostrar(self):
        import ipywidgets as W
        from IPython.display import display
        self.W = W
        self.img = W.Image(format="jpeg", layout=W.Layout(max_width="760px", max_height="560px"))
        self.info = W.HTML()
        self.contador = W.HTML()
        self.botones = [W.Button(description=e, layout=W.Layout(width="150px"),
                                 button_style={"Sano": "success", "Pudricion leve": "warning",
                                               "Pudricion Alta": "danger"}.get(e, "")) for e in ETIQUETAS]
        for b in self.botones:
            b.on_click(lambda btn: self._etiquetar(btn.description))
        self.estado = W.ToggleButtons(options=["provisional", "verificada_QC"], value="provisional",
                                      description="Estado:")
        self.bunch = W.Text(description="bunch_id:", placeholder="p. ej. R-014")
        self.dup = W.Text(description="duplicado de:", placeholder="image_id si es el mismo racimo/foto")
        self.ilum = W.Dropdown(options=["", "natural", "lámpara", "flash", "mixta", "oscura"], description="Iluminación:")
        self.soporte = W.Text(description="Soporte/fondo:", placeholder="mano, gaveta, mesa, cartón...")
        self.obs = W.Textarea(description="Observ.:", layout=W.Layout(width="520px", height="60px"))
        ant, sig = W.Button(description="◀ Anterior"), W.Button(description="Siguiente ▶")
        sig_pend = W.Button(description="Siguiente sin etiqueta ⏭")
        guardar = W.Button(description="Guardar campos", button_style="info")
        ant.on_click(lambda _: self._ir(self.pos - 1)); sig.on_click(lambda _: self._ir(self.pos + 1))
        sig_pend.on_click(lambda _: self._siguiente_pendiente()); guardar.on_click(lambda _: self._guardar_campos())
        ir = W.BoundedIntText(value=self.pos + 1, min=1, max=len(self.orden), description="Ir a #")
        ir.observe(lambda ch: self._ir(ch["new"] - 1), names="value"); self.ir = ir
        ui = W.VBox([self.contador, W.HBox([self.img, self.info]),
                     W.HBox(self.botones[:3]), W.HBox(self.botones[3:]), self.estado,
                     W.HBox([self.bunch, self.dup]), W.HBox([self.ilum, self.soporte]), self.obs,
                     W.HBox([ant, sig, sig_pend, guardar, ir])])
        self._pintar()
        display(ui)

    def _i(self):
        return self.orden[self.pos]

    def _pintar(self):
        import cv2
        i = self._i(); r = self.df.iloc[i]
        rgb = C.cargar_rgb(r.image_path); h, w = rgb.shape[:2]; f = min(1, 760 / max(h, w))
        peq = cv2.resize(rgb, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(peq, cv2.COLOR_RGB2BGR))
        self.img.value = buf.tobytes()
        m = self.meta.loc[r.image_id] if r.image_id in self.meta.index else {}
        mismos = self.df[(self.df.grupo_racimo_provisional == r.grupo_racimo_provisional) & (self.df.image_id != r.image_id)]
        self.info.value = (f"<div style='font-size:12px;padding-left:12px'><b>{r.image_id}</b><br>grupo de adquisición: {r.grupo}"
                           f"<br>grupo provisional: {r.grupo_racimo_provisional} ({len(mismos) + 1} fotos)"
                           f"<br>captura: {m.get('fecha_hora_captura', '')}<br>{w}×{h} px · {m.get('dispositivo', '')}"
                           f"<br>secuencia: {m.get('secuencia_temporal', '')}"
                           f"<br>ambiente: {m.get('estado_ambiental', '')}"
                           f"<br>otras del grupo: {', '.join(mismos.image_id.str[-16:].head(6))}"
                           f"<br><br><b>Etiqueta actual:</b> {r.etiqueta or '—'} ({r.estado_etiqueta or '—'})"
                           f"<br><i>No se muestran predicciones del modelo.</i></div>")
        self.bunch.value, self.dup.value, self.obs.value = r.bunch_id, r.posible_duplicado_de, r.observaciones
        self.ilum.value = r.iluminacion if r.iluminacion in self.ilum.options else ""
        self.soporte.value = r.soporte_fondo
        self.estado.value = r.estado_etiqueta if r.estado_etiqueta in ("provisional", "verificada_QC") else "provisional"
        hechas = self.df.iloc[self.orden].etiqueta.ne("").sum()
        cuenta = self.df.iloc[self.orden].etiqueta.value_counts()
        self.contador.value = (f"<b>Foto {self.pos + 1}/{len(self.orden)}</b> · revisadas {hechas} · "
                               + " · ".join(f"{e}: {int(cuenta.get(e, 0))}" for e in ETIQUETAS))

    def _campos(self):
        return {"bunch_id": self.bunch.value.strip(), "posible_duplicado_de": self.dup.value.strip(),
                "iluminacion": self.ilum.value, "soporte_fondo": self.soporte.value.strip(),
                "observaciones": self.obs.value.strip()}

    def _guardar_campos(self):
        i = self._i(); c = self._campos()
        for k, v in c.items():
            self.df.loc[i, k] = v
        self._guardar(i, c); self._pintar()

    def _etiquetar(self, etiqueta):
        i = self._i(); previa = self.df.etiqueta[i]
        c = {**self._campos(), "etiqueta": etiqueta, "estado_etiqueta": self.estado.value,
             "evaluador": self.evaluador, "fecha_revision": datetime.now().isoformat(timespec="seconds")}
        for k, v in c.items():
            self.df.loc[i, k] = v
        self._guardar(i, {**c, "etiqueta_previa": previa})
        self._ir(self.pos + 1)

    def _ir(self, pos):
        self.pos = max(0, min(len(self.orden) - 1, pos))
        if hasattr(self, "ir") and self.ir.value != self.pos + 1:
            self.ir.value = self.pos + 1
        self._pintar()

    def _siguiente_pendiente(self):
        for k in list(range(self.pos + 1, len(self.orden))) + list(range(0, self.pos)):
            if not self.df.etiqueta[self.orden[k]]:
                return self._ir(k)
