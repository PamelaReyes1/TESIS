"""Pipeline auditado y reproducible para la clasificación visual y multimodal de uvas.

Etapas (cada una se ejecuta por separado y guarda sus evidencias):
  1. auditoria      -> inventario, duplicados, calidad, sesiones, confusión clase/sesión
  2. manifiesto     -> imagen + temperatura + humedad con trazabilidad de la medición
  3. particiones    -> partición congelada por unidad experimental (con verificación)
  4. entrenamiento  -> 3 arquitecturas x {visual, multimodal} + línea base ambiental
  5. evaluacion     -> métricas, calibración, ablaciones, Grad-CAM, figuras
"""
__version__ = "3.0.0"
