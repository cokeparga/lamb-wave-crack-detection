# lamb-wave-crack-detection

Réplica del método de integración multi-característica de He et al. (2013)
para detección y estimación de largo de grieta en uniones remachadas
mediante ondas Lamb, con extensión comparando modelos de regresión.

## Contenido
- `Data_processing.py`: procesamiento de señal y extracción de características
  (filtrado, cálculo de ventana temporal, correlación/amplitud/fase).
- `lamb_wave_crack_ml_pipeline.ipynb`: entrenamiento y evaluación de modelos
  (regresión lineal, polinomial orden 2, SVR), esquemas de validación
  fijo y LOSO, análisis de importancia de variables.

## Referencia
He, J. et al. (2013). "A multi-feature integration method for fatigue crack
detection and crack length estimation in riveted lap joints using Lamb waves."
Smart Materials and Structures, 22(10), 105007.
