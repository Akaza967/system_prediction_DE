"""
Generación de un dataset sintético de deserción estudiantil.
Contexto: Instituto/Universidad de la región Loreto.
"""

import os
import numpy as np
import pandas as pd

# 1. Configuración de reproducibilidad
np.random.seed(42)  # Mismos datos siempre
N = 800             # Número de estudiantes

# 2. Variables de entrada (features) propuestas por el usuario
edad = np.random.randint(16, 35, N)
promedio = np.round(np.random.normal(13.5, 2.5, N), 1).clip(0, 20)
asistencia = np.round(np.random.normal(80, 15, N), 1).clip(0, 100)
cursos_jalados = np.random.poisson(1.2, N)
trabaja = np.random.binomial(1, 0.45, N)        # 1 = trabaja, 0 = no trabaja
dist_km = np.round(np.random.exponential(6, N), 1).clip(0, 60)

# 3. Regla latente para construir la etiqueta (no se usa luego)
riesgo = (
    (promedio < 12) * 1.6 +
    (asistencia < 70) * 1.8 +
    (cursos_jalados >= 3) * 1.4 +
    (trabaja == 1) * 0.7 +
    (dist_km > 15) * 0.6 +
    np.random.normal(0, 0.8, N)
)
deserta = (riesgo > 2.0).astype(int)  # etiqueta objetivo (target)
 
# 4. Crear el DataFrame
df = pd.DataFrame({
    "edad": edad,
    "promedio": promedio,
    "asistencia": asistencia,
    "cursos_jalados": cursos_jalados,
    "trabaja": trabaja,
    "distancia_km": dist_km,
    "deserta": deserta,
})
 
# Asegurar que el directorio 'data' exista
os.makedirs("data", exist_ok=True)

df.to_csv("data/estudiantes.csv", index=False)
print("Dataset generado:", df.shape)
print(df["deserta"].value_counts())


