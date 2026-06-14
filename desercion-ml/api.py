"""API REST que sirve el modelo de desercion estudiantil."""
import joblib
import pandas as pd
# pyrefly: ignore [missing-import]
from fastapi import FastAPI
from pydantic import BaseModel, Field
 
# --- Cargar el modelo una sola vez al iniciar la API ---
modelo = joblib.load("modelo/modelo_desercion.joblib")
 
app = FastAPI(
    title="API Prediccion de Desercion Estudiantil",
    description="Curso Desarrollo de Software con ML - SENATI",
    version="1.0.0"
)
 
# --- Esquema de entrada: valida los datos automaticamente ---
class Estudiante(BaseModel):
    edad: int = Field(..., ge=15, le=80, json_schema_extra={"example": 22})
    promedio: float = Field(..., ge=0, le=20, json_schema_extra={"example": 11.5})
    asistencia: float = Field(..., ge=0, le=100, json_schema_extra={"example": 65.0})
    cursos_jalados: int = Field(..., ge=0, le=20, json_schema_extra={"example": 3})
    trabaja: int = Field(..., ge=0, le=1, json_schema_extra={"example": 1})
    distancia_km: float = Field(..., ge=0, le=200, json_schema_extra={"example": 18.0})
 
@app.get("/")
def inicio():
    return {"mensaje": "API de desercion activa. Ver /docs"}
 
@app.post("/predecir")
def predecir(est: Estudiante):
    # Convertir la entrada a DataFrame con las mismas columnas del entrenamiento
    # En Pydantic v2 se recomienda usar model_dump(), pero dict() también es soportado
    datos = pd.DataFrame([est.model_dump()])
 
    clase = int(modelo.predict(datos)[0])
    prob  = float(modelo.predict_proba(datos)[0][1])  # prob. de desertar
 
    if prob >= 0.66:
        nivel = "ALTO"
    elif prob >= 0.33:
        nivel = "MEDIO"
    else:
        nivel = "BAJO"
 
    return {
        "deserta": bool(clase),
        "probabilidad_desercion": round(prob, 3),
        "nivel_riesgo": nivel
    }
