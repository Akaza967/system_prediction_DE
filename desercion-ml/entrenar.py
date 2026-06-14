"""Entrena un modelo de clasificacion de desercion y lo guarda."""
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score,
                             confusion_matrix, classification_report)
 
# --- 1. Cargar datos ---
df = pd.read_csv("data/estudiantes.csv")
 
# X = variables de entrada ; y = lo que queremos predecir
X = df.drop(columns=["deserta"])
y = df["deserta"]
 
# --- 2. Separar entrenamiento y prueba ---
# stratify=y mantiene la proporcion de clases en ambos conjuntos
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
 
# --- 3. Entrenar el modelo principal: Random Forest ---
modelo = RandomForestClassifier(
    n_estimators=200,      # numero de arboles
    max_depth=8,           # profundidad maxima (controla overfitting)
    random_state=42,
    class_weight="balanced"  # compensa si hay desbalance de clases
)
modelo.fit(X_train, y_train)
 
# --- 4. Evaluar en el conjunto de prueba ---
y_pred = modelo.predict(X_test)
print("=== Random Forest ===")
print("Accuracy :", round(accuracy_score(y_test, y_pred), 3))
print("Precision:", round(precision_score(y_test, y_pred), 3))
print("Recall   :", round(recall_score(y_test, y_pred), 3))
print("F1-score :", round(f1_score(y_test, y_pred), 3))
print("Matriz de confusion:")
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))
 
# --- 5. Validacion cruzada (mas robusta que un solo split) ---
cv = cross_val_score(modelo, X, y, cv=5, scoring="f1")
print("F1 promedio (5-fold):", round(cv.mean(), 3))
 
# --- 6. Comparar con un modelo base: Regresion Logistica ---
base = LogisticRegression(max_iter=1000)
base.fit(X_train, y_train)
print("\n=== Regresion Logistica (referencia) ===")
print("F1-score :", round(f1_score(y_test, base.predict(X_test)), 3))
 
# --- 7. Importancia de variables ---
import_df = pd.DataFrame({
    "variable": X.columns,
    "importancia": modelo.feature_importances_
}).sort_values("importancia", ascending=False)
print("\nImportancia de variables:")
print(import_df.to_string(index=False))
 
# --- 8. Guardar el modelo entrenado ---
joblib.dump(modelo, "modelo/modelo_desercion.joblib")
print("\nModelo guardado en modelo/modelo_desercion.joblib")
