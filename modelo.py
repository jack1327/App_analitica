import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
import json

# Cargar datos
df = pd.read_excel('DEMALE-HSJM_2025_data.xlsx')

# Preparar los datos
X = df.drop('diagnosis', axis=1)
y = df['diagnosis']

smote = SMOTE()
X_resampled, y_resampled = smote.fit_resample(X, y)

# Dividir en train y test
X_train, X_test, y_train, y_test = train_test_split(X_resampled, y_resampled, test_size=0.3, random_state=42, stratify=y_resampled)

# ============================================================
# MODELO 1: REGRESIÓN LOGÍSTICA
# ============================================================
logreg = LogisticRegression(max_iter=10000, C=10, random_state=42)
logreg.fit(X_train, y_train)

# Predicciones
y_pred_logreg = logreg.predict(X_test)

# Métricas
accuracy_logreg = accuracy_score(y_test, y_pred_logreg)
cm_logreg = confusion_matrix(y_test, y_pred_logreg)
precision_logreg = precision_score(y_test, y_pred_logreg, average='weighted', zero_division=0)
recall_logreg = recall_score(y_test, y_pred_logreg, average='weighted', zero_division=0)
f1_logreg = f1_score(y_test, y_pred_logreg, average='weighted', zero_division=0)

print("REGRESIÓN LOGÍSTICA")
print(f"Exactitud: {accuracy_logreg:.4f}")
print(f"Precisión: {precision_logreg:.4f}")
print(f"Recall: {recall_logreg:.4f}")
print(f"F1-Score: {f1_logreg:.4f}")
print("\nMatriz de Confusión:")
print(cm_logreg)

# ============================================================
# MODELO 2: REDES NEURONALES
# ============================================================
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('mlp', MLPClassifier(max_iter=2000, random_state=42))
])

param_grid = {
    'mlp__hidden_layer_sizes': [(10,), (20,), (50,)],
    'mlp__activation': ['tanh', 'relu'],
    'mlp__solver': ['adam', 'lbfgs'],
    'mlp__alpha': [0.0001, 0.001, 0.01],
}

grid_search = GridSearchCV(pipeline, param_grid, cv=3, scoring='accuracy', n_jobs=-1)
grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_

print("\nRED NEURONAL")
print("Mejores hiperparámetros:", grid_search.best_params_)
print("Mejor puntuación de validación cruzada:", grid_search.best_score_)

# Predicciones
y_pred_nn = best_model.predict(X_test)

# Métricas
accuracy_nn = accuracy_score(y_test, y_pred_nn)
cm_nn = confusion_matrix(y_test, y_pred_nn)
precision_nn = precision_score(y_test, y_pred_nn, average='weighted', zero_division=0)
recall_nn = recall_score(y_test, y_pred_nn, average='weighted', zero_division=0)
f1_nn = f1_score(y_test, y_pred_nn, average='weighted', zero_division=0)

print(f"Exactitud: {accuracy_nn:.4f}")
print(f"Precisión: {precision_nn:.4f}")
print(f"Recall: {recall_nn:.4f}")
print(f"F1-Score: {f1_nn:.4f}")
print("\nMatriz de Confusión:")
print(cm_nn)

# ============================================================
# EXPORTAR DATOS PARA LA WEB
# ============================================================

# Datos de métricas
complete_web_data = {
    "feature_names": X.columns.tolist(),
    "classes": [1, 2, 3],
    "class_labels": {
        "1": "Diagnóstico 1",
        "2": "Diagnóstico 2", 
        "3": "Diagnóstico 3"
    },
    "logistic_regression": {
        "accuracy": round(accuracy_logreg, 4),
        "precision": round(precision_logreg, 4),
        "recall": round(recall_logreg, 4),
        "f1_score": round(f1_logreg, 4),
        "confusion_matrix": cm_logreg.tolist()
    },
    "neural_network": {
        "accuracy": round(accuracy_nn, 4),
        "precision": round(precision_nn, 4),
        "recall": round(recall_nn, 4),
        "f1_score": round(f1_nn, 4),
        "confusion_matrix": cm_nn.tolist(),
        "best_params": {
            "activation": grid_search.best_params_['mlp__activation'],
            "alpha": grid_search.best_params_['mlp__alpha'],
            "hidden_layer_sizes": str(grid_search.best_params_['mlp__hidden_layer_sizes']),
            "solver": grid_search.best_params_['mlp__solver']
        }
    }
}

with open('webapp_data.json', 'w', encoding='utf-8') as f:
    json.dump(complete_web_data, f, indent=2, ensure_ascii=False)

# Parámetros de los modelos
logreg_coef = logreg.coef_.tolist()
logreg_intercept = logreg.intercept_.tolist()

mlp_model = best_model.named_steps['mlp']
scaler_model = best_model.named_steps['scaler']

scaler_params = {
    "mean": scaler_model.mean_.tolist(),
    "scale": scaler_model.scale_.tolist()
}

nn_weights = []
nn_biases = []
for i, (w, b) in enumerate(zip(mlp_model.coefs_, mlp_model.intercepts_)):
    nn_weights.append(w.tolist())
    nn_biases.append(b.tolist())

model_params = {
    "logistic_regression": {
        "coefficients": logreg_coef,
        "intercept": logreg_intercept,
        "classes": logreg.classes_.tolist()
    },
    "neural_network": {
        "scaler": scaler_params,
        "weights": nn_weights,
        "biases": nn_biases,
        "activation": grid_search.best_params_['mlp__activation'],
        "classes": mlp_model.classes_.tolist()
    },
    "feature_names": X.columns.tolist()
}

with open('model_parameters.json', 'w', encoding='utf-8') as f:
    json.dump(model_params, f, indent=2)

print("\n✅ Archivos JSON creados correctamente")
