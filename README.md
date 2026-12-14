# Clasificación de estados fisiológicos con wearables

Trabajo Práctico Final de Machine Learning (I302), Universidad de San Andrés, 2025. Equipo de dos personas.

**Objetivo.** Detectar si una persona está en reposo, haciendo ejercicio o bajo estrés a partir de las señales de una pulsera Empatica E4: actividad electrodérmica (EDA), pulso de volumen sanguíneo (BVP), frecuencia cardíaca, intervalos entre latidos, temperatura de piel y acelerómetro.

**Qué se hizo**
- Exploración y control de calidad de las señales. Después del filtrado quedaron ventanas válidas de 39 sujetos.
- Remuestreo de todas las señales a 16 Hz para alinearlas, y atributos temporales, espectrales (Fourier, transformada local coseno, convolución con kernels) y de variabilidad cardíaca.
- Modelos clásicos como línea de base: Random Forest, SVM, Gradient Boosting y XGBoost.
- Tres enfoques: un modelo multiclase general, un modelo por condición (aeróbico, anaeróbico y estrés) y un multiclase con el reposo dividido según la sesión.
- Manejo del desbalance de clases con SMOTE, pesos por clase y submuestreo.
- Deep learning: MLP sobre los atributos y CNN 1D sobre las señales crudas.
- Validación Leave-One-Subject-Out en todos los modelos: cada sujeto se evalúa con un modelo que nunca vio sus datos.

**Resultados (exactitud con Leave-One-Subject-Out)**

| Enfoque | Exactitud |
| --- | --- |
| Multiclase general | 47,3 % |
| Modelo por condición: aeróbico | 83,8 % |
| Modelo por condición: anaeróbico | 71,6 % |
| Modelo por condición: estrés | 44,3 % |

Separar por condición mejora mucho el ejercicio aeróbico y anaeróbico. El estrés sigue siendo el caso más difícil de separar del reposo.

## Dataset

[Wearable Device Dataset from Induced Stress and Structured Exercise Sessions](https://doi.org/10.13026/he0v-tf17), versión 1.0.1, publicado en PhysioNet bajo licencia Open Data Commons Attribution v1.0.

> Hongn, A., Bosch, F., Prado, L., & Bonomini, P. (2025). Wearable Device Dataset from Induced Stress and Structured Exercise Sessions (version 1.0.1). PhysioNet. https://doi.org/10.13026/he0v-tf17

El dataset original (unos 250 MB) no se incluye en el repositorio. Sí se incluyen los CSV derivados que generan los notebooks 01 y 02, así que desde el notebook 03 en adelante se puede correr sin descargarlo.

## Cómo correrlo

```bash
pip install -r requirements.txt
```

Para correr los notebooks 01, 02 y 07, que usan las señales originales, descargá el dataset desde PhysioNet y descomprimilo en:

```
data/wearable-device-dataset-from-induced-stress-and-structured-exercise-sessions-1.0.1/
```

Si lo guardás en otro lugar, indicá la ruta con la variable de entorno `WEARABLE_DATASET_DIR`.

Los notebooks se corren en orden:

| Notebook | Contenido |
| --- | --- |
| `01_Exploracion` | Análisis exploratorio, segmentación en ventanas y control de calidad |
| `02_FeatureEngineering` | Remuestreo a 16 Hz y extracción de atributos |
| `03_ModeladoBaseline` | Modelos clásicos, división aleatoria y validación Leave-One-Subject-Out |
| `04_Segregado` | Un modelo por condición |
| `05_MulticlassSplitRest` | Multiclase con el reposo dividido y estrategias de balanceo |
| `06_DeepLearningMulticlassSplitRest` | MLP sobre atributos y comparación con Random Forest |
| `07_DeepLearningRawSignals_all` | CNN 1D sobre señales crudas |

## Estructura

| Carpeta | Contenido |
| --- | --- |
| `notebooks/` | Los siete notebooks del análisis |
| `src/` | Preprocesamiento, control de calidad, atributos y visualización |
| `scripts/` | `generate_splitrest_dataset.py`, que arma el dataset con el reposo dividido |
| `data/` | CSV derivados: atributos, metadatos de ventanas y marcas de calidad |
