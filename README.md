# Clasificación de estados fisiológicos con wearables

Trabajo Práctico Final de Machine Learning (I302), Universidad de San Andrés, 2025. Equipo de dos personas.

**Objetivo.** Detectar si una persona está en reposo, haciendo ejercicio o bajo estrés a partir de las señales de un sensor que se lleva puesto.

**Qué se hizo**
- Exploración y control de calidad de señales fisiológicas de 39 sujetos.
- Ingeniería de atributos y modelos de árboles como línea de base.
- Redes neuronales (CNN 1D y MLP) sobre atributos y sobre señales crudas.
- Validación Leave-One-Subject-Out: cada sujeto se evalúa con un modelo que nunca vio sus datos.

**Resultados**
- Hasta 83,8 % de exactitud en condiciones homogéneas, frente a 47,3 % del clasificador multiclase general.

## Estructura

| Carpeta | Contenido |
| --- | --- |
| `notebooks/` | Del 01 al 07, en orden: exploración, atributos, línea de base, modelos por grupo, multiclase y deep learning |
| `src/` | Preprocesamiento, control de calidad, atributos y visualización |
| `scripts/` | Generación del dataset dividido |
| `data/` | Datos (ver nota sobre la fuente) |

<!-- Completar: fuente del dataset, cómo correrlo y link al informe si hay -->
