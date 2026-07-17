# 🩺 Melanoma Detection Pipeline - Deep Learning Project

Este proyecto implementa un pipeline de extremo a extremo para la detección de melanomas mediante Redes Neuronales Convolucionales (CNN), optimizado para alta eficiencia y explicabilidad médica. El sistema cubre desde la mejora de imagen hasta el análisis de interpretabilidad mediante Grad-CAM.

## 🚀 Arquitectura del Pipeline (Modular e Inteligente)

El proceso principal se gestiona desde `app/main.py` y está diseñado para ser **idempotente** (salta pasos si los resultados ya existen).

1.  **STEP 1: Setup & Organization**: Gestión automatizada del dataset, organización jerárquica y limpieza de residuos.
2.  **STEP 1.5: Image Enhancement (FSRCNN + Laplacian)**:
    *   **Super-Resolución**: Uso de la arquitectura FSRCNN (PyTorch) para re-escalar imágenes x4, recuperando texturas celulares perdidas.
    *   **Refinamiento**: Filtro Laplaciano (OpenCV) para enfatizar bordes y micro-estructuras de la lesión.
3.  **STEP 2 & 3: Pattern Analysis & EDA**:
    *   Análisis biométrico basado en la **Regla ABCDE** (Asimetría, Bordes, Color).
    *   Generación de estadísticas descriptivas y boxplots comparativos.
4.  **STEP 4: Data Augmentation**:
    *   **Offline**: Generación física de variantes (rotación, zoom, brillo) para balancear el dataset.
    *   **Online**: Transformaciones aleatorias en GPU durante el entrenamiento para máxima generalización.
5.  **STEP 5.5: Hyperparameter Optimization (Optuna)**: Búsqueda sistemática del mejor Learning Rate, Weight Decay y Dropout. Se activa solo si no existe una configuración óptima previa.
6.  **STEP 6: CNN Training (MelanomaNet)**:
    *   Arquitectura diseñada para ser ligera: **~202,690 parámetros** (Límite: 250k).
    *   Métricas de grado médico: **Accuracy, F1-Score y AUC**.
7.  **STEP 7: Interpretability (Grad-CAM)**: Visualización de las regiones de la imagen que activan la decisión de la red mediante mapas de calor.

---

## 🧠 Conclusiones y Razonamiento (Deliverable 1)

### 1. Justificación del Preprocesamiento
*   **Super-Resolución**: Las imágenes dermatológicas suelen tener baja resolución. El uso de **FSRCNN** permite que la CNN trabaje con patrones de textura más finos, fundamentales para distinguir un lunar atípico de un melanoma.
*   **Laplacian Sharpening**: Ayuda a la red a identificar la irregularidad de los bordes, un factor clave en el diagnóstico oncológico.

### 2. Hallazgos del Análisis Exploratorio (EDA)
*   **Heterogeneidad Cromática**: Se detectó que las lesiones malignas presentan un **93% más de varianza en el canal rojo** comparado con las benignas. Esto confirma la relevancia de la policromía en melanomas.
*   **Brillo**: Las muestras malignas son, en promedio, un **17% más oscuras**, lo que sugiere que la densidad de pigmento es un predictor fuerte para el modelo.

### 3. Evaluación del Modelo e Interpretabilidad
*   **Métricas**: El modelo no solo optimiza el Accuracy, sino que maximiza el **AUC** y el **F1-Score** para reducir los falsos negativos, críticos en medicina.
*   **Grad-CAM**: Los mapas de calor generados muestran que el modelo se activa principalmente en las **zonas de transición de borde** y en manchas de color irregular, alineándose con los criterios clínicos reales.

---

## 🛠️ Instalación y Uso

Este proyecto utiliza `uv` para garantizar la reproducibilidad.

### Configuración inicial
```bash
uv sync
uv add scikit-learn  # Para métricas avanzadas
```

### Ejecución Completa
Para ejecutar todo el pipeline (desde descarga hasta Grad-CAM):
```bash
uv run app/main.py
```

*Nota: El pipeline detectará automáticamente si ya has entrenado el modelo o procesado las imágenes y solo ejecutará lo necesario.*

---

## 📂 Estructura del Proyecto
*   `app/cnn/`: Núcleo de la inteligencia (Modelo, Trainer, Optuna, Grad-CAM).
*   `app/data/`: Gestión de archivos y descompresión.
*   `app/image/`: Super-resolución y filtros.
*   `app/eda/`: Análisis estadístico y aumentación.
*   `images/`: Salidas visuales, gráficas y mapas Grad-CAM.
*   `models/`: Pesos del modelo (`.pth`) e hiperparámetros (`.json`).
*   `log/`: Log unificado de ejecución (`pipeline.log`) y base de datos de Optuna.
