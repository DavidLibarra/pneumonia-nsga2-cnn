# Optimización de CNN con Algoritmo Genético Multiobjetivo (NSGA-II) para Detección de Neumonía

Proyecto final que combina **redes neuronales convolucionales (CNN)** con un **algoritmo genético multiobjetivo (NSGA-II)** para diseñar y entrenar automáticamente un modelo capaz de clasificar radiografías de tórax en `NORMAL` / `NEUMONÍA`.

En lugar de fijar a mano la arquitectura de la red y sus hiperparámetros, el algoritmo genético explora distintas combinaciones (número de bloques convolucionales, filtros, tamaño de kernel, activación, dropout, optimizador, etc.) y busca un compromiso óptimo entre tres objetivos que compiten entre sí:

- **`val_accuracy`** (maximizar) — precisión general del modelo.
- **`val_recall`** (maximizar) — capacidad de detectar los casos positivos de neumonía (crítico en un contexto médico, donde un falso negativo es más costoso que un falso positivo).
- **`n_params`** (minimizar) — tamaño/complejidad del modelo.

Al final, se selecciona el mejor individuo del frente de Pareto según un esquema de puntaje ponderado, y se reentrena con más épocas para obtener el modelo final.

## Dataset

El dataset utilizado es **Chest X-Ray Pneumonia**, disponible en Kaggle:

🔗 https://www.kaggle.com/datasets/felipesalazarn/neumonia-dataset

El dataset **no está incluido en este repositorio** (por tamaño y por los términos de uso de Kaggle). Debes descargarlo tú mismo siguiendo las instrucciones de instalación.

## Estructura esperada del dataset

```
data/
└── chest_xray/
    ├── train/
    │   ├── NORMAL/
    │   └── PNEUMONIA/
    ├── val/
    │   ├── NORMAL/
    │   └── PNEUMONIA/
    └── test/
        ├── NORMAL/
        └── PNEUMONIA/
```

## Instalación

1. Clona el repositorio:
   ```bash
   git clone https://github.com/<tu-usuario>/<nombre-repo>.git
   cd <nombre-repo>
   ```

2. Crea un entorno virtual e instala las dependencias:
   ```bash
   python -m venv venv
   source venv/bin/activate  # En Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. Descarga el dataset desde Kaggle y descomprímelo dentro de `data/chest_xray/` siguiendo la estructura indicada arriba (o en cualquier otra ruta, ver siguiente sección).

## Uso

Por defecto, el script busca el dataset en `./data/chest_xray`. Si lo tienes en otra ubicación, puedes indicarlo con la variable de entorno `DATASET_DIR`:

```bash
# Usando la ruta por defecto (./data/chest_xray)
python pneumonia_nsga2.py

# Usando una ruta personalizada
DATASET_DIR=/ruta/a/tu/dataset/chest_xray python pneumonia_nsga2.py
```

El script:
1. Ejecuta el algoritmo genético (NSGA-II) durante `N_GENERATIONS` generaciones, evaluando `POP_SIZE` arquitecturas por generación.
2. Selecciona el mejor compromiso del frente de Pareto final.
3. Entrena el modelo elegido durante más épocas (con *early stopping*).
4. Evalúa el modelo final sobre el set de test.
5. Genera y guarda un panel de gráficas (`evolucion_cnn_multiobjetivo.png`) con la evolución del algoritmo genético y las curvas de entrenamiento del modelo final.

## Parámetros configurables

En el script puedes ajustar, entre otros:

- `IMG_SIZE`, `BATCH`, `VAL_SPLIT`
- `SEARCH_SPACE` (espacio de búsqueda del algoritmo genético)
- `POP_SIZE`, `N_GENERATIONS`, `MUTATION_RATE`, `ELITISM`, `ARCHIVE_SIZE`
- Pesos usados en `choose_best_tradeoff` para elegir el mejor compromiso entre accuracy, recall y tamaño del modelo.

## Tecnologías

- Python
- TensorFlow / Keras
- NumPy
- Matplotlib

## Nota

Este proyecto tiene fines educativos/académicos y **no debe usarse como herramienta de diagnóstico médico real**. Las predicciones del modelo no sustituyen la evaluación de un profesional de la salud.

## Licencia

MIT (puedes reemplazar esta sección si prefieres otra licencia).
