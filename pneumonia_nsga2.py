import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import random, copy, os
import matplotlib.pyplot as plt


os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# Ruta base del dataset (descargado de Kaggle, ver README).
# Se puede sobreescribir con la variable de entorno DATASET_DIR,
# por ejemplo: DATASET_DIR=/ruta/a/chest_xray python pneumonia_nsga2.py
DATASET_DIR = os.environ.get('DATASET_DIR', os.path.join(os.path.dirname(__file__), 'data', 'chest_xray'))

TRAIN_DIR = os.path.join(DATASET_DIR, 'train')
VAL_DIR   = os.path.join(DATASET_DIR, 'val')
TEST_DIR  = os.path.join(DATASET_DIR, 'test')


IMG_SIZE  = (28, 28)
BATCH     = 32
VAL_SPLIT = 0.15 

train_gen = ImageDataGenerator(rescale=1./255, rotation_range=15,
                               zoom_range=0.1, horizontal_flip=True,
                               validation_split=VAL_SPLIT)
val_gen   = ImageDataGenerator(rescale=1./255, validation_split=VAL_SPLIT)
test_gen  = ImageDataGenerator(rescale=1./255)  # sin split, solo para test

train_data = train_gen.flow_from_directory(TRAIN_DIR, target_size=IMG_SIZE,
                                           batch_size=BATCH, class_mode='binary',
                                           color_mode='grayscale',
                                           subset='training', seed=42)
val_data   = val_gen.flow_from_directory(TRAIN_DIR, target_size=IMG_SIZE,
                                         batch_size=BATCH, class_mode='binary',
                                         color_mode='grayscale',
                                         subset='validation', seed=42)
test_data  = test_gen.flow_from_directory(TEST_DIR,  target_size=IMG_SIZE,
                                         batch_size=BATCH, class_mode='binary',
                                         color_mode='grayscale')

def class_weight_from(generator):
    counts = np.bincount(generator.classes)
    total  = counts.sum()
    return {i: total / (len(counts) * c) for i, c in enumerate(counts)}


SEARCH_SPACE = {
    'n_conv_blocks' : [1, 2, 3, 4],          
    'filters'       : [16, 32, 64], 
    'kernel_size'   : [3, 5, 7],             
    'activation'    : ['relu', 'elu', 'selu'],
    'use_batchnorm' : [True, False],
    'dense_units'   : [64, 128, 256, 512],
    'dropout_rate'  : [0.2, 0.3, 0.4, 0.5],
    'learning_rate' : [1e-2, 1e-3, 1e-4, 1e-5],
    'optimizer'     : ['adam', 'sgd', 'rmsprop'],
    'batch_size'    : [16, 32, 64],
}

def random_individual():
    return {gene: random.choice(values) for gene, values in SEARCH_SPACE.items()}

L2_REG = tf.keras.regularizers.l2(1e-4)  

def build_model(ind):
    model = models.Sequential()
    input_added = False

    for i in range(ind['n_conv_blocks']):
        if not input_added:
            model.add(layers.Conv2D(ind['filters'],
                                    (ind['kernel_size'], ind['kernel_size']),
                                    activation=ind['activation'],
                                    padding='same',
                                    kernel_regularizer=L2_REG,
                                    input_shape=(*IMG_SIZE, 1)))
            input_added = True
        else:
            model.add(layers.Conv2D(ind['filters'],
                                    (ind['kernel_size'], ind['kernel_size']),
                                    activation=ind['activation'],
                                    padding='same',
                                    kernel_regularizer=L2_REG))
        if ind['use_batchnorm']:
            model.add(layers.BatchNormalization())
        model.add(layers.MaxPooling2D(2, 2))

    model.add(layers.GlobalAveragePooling2D())
    model.add(layers.Dense(ind['dense_units'], activation=ind['activation'],
                           kernel_regularizer=L2_REG))

    if ind['dropout_rate'] > 0:
        model.add(layers.Dropout(ind['dropout_rate']))

    model.add(layers.Dense(1, activation='sigmoid'))

    lr = ind['learning_rate']
    if ind['optimizer'] == 'adam':
        opt = tf.keras.optimizers.Adam(learning_rate=lr)
    elif ind['optimizer'] == 'sgd':
        opt = tf.keras.optimizers.SGD(learning_rate=lr, momentum=0.9)
    else:
        opt = tf.keras.optimizers.RMSprop(learning_rate=lr)

    model.compile(optimizer=opt, loss='binary_crossentropy',
                  metrics=['accuracy', tf.keras.metrics.Recall(name='recall')])
    return model

EVAL_EPOCHS = 5   

OBJECTIVE_DIRECTIONS = {
    'val_accuracy': 'max',   
    'val_recall':   'max',  
    'n_params':     'min',   
}

def evaluate(ind):
    tf.keras.backend.clear_session() 
    try:
        td = train_gen.flow_from_directory(TRAIN_DIR, target_size=IMG_SIZE,
                                           batch_size=ind['batch_size'],
                                           class_mode='binary', shuffle=True,
                                           color_mode='grayscale',
                                           subset='training', seed=42)
        vd = val_gen.flow_from_directory(TRAIN_DIR, target_size=IMG_SIZE,
                                         batch_size=ind['batch_size'],
                                         class_mode='binary',
                                         color_mode='grayscale',
                                         subset='validation', seed=42)
        model = build_model(ind)
        history = model.fit(td, epochs=EVAL_EPOCHS, validation_data=vd,
                            class_weight=class_weight_from(td), verbose=0)

        fitness = {
            'val_accuracy': float(np.mean(history.history['val_accuracy'][-2:])),
            'val_recall':   float(np.mean(history.history['val_recall'][-2:])),
            'n_params':     int(model.count_params()),
        }
        del model
        return fitness
    except Exception as e:
        print(f"  [Error evaluando individuo: {e}]")
        return {'val_accuracy': 0.0, 'val_recall': 0.0, 'n_params': float('inf')}

def crossover(parent1, parent2):
    child = {}
    for gene in SEARCH_SPACE:
        child[gene] = random.choice([parent1[gene], parent2[gene]])
    return child

def mutate(individual, mutation_rate=0.2):
    mutant = copy.deepcopy(individual)
    for gene in SEARCH_SPACE:
        if random.random() < mutation_rate:
            mutant[gene] = random.choice(SEARCH_SPACE[gene])
    return mutant

def dominates(fit_a, fit_b):
    not_worse_in_all = True
    better_in_one = False
    for name, direction in OBJECTIVE_DIRECTIONS.items():
        va, vb = fit_a[name], fit_b[name]
        if direction == 'max':
            if va < vb: not_worse_in_all = False
            if va > vb: better_in_one = True
        else:  
            if va > vb: not_worse_in_all = False
            if va < vb: better_in_one = True
    return not_worse_in_all and better_in_one

def fast_non_dominated_sort(fitnesses):
    n = len(fitnesses)
    S = [[] for _ in range(n)]
    dom_count = [0] * n
    ranks = [0] * n
    fronts = [[]]

    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if dominates(fitnesses[p], fitnesses[q]):
                S[p].append(q)
            elif dominates(fitnesses[q], fitnesses[p]):
                dom_count[p] += 1
        if dom_count[p] == 0:
            ranks[p] = 0
            fronts[0].append(p)

    i = 0
    while fronts[i]:
        next_front = []
        for p in fronts[i]:
            for q in S[p]:
                dom_count[q] -= 1
                if dom_count[q] == 0:
                    ranks[q] = i + 1
                    next_front.append(q)
        i += 1
        fronts.append(next_front)
    fronts.pop()  
    return fronts, ranks

def crowding_distance(fitnesses, front):
    distance = {i: 0.0 for i in front}
    if len(front) <= 2:
        for i in front:
            distance[i] = float('inf')
        return distance

    for name in OBJECTIVE_DIRECTIONS:
        front_sorted = sorted(front, key=lambda i: fitnesses[i][name])
        vmin = fitnesses[front_sorted[0]][name]
        vmax = fitnesses[front_sorted[-1]][name]
        distance[front_sorted[0]] = float('inf')
        distance[front_sorted[-1]] = float('inf')
        if vmax - vmin == 0:
            continue
        for k in range(1, len(front_sorted) - 1):
            prev_val = fitnesses[front_sorted[k - 1]][name]
            next_val = fitnesses[front_sorted[k + 1]][name]
            distance[front_sorted[k]] += (next_val - prev_val) / (vmax - vmin)
    return distance

def select_by_nsga2(pool, target_size):
    if len(pool) <= target_size:
        return list(pool)
    fitnesses = [f for _, f in pool]
    fronts, _ = fast_non_dominated_sort(fitnesses)
    selected_idx = []
    for front in fronts:
        if len(selected_idx) + len(front) <= target_size:
            selected_idx.extend(front)
        else:
            cd = crowding_distance(fitnesses, front)
            front_sorted = sorted(front, key=lambda i: -cd[i])
            remaining = target_size - len(selected_idx)
            selected_idx.extend(front_sorted[:remaining])
            break
    return [pool[i] for i in selected_idx]

def crowded_tournament_selection(pool, ranks, crowding, k=3):
    contestants = random.sample(range(len(pool)), k)
    def key(i):
        return (ranks[i], -crowding.get(i, 0.0))
    winner = min(contestants, key=key)
    return pool[winner][0] 

def choose_best_tradeoff(archive, weights=None):
    if weights is None:
        weights = {'val_accuracy': 1/3, 'val_recall': 1/3, 'n_params': 1/3}

    fits = [f for _, f in archive]
    mins = {k: min(f[k] for f in fits) for k in OBJECTIVE_DIRECTIONS}
    maxs = {k: max(f[k] for f in fits) for k in OBJECTIVE_DIRECTIONS}

    best_score, best_ind, best_fit = -1.0, None, None
    for ind, fit in archive:
        score = 0.0
        for k, direction in OBJECTIVE_DIRECTIONS.items():
            rng = maxs[k] - mins[k]
            norm = 0.5 if rng == 0 else (fit[k] - mins[k]) / rng
            if direction == 'min':
                norm = 1 - norm
            score += weights[k] * norm
        if score > best_score:
            best_score, best_ind, best_fit = score, ind, fit
    return best_ind, best_fit

POP_SIZE      = 10     
N_GENERATIONS = 20  
MUTATION_RATE = 0.2
ELITISM       = 2    
ARCHIVE_SIZE  = 2 * POP_SIZE  

def genetic_algorithm():
    print("═" * 60)
    print("  ALGORITMO GENÉTICO MULTIOBJETIVO (NSGA-II) — Optimización de CNN")
    print(f"  Población: {POP_SIZE}  |  Generaciones: {N_GENERATIONS}")
    print(f"  Objetivos: {list(OBJECTIVE_DIRECTIONS.keys())}")
    print("═" * 60)

    population = [random_individual() for _ in range(POP_SIZE)]
    archive = []

    history_best = {name: [] for name in OBJECTIVE_DIRECTIONS}

    for gen in range(N_GENERATIONS):
        print(f"\n▶️ Generación {gen + 1}/{N_GENERATIONS}")
        print("-" * 50)

        fitnesses_pop = []
        for i, ind in enumerate(population):
            print(f"  Individuo {i+1}/{POP_SIZE} — evaluando...", end=" ")
            f = evaluate(ind)
            fitnesses_pop.append(f)
            print(f"acc={f['val_accuracy']:.4f}  recall={f['val_recall']:.4f}  "
                  f"params={f['n_params']:,}")

        pool_pop = list(zip(population, fitnesses_pop))
        combined = archive + pool_pop  

        fronts, ranks = fast_non_dominated_sort([f for _, f in combined])
        crowding = {}
        for front in fronts:
            crowding.update(crowding_distance([f for _, f in combined], front))

        best_acc = max(fitnesses_pop, key=lambda f: f['val_accuracy'])['val_accuracy']
        best_rec = max(fitnesses_pop, key=lambda f: f['val_recall'])['val_recall']
        best_par = min(fitnesses_pop, key=lambda f: f['n_params'])['n_params']
        avg_acc  = np.mean([f['val_accuracy'] for f in fitnesses_pop])
        n_pareto = len(fronts[0])
        print(f"\n  Mejor accuracy gen {gen+1}: {best_acc:.4f}  |  Promedio: {avg_acc:.4f}")
        print(f"  Mejor recall gen {gen+1}: {best_rec:.4f}  |  Modelo más chico: {best_par:,} params")
        print(f"  Individuos en el frente de Pareto (front 0) de esta ronda: {n_pareto}")

        history_best['val_accuracy'].append(best_acc)
        history_best['val_recall'].append(best_rec)
        history_best['n_params'].append(best_par)

        archive = select_by_nsga2(combined, ARCHIVE_SIZE)

        elite = select_by_nsga2(combined, ELITISM)
        new_pop = [copy.deepcopy(ind) for ind, _ in elite]

        while len(new_pop) < POP_SIZE:
            p1 = crowded_tournament_selection(combined, ranks, crowding)
            p2 = crowded_tournament_selection(combined, ranks, crowding)
            child = crossover(p1, p2)
            child = mutate(child, MUTATION_RATE)
            new_pop.append(child)

        population = new_pop

    print("\n" + "═" * 60)
    print("  EVOLUCIÓN COMPLETADA")
    print(f"  Individuos en el frente de Pareto final: {len(archive)}")
    for ind, fit in sorted(archive, key=lambda x: -x[1]['val_accuracy']):
        print(f"    acc={fit['val_accuracy']:.4f}  recall={fit['val_recall']:.4f}  "
              f"params={fit['n_params']:,}")
    print("═" * 60)

    return archive, history_best

pareto_archive, history_best = genetic_algorithm()

best_individual, best_fitness = choose_best_tradeoff(pareto_archive)

print("\n▶️ Individuo elegido del frente de Pareto (mejor compromiso):")
print(f"    val_accuracy = {best_fitness['val_accuracy']:.4f}")
print(f"    val_recall   = {best_fitness['val_recall']:.4f}")
print(f"    n_params     = {best_fitness['n_params']:,}")
print("  Cromosoma:")
for gene, val in best_individual.items():
    print(f"    {gene:<18} = {val}")

print("\n▶️ Entrenando modelo final con el individuo elegido (30 épocas)...")
tf.keras.backend.clear_session()

td_final = train_gen.flow_from_directory(TRAIN_DIR, target_size=IMG_SIZE,
                                          batch_size=best_individual['batch_size'],
                                          class_mode='binary',
                                          color_mode='grayscale',
                                          subset='training', seed=42)
vd_final = val_gen.flow_from_directory(TRAIN_DIR, target_size=IMG_SIZE,
                                        batch_size=best_individual['batch_size'],
                                        class_mode='binary',
                                        color_mode='grayscale',
                                        subset='validation', seed=42)

cw_final = class_weight_from(td_final)
print(f"  Conteo de clases (train): {np.bincount(td_final.classes)}  "
      f"(índices: {td_final.class_indices})")
print(f"  class_weight aplicado: {cw_final}")

final_model = build_model(best_individual)
final_model.summary()

callbacks = [
    tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(patience=3, factor=0.5, verbose=1)
]

final_history = final_model.fit(td_final, epochs=30,
                                 validation_data=vd_final,
                                 class_weight=cw_final,
                                 callbacks=callbacks, verbose=1)

test_loss, test_acc, test_recall = final_model.evaluate(test_data)
print(f"\n✔ Test Accuracy : {test_acc:.4f}")
print(f"✔ Test Recall   : {test_recall:.4f}")
print(f"✔ Test Loss     : {test_loss:.4f}")



fig, axes = plt.subplots(2, 3, figsize=(16, 9))

axes[0, 0].plot(range(1, len(history_best['val_accuracy'])+1),
                history_best['val_accuracy'], 'o-', color='#2E5090', label='Accuracy')
axes[0, 0].plot(range(1, len(history_best['val_recall'])+1),
                history_best['val_recall'], 's-', color='#E07B39', label='Recall')
axes[0, 0].set_title('Evolución del AG\n(mejor accuracy/recall por generación)')
axes[0, 0].set_xlabel('Generación'); axes[0, 0].set_ylabel('Valor')
axes[0, 0].set_ylim(0, 1); axes[0, 0].legend(); axes[0, 0].grid(True, alpha=0.3)

fp_acc    = [f['val_accuracy'] for _, f in pareto_archive]
fp_params = [f['n_params']     for _, f in pareto_archive]
fp_recall = [f['val_recall']   for _, f in pareto_archive]
sc = axes[0, 1].scatter(fp_params, fp_acc, c=fp_recall, cmap='viridis', s=80, edgecolor='k')
axes[0, 1].set_title('Frente de Pareto final')
axes[0, 1].set_xlabel('N° de parámetros'); axes[0, 1].set_ylabel('val_accuracy')
plt.colorbar(sc, ax=axes[0, 1], label='val_recall')
axes[0, 1].grid(True, alpha=0.3)

axes[0, 2].plot(range(1, len(history_best['n_params'])+1),
                history_best['n_params'], '^-', color='#5C8A3A')
axes[0, 2].set_title('Evolución del AG\n(modelo más chico por generación)')
axes[0, 2].set_xlabel('Generación'); axes[0, 2].set_ylabel('N° de parámetros')
axes[0, 2].grid(True, alpha=0.3)

axes[1, 0].plot(final_history.history['accuracy'],     label='Train', color='#2E5090')
axes[1, 0].plot(final_history.history['val_accuracy'], label='Val',   color='#E07B39')
axes[1, 0].set_title('Accuracy — Modelo Final'); axes[1, 0].legend()
axes[1, 0].set_xlabel('Época'); axes[1, 0].set_ylabel('Accuracy')
axes[1, 0].grid(True, alpha=0.3)

axes[1, 1].plot(final_history.history['loss'],     label='Train', color='#2E5090')
axes[1, 1].plot(final_history.history['val_loss'], label='Val',   color='#E07B39')
axes[1, 1].set_title('Loss — Modelo Final'); axes[1, 1].legend()
axes[1, 1].set_xlabel('Época'); axes[1, 1].set_ylabel('Loss')
axes[1, 1].grid(True, alpha=0.3)

axes[1, 2].plot(final_history.history['recall'],     label='Train', color='#2E5090')
axes[1, 2].plot(final_history.history['val_recall'], label='Val',   color='#E07B39')
axes[1, 2].set_title('Recall (neumonía) — Modelo Final'); axes[1, 2].legend()
axes[1, 2].set_xlabel('Época'); axes[1, 2].set_ylabel('Recall')
axes[1, 2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('evolucion_cnn_multiobjetivo.png', dpi=150, bbox_inches='tight')
plt.show()