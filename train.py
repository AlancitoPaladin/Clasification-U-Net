"""
train_classification.py - Entrenamiento para CLASIFICACIÓN de tumores cerebrales
(Alternativa cuando no hay máscaras de segmentación disponibles)
"""

import argparse
import json
import os
from datetime import datetime

import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau,
    TensorBoard, CSVLogger
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator


class ClassificationConfig:
    """Configuración para clasificación"""

    def __init__(self):
        self.data_dir = 'dataset'
        self.output_dir = 'outputs_classification'
        self.img_size = (224, 224)
        self.batch_size = 32
        self.epochs = 50
        self.learning_rate = 1e-4
        self.validation_split = 0.2

        # Número de clases
        self.num_classes = 4  # glioma, meningioma, notumor, pituitary

        # Callbacks
        self.early_stopping_patience = 10
        self.reduce_lr_patience = 5


def build_cnn_classifier(input_shape=(224, 224, 3), num_classes=4):
    """
    Construye un clasificador CNN para tumores cerebrales

    Args:
        input_shape: Forma de entrada
        num_classes: Número de clases

    Returns:
        Modelo compilado
    """
    model = models.Sequential([
        # Bloque 1
        layers.Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=input_shape),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Bloque 2
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Bloque 3
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Bloque 4
        layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Clasificador
        layers.GlobalAveragePooling2D(),
        layers.Dense(512, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])

    return model


def create_data_generators(config):
    """
    Crea generadores de datos con augmentación

    Args:
        config: Configuración

    Returns:
        train_generator, val_generator
    """
    # Generador de entrenamiento con augmentación
    train_datagen = ImageDataGenerator(
        rescale=1. / 255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        vertical_flip=True,
        zoom_range=0.2,
        shear_range=0.2,
        brightness_range=[0.8, 1.2],
        fill_mode='nearest',
        validation_split=config.validation_split
    )

    # Generador de validación sin augmentación
    val_datagen = ImageDataGenerator(
        rescale=1. / 255,
        validation_split=config.validation_split
    )

    # Crear generadores
    train_generator = train_datagen.flow_from_directory(
        os.path.join(config.data_dir, 'Training'),
        target_size=config.img_size,
        batch_size=config.batch_size,
        class_mode='categorical',
        subset='training',
        shuffle=True
    )

    val_generator = val_datagen.flow_from_directory(
        os.path.join(config.data_dir, 'Training'),
        target_size=config.img_size,
        batch_size=config.batch_size,
        class_mode='categorical',
        subset='validation',
        shuffle=False
    )

    return train_generator, val_generator


def create_callbacks(config, output_dir, target_accuracy=None, max_time_minutes=None):
    """
    Crea callbacks para el entrenamiento

    Args:
        config: Configuración
        output_dir: Directorio de salida
        target_accuracy: Exactitud objetivo (si se especifica, se detiene al alcanzarla)
        max_time_minutes: Tiempo máximo en minutos (opcional)
    """
    from custom_callbacks import StopAtAccuracy, TimeBasedStopping

    checkpoint_dir = os.path.join(output_dir, 'checkpoints')
    logs_dir = os.path.join(output_dir, 'logs')

    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)

    callbacks = [
        ModelCheckpoint(
            filepath=os.path.join(checkpoint_dir, 'best_model.h5'),
            monitor='val_accuracy',
            mode='max',
            save_best_only=True,
            verbose=1
        ),
        EarlyStopping(
            monitor='val_accuracy',
            mode='max',
            patience=config.early_stopping_patience,
            verbose=1,
            restore_best_weights=True
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            mode='min',
            factor=0.5,
            patience=config.reduce_lr_patience,
            min_lr=1e-7,
            verbose=1
        ),
        TensorBoard(
            log_dir=logs_dir,
            histogram_freq=1
        ),
        CSVLogger(
            filename=os.path.join(output_dir, 'training_log.csv')
        )
    ]

    # Agregar callback de exactitud objetivo si se especifica
    if target_accuracy is not None:
        callbacks.append(
            StopAtAccuracy(
                target_accuracy=target_accuracy,
                monitor='val_accuracy',
                verbose=1
            )
        )
        print(f"✓ Callback agregado: Detener al alcanzar {target_accuracy:.1%} de exactitud")

    # Agregar callback de tiempo límite si se especifica
    if max_time_minutes is not None:
        callbacks.append(
            TimeBasedStopping(
                max_time_minutes=max_time_minutes,
                verbose=1
            )
        )
        print(f"✓ Callback agregado: Detener después de {max_time_minutes} minutos")

    return callbacks


def plot_training_history(history, output_dir):
    """Grafica el historial de entrenamiento"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Accuracy
    axes[0].plot(history.history['accuracy'], label='Train')
    axes[0].plot(history.history['val_accuracy'], label='Validation')
    axes[0].set_title('Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True)

    # Loss
    axes[1].plot(history.history['loss'], label='Train')
    axes[1].plot(history.history['val_loss'], label='Validation')
    axes[1].set_title('Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'training_history.png'), dpi=150)
    plt.close()


def train_classifier(config, target_accuracy=None, max_time_minutes=None):
    """
    Función principal de entrenamiento para clasificación

    Args:
        config: Configuración
        target_accuracy: Exactitud objetivo para detener (ej: 0.95)
        max_time_minutes: Tiempo máximo en minutos
    """
    print("\n" + "=" * 80)
    print("CLASIFICACIÓN DE TUMORES CEREBRALES")
    print("=" * 80)

    if target_accuracy:
        print(f"🎯 META: Alcanzar {target_accuracy:.1%} de exactitud")
    if max_time_minutes:
        print(f"⏱️  TIEMPO LÍMITE: {max_time_minutes} minutos")

    # Crear directorio de salida
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(config.output_dir, f'run_{timestamp}')
    os.makedirs(output_dir, exist_ok=True)

    # Guardar configuración
    config_path = os.path.join(output_dir, 'config.json')
    with open(config_path, 'w') as f:
        json.dump(vars(config), f, indent=4)
    print(f"\n✓ Configuración guardada en: {config_path}")

    # Configurar GPU
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"\n✓ GPU detectada: {len(gpus)} dispositivo(s)")
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    else:
        print("\n⚠ No se detectó GPU, usando CPU")

    # Cargar datos
    print("\n" + "-" * 80)
    print("CARGANDO DATOS")
    print("-" * 80)

    train_generator, val_generator = create_data_generators(config)

    print(f"\n✓ Datos cargados:")
    print(f"  - Entrenamiento: {train_generator.samples} imágenes")
    print(f"  - Validación: {val_generator.samples} imágenes")
    print(f"  - Clases: {list(train_generator.class_indices.keys())}")

    # Construir modelo
    print("\n" + "-" * 80)
    print("CONSTRUYENDO MODELO")
    print("-" * 80)

    model = build_cnn_classifier(
        input_shape=(*config.img_size, 3),
        num_classes=config.num_classes
    )

    print(f"\n✓ Modelo creado con {model.count_params():,} parámetros")

    # Compilar modelo
    optimizer = tf.keras.optimizers.Adam(learning_rate=config.learning_rate)

    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy', tf.keras.metrics.TopKCategoricalAccuracy(k=2, name='top_2_accuracy')]
    )

    print(f"\n✓ Modelo compilado")
    print(f"  - Optimizador: Adam (lr={config.learning_rate})")
    print(f"  - Loss: Categorical Cross-Entropy")
    print(f"  - Métricas: Accuracy, Top-2 Accuracy")

    # Crear callbacks
    callbacks = create_callbacks(config, output_dir, target_accuracy, max_time_minutes)

    # Entrenar
    print("\n" + "=" * 80)
    print("INICIANDO ENTRENAMIENTO")
    print("=" * 80)

    history = model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=config.epochs,
        callbacks=callbacks,
        verbose=1
    )

    # Guardar modelo final
    final_model_path = os.path.join(output_dir, 'final_model.h5')
    model.save(final_model_path)
    print(f"\n✓ Modelo final guardado en: {final_model_path}")

    # Graficar historial
    plot_training_history(history, output_dir)
    print(f"✓ Gráficas guardadas en: {output_dir}/training_history.png")

    # Guardar historial
    history_path = os.path.join(output_dir, 'history.json')
    history_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    with open(history_path, 'w') as f:
        json.dump(history_dict, f, indent=4)

    print("\n" + "=" * 80)
    print("ENTRENAMIENTO COMPLETADO")
    print("=" * 80)
    print(f"\nMejor accuracy de validación: {max(history.history['val_accuracy']):.4f}")
    print(f"Resultados guardados en: {output_dir}")
    print("=" * 80 + "\n")

    return model, history


def parse_args():
    parser = argparse.ArgumentParser(
        description='Entrenar clasificador de tumores cerebrales'
    )

    parser.add_argument('--data_dir', type=str, default='dataset',
                        help='Directorio del dataset')
    parser.add_argument('--output_dir', type=str, default='outputs_classification',
                        help='Directorio de salida')
    parser.add_argument('--img_size', type=int, default=224,
                        help='Tamaño de imagen')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Tamaño del batch')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Número de épocas')
    parser.add_argument('--learning_rate', type=float, default=1e-4,
                        help='Learning rate')

    # NUEVOS PARÁMETROS
    parser.add_argument('--target_accuracy', type=float, default=None,
                        help='Detener al alcanzar esta exactitud (ej: 0.95 = 95%%)')
    parser.add_argument('--max_time', type=int, default=None,
                        help='Tiempo máximo en minutos')

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    config = ClassificationConfig()
    config.data_dir = args.data_dir
    config.output_dir = args.output_dir
    config.img_size = (args.img_size, args.img_size)
    config.batch_size = args.batch_size
    config.epochs = args.epochs
    config.learning_rate = args.learning_rate

    train_classifier(config, args.target_accuracy, args.max_time)
