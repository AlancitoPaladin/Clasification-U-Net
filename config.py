"""
config.py - Configuración centralizada del proyecto
"""

import os
from dataclasses import dataclass, field
from typing import Tuple, List


@dataclass
class DataConfig:
    """Configuración de datos"""
    data_dir: str = 'dataset'
    img_size: Tuple[int, int] = (256, 256)
    batch_size: int = 8
    validation_split: float = 0.2
    num_channels: int = 3
    classes: List[str] = field(default_factory=lambda: ['glioma', 'meningioma', 'notumor', 'pituitary'])

    # Augmentación
    use_augmentation: bool = True
    horizontal_flip: bool = True
    vertical_flip: bool = True
    rotation: bool = True
    brightness_range: Tuple[float, float] = (0.8, 1.2)
    contrast_range: Tuple[float, float] = (0.8, 1.2)


@dataclass
class ModelConfig:
    """Configuración del modelo"""
    filters_base: int = 64
    num_classes: int = 1  # Segmentación binaria
    use_batch_norm: bool = True
    dropout_rate: float = 0.0
    kernel_initializer: str = 'he_normal'
    activation: str = 'relu'
    final_activation: str = 'sigmoid'


@dataclass
class TrainingConfig:
    """Configuración de entrenamiento"""
    epochs: int = 100
    learning_rate: float = 1e-4
    optimizer: str = 'adam'

    # Loss weights
    bce_weight: float = 0.5
    dice_weight: float = 0.5

    # Callbacks
    early_stopping_patience: int = 10
    early_stopping_monitor: str = 'val_dice_coefficient'
    early_stopping_mode: str = 'max'

    reduce_lr_patience: int = 5
    reduce_lr_factor: float = 0.5
    min_lr: float = 1e-7
    reduce_lr_monitor: str = 'val_loss'

    checkpoint_monitor: str = 'val_dice_coefficient'
    checkpoint_mode: str = 'max'

    # Output
    output_dir: str = 'outputs'
    save_best_only: bool = True
    tensorboard_enabled: bool = True
    csv_logger_enabled: bool = True


@dataclass
class PredictionConfig:
    """Configuración de predicción"""
    threshold: float = 0.5
    batch_prediction: bool = False
    save_predictions: bool = True
    visualization_enabled: bool = True
    overlay_alpha: float = 0.5


class Config:
    """Configuración principal del proyecto"""

    def __init__(self):
        self.data = DataConfig()
        self.model = ModelConfig()
        self.training = TrainingConfig()
        self.prediction = PredictionConfig()

        # Configuración de GPU
        self.use_gpu: bool = True
        self.gpu_memory_growth: bool = True
        self.mixed_precision: bool = False

        # Reproducibilidad
        self.seed: int = 42
        self.deterministic: bool = False

    def setup_gpu(self):
        """Configura el uso de GPU"""
        import tensorflow as tf

        if self.use_gpu:
            gpus = tf.config.list_physical_devices('GPU')
            if gpus:
                try:
                    for gpu in gpus:
                        if self.gpu_memory_growth:
                            tf.config.experimental.set_memory_growth(gpu, True)
                    print(f"✓ GPU configurada: {len(gpus)} dispositivo(s)")
                except RuntimeError as e:
                    print(f"Error configurando GPU: {e}")
            else:
                print("⚠ No se detectó GPU, usando CPU")

        if self.mixed_precision:
            policy = tf.keras.mixed_precision.Policy('mixed_float16')
            tf.keras.mixed_precision.set_global_policy(policy)
            print("✓ Mixed precision habilitada")

    def setup_seed(self):
        """Configura la semilla para reproducibilidad"""
        import numpy as np
        import tensorflow as tf
        import random

        np.random.seed(self.seed)
        tf.random.set_seed(self.seed)
        random.seed(self.seed)

        if self.deterministic:
            import os
            os.environ['TF_DETERMINISTIC_OPS'] = '1'
            os.environ['TF_CUDNN_DETERMINISTIC'] = '1'
            print(f"✓ Semilla configurada: {self.seed} (modo determinista)")
        else:
            print(f"✓ Semilla configurada: {self.seed}")

    def validate(self):
        """Valida la configuración"""
        errors = []

        # Validar data
        if not os.path.exists(self.data.data_dir):
            errors.append(f"Directorio de datos no existe: {self.data.data_dir}")

        if self.data.batch_size < 1:
            errors.append("batch_size debe ser >= 1")

        if not (0 < self.data.validation_split < 1):
            errors.append("validation_split debe estar entre 0 y 1")

        # Validar modelo
        if self.model.filters_base < 8:
            errors.append("filters_base debe ser >= 8")

        # Validar training
        if self.training.epochs < 1:
            errors.append("epochs debe ser >= 1")

        if self.training.learning_rate <= 0:
            errors.append("learning_rate debe ser > 0")

        weights_sum = self.training.bce_weight + self.training.dice_weight
        if abs(weights_sum - 1.0) > 1e-6:
            print(f"⚠ Advertencia: bce_weight + dice_weight = {weights_sum} (se recomienda que sumen 1.0)")

        # Validar prediction
        if not (0 < self.prediction.threshold < 1):
            errors.append("threshold debe estar entre 0 y 1")

        if errors:
            raise ValueError(f"Errores de configuración:\n" + "\n".join(f"- {e}" for e in errors))

        print("✓ Configuración validada correctamente")

    def print_config(self):
        """Imprime la configuración actual"""
        print("\n" + "=" * 80)
        print("CONFIGURACIÓN DEL PROYECTO")
        print("=" * 80)

        print("\n📊 DATOS:")
        print(f"  - Directorio: {self.data.data_dir}")
        print(f"  - Tamaño de imagen: {self.data.img_size}")
        print(f"  - Batch size: {self.data.batch_size}")
        print(f"  - Validación split: {self.data.validation_split:.1%}")
        print(f"  - Augmentación: {self.data.use_augmentation}")

        print("\n🏗️ MODELO:")
        print(f"  - Filtros base: {self.model.filters_base}")
        print(f"  - Batch Normalization: {self.model.use_batch_norm}")
        print(f"  - Dropout: {self.model.dropout_rate}")

        print("\n🎯 ENTRENAMIENTO:")
        print(f"  - Épocas: {self.training.epochs}")
        print(f"  - Learning rate: {self.training.learning_rate}")
        print(f"  - Optimizador: {self.training.optimizer}")
        print(f"  - Loss weights (BCE/Dice): {self.training.bce_weight}/{self.training.dice_weight}")
        print(f"  - Early stopping patience: {self.training.early_stopping_patience}")

        print("\n🖥️ HARDWARE:")
        print(f"  - Usar GPU: {self.use_gpu}")
        print(f"  - Mixed precision: {self.mixed_precision}")

        print("\n🔢 REPRODUCIBILIDAD:")
        print(f"  - Semilla: {self.seed}")
        print(f"  - Determinista: {self.deterministic}")

        print("=" * 80 + "\n")

    def to_dict(self):
        """Convierte la configuración a diccionario"""
        return {
            'data': vars(self.data),
            'model': vars(self.model),
            'training': vars(self.training),
            'prediction': vars(self.prediction),
            'gpu': {
                'use_gpu': self.use_gpu,
                'gpu_memory_growth': self.gpu_memory_growth,
                'mixed_precision': self.mixed_precision
            },
            'reproducibility': {
                'seed': self.seed,
                'deterministic': self.deterministic
            }
        }

    def save(self, filepath: str):
        """Guarda la configuración en un archivo JSON"""
        import json

        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=4)

        print(f"✓ Configuración guardada en: {filepath}")

    @classmethod
    def load(cls, filepath: str):
        """Carga la configuración desde un archivo JSON"""
        import json

        with open(filepath, 'r') as f:
            config_dict = json.load(f)

        config = cls()

        # Cargar data config
        for key, value in config_dict['data'].items():
            if hasattr(config.data, key):
                setattr(config.data, key, value)

        # Cargar model config
        for key, value in config_dict['model'].items():
            if hasattr(config.model, key):
                setattr(config.model, key, value)

        # Cargar training config
        for key, value in config_dict['training'].items():
            if hasattr(config.training, key):
                setattr(config.training, key, value)

        # Cargar prediction config
        for key, value in config_dict['prediction'].items():
            if hasattr(config.prediction, key):
                setattr(config.prediction, key, value)

        # Cargar GPU config
        for key, value in config_dict['gpu'].items():
            if hasattr(config, key):
                setattr(config, key, value)

        # Cargar reproducibility config
        for key, value in config_dict['reproducibility'].items():
            if hasattr(config, key):
                setattr(config, key, value)

        print(f"✓ Configuración cargada desde: {filepath}")

        return config


# Configuración por defecto
DEFAULT_CONFIG = Config()

if __name__ == "__main__":
    # Prueba de configuración
    config = Config()
    config.print_config()
    config.validate()

    # Guardar configuración
    config.save('config_example.json')

    # Cargar configuración
    loaded_config = Config.load('config_example.json')
    loaded_config.print_config()
