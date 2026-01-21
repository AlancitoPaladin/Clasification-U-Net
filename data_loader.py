"""
data_loader.py - Sistema de carga de datos con augmentación para segmentación
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from pathlib import Path
import cv2
from typing import Tuple, List


class BrainTumorDataLoader:
    """
    Cargador de datos para el dataset de tumores cerebrales
    Maneja la carga, preprocesamiento y augmentación de imágenes y máscaras
    """

    def __init__(self, data_dir: str, img_size: Tuple[int, int] = (256, 256),
                 batch_size: int = 8, validation_split: float = 0.2):
        """
        Inicializa el data loader

        Args:
            data_dir: Directorio raíz del dataset (debe contener Training/ y Testing/)
            img_size: Tamaño de redimensionamiento de las imágenes
            batch_size: Tamaño del batch
            validation_split: Proporción de datos de entrenamiento para validación
        """
        self.data_dir = Path(data_dir)
        self.img_size = img_size
        self.batch_size = batch_size
        self.validation_split = validation_split

        self.classes = ['glioma', 'meningioma', 'notumor', 'pituitary']

    def load_image_and_mask(self, img_path: str, mask_path: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Carga y preprocesa una imagen y su máscara

        Args:
            img_path: Ruta de la imagen
            mask_path: Ruta de la máscara

        Returns:
            Tuple (imagen normalizada, máscara binaria)
        """
        # Cargar imagen
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, self.img_size)
        img = img.astype(np.float32) / 255.0

        # Cargar máscara
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        mask = cv2.resize(mask, self.img_size)
        mask = (mask > 127).astype(np.float32)  # Binarizar
        mask = np.expand_dims(mask, axis=-1)

        return img, mask

    def scan_dataset(self, subset: str = 'Training') -> List[Tuple[str, str]]:
        """
        Escanea el dataset y retorna lista de pares (imagen, máscara)

        Soporta múltiples estructuras de carpetas:
        1. imagen.jpg + imagen_mask.jpg en la misma carpeta
        2. imagen.jpg en carpeta principal + masks/imagen.jpg
        3. Carpetas separadas: images/ y masks/

        Args:
            subset: 'Training' o 'Testing'

        Returns:
            Lista de tuplas (ruta_imagen, ruta_mascara)
        """
        data_pairs = []
        subset_dir = self.data_dir / subset

        print(f"\nBuscando imágenes en: {subset_dir}")

        if not subset_dir.exists():
            print(f"❌ ERROR: El directorio {subset_dir} no existe")
            print(f"   Estructura esperada: {self.data_dir}/{subset}/[glioma|meningioma|notumor|pituitary]/")
            return data_pairs

        for tumor_class in self.classes:
            class_dir = subset_dir / tumor_class

            if not class_dir.exists():
                print(f"⚠ Advertencia: {class_dir} no existe, saltando...")
                continue

            # Buscar imágenes (jpg, png, jpeg)
            img_extensions = ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']
            img_files = []
            for ext in img_extensions:
                img_files.extend(class_dir.glob(ext))

            # También buscar en subcarpeta 'images' si existe
            images_subdir = class_dir / 'images'
            if images_subdir.exists():
                for ext in img_extensions:
                    img_files.extend(images_subdir.glob(ext))

            img_files = sorted(list(set(img_files)))  # Eliminar duplicados

            # Filtrar archivos que ya son máscaras
            img_files = [f for f in img_files if '_mask' not in f.stem.lower() and 'mask' != f.stem.lower()]

            print(f"  📁 {tumor_class}: encontradas {len(img_files)} imágenes")

            for img_path in img_files:
                mask_path = None

                # Estrategia 1: Buscar archivo con sufijo _mask
                for suffix in ['_mask', '_Mask', '_MASK', 'mask', 'Mask']:
                    for ext in ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']:
                        candidate = img_path.parent / f"{img_path.stem}{suffix}{ext}"
                        if candidate.exists():
                            mask_path = candidate
                            break
                    if mask_path:
                        break

                # Estrategia 2: Buscar en subcarpeta 'masks'
                if not mask_path:
                    masks_dir = class_dir / 'masks'
                    if masks_dir.exists():
                        for ext in ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']:
                            candidate = masks_dir / f"{img_path.stem}{ext}"
                            if candidate.exists():
                                mask_path = candidate
                                break

                # Estrategia 3: Buscar en carpeta paralela 'masks' al mismo nivel que 'images'
                if not mask_path and img_path.parent.name == 'images':
                    masks_dir = img_path.parent.parent / 'masks'
                    if masks_dir.exists():
                        for ext in ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']:
                            candidate = masks_dir / f"{img_path.stem}{ext}"
                            if candidate.exists():
                                mask_path = candidate
                                break

                if mask_path and mask_path.exists():
                    data_pairs.append((str(img_path), str(mask_path)))
                else:
                    print(f"     ⚠ No se encontró máscara para: {img_path.name}")

        print(f"\n✓ Total de pares (imagen, máscara) encontrados: {len(data_pairs)}")

        if len(data_pairs) == 0:
            print("\n" + "=" * 80)
            print("❌ ERROR: NO SE ENCONTRARON PARES DE IMÁGENES Y MÁSCARAS")
            print("=" * 80)
            print("\nEstructuras de carpetas soportadas:\n")
            print("Opción 1 - Máscaras con sufijo:")
            print("  dataset/Training/glioma/")
            print("    ├── image001.jpg")
            print("    ├── image001_mask.jpg")
            print("    ├── image002.jpg")
            print("    └── image002_mask.jpg")
            print("\nOpción 2 - Carpeta de máscaras:")
            print("  dataset/Training/glioma/")
            print("    ├── image001.jpg")
            print("    ├── image002.jpg")
            print("    └── masks/")
            print("        ├── image001.jpg")
            print("        └── image002.jpg")
            print("\nOpción 3 - Carpetas separadas:")
            print("  dataset/Training/glioma/")
            print("    ├── images/")
            print("    │   ├── image001.jpg")
            print("    │   └── image002.jpg")
            print("    └── masks/")
            print("        ├── image001.jpg")
            print("        └── image002.jpg")
            print("\n" + "=" * 80)
            print("\n💡 Sugerencias:")
            print("  1. Verifica que el directorio del dataset sea correcto")
            print("  2. Asegúrate de que las imágenes y máscaras tengan los mismos nombres base")
            print("  3. Las máscaras deben ser imágenes binarias (0=fondo, 255=tumor)")
            print("=" * 80 + "\n")

        return data_pairs

    def create_tf_dataset(self, data_pairs: List[Tuple[str, str]],
                          augment: bool = True, shuffle: bool = True) -> tf.data.Dataset:
        """
        Crea un tf.data.Dataset optimizado

        Args:
            data_pairs: Lista de pares (imagen, máscara)
            augment: Si aplicar data augmentation
            shuffle: Si mezclar los datos

        Returns:
            tf.data.Dataset
        """
        def load_data(img_path, mask_path):
            img, mask = self.load_image_and_mask(img_path.numpy().decode('utf-8'),
                                                   mask_path.numpy().decode('utf-8'))
            return img, mask

        def tf_load_data(img_path, mask_path):
            img, mask = tf.py_function(load_data, [img_path, mask_path], [tf.float32, tf.float32])
            img.set_shape([*self.img_size, 3])
            mask.set_shape([*self.img_size, 1])
            return img, mask

        def augment_data(img, mask):
            # Flip horizontal aleatorio
            if tf.random.uniform(()) > 0.5:
                img = tf.image.flip_left_right(img)
                mask = tf.image.flip_left_right(mask)

            # Flip vertical aleatorio
            if tf.random.uniform(()) > 0.5:
                img = tf.image.flip_up_down(img)
                mask = tf.image.flip_up_down(mask)

            # Rotación aleatoria (90, 180, 270 grados)
            k = tf.random.uniform((), minval=0, maxval=4, dtype=tf.int32)
            img = tf.image.rot90(img, k)
            mask = tf.image.rot90(mask, k)

            # Ajustes de brillo y contraste
            img = tf.image.random_brightness(img, max_delta=0.2)
            img = tf.image.random_contrast(img, lower=0.8, upper=1.2)
            img = tf.clip_by_value(img, 0.0, 1.0)

            return img, mask

        # Separar paths
        img_paths = [pair[0] for pair in data_pairs]
        mask_paths = [pair[1] for pair in data_pairs]

        # Crear dataset
        dataset = tf.data.Dataset.from_tensor_slices((img_paths, mask_paths))

        if shuffle:
            dataset = dataset.shuffle(buffer_size=len(data_pairs))

        dataset = dataset.map(tf_load_data, num_parallel_calls=tf.data.AUTOTUNE)

        if augment:
            dataset = dataset.map(augment_data, num_parallel_calls=tf.data.AUTOTUNE)

        dataset = dataset.batch(self.batch_size)
        dataset = dataset.prefetch(tf.data.AUTOTUNE)

        return dataset

    def get_train_val_datasets(self) -> Tuple[tf.data.Dataset, tf.data.Dataset]:
        """
        Obtiene datasets de entrenamiento y validación

        Returns:
            Tuple (train_dataset, val_dataset)
        """
        data_pairs = self.scan_dataset('Training')

        if len(data_pairs) == 0:
            raise ValueError(
                "No se encontraron pares de imágenes y máscaras. "
                "Por favor verifica la estructura del dataset y que las máscaras existan."
            )

        # Dividir en train y validación
        np.random.shuffle(data_pairs)
        split_idx = int(len(data_pairs) * (1 - self.validation_split))

        # Asegurar que ambos conjuntos tengan al menos 1 elemento
        split_idx = max(1, min(split_idx, len(data_pairs) - 1))

        train_pairs = data_pairs[:split_idx]
        val_pairs = data_pairs[split_idx:]

        print(f"\n✓ Dataset dividido:")
        print(f"  - Entrenamiento: {len(train_pairs)} pares")
        print(f"  - Validación: {len(val_pairs)} pares")

        train_dataset = self.create_tf_dataset(train_pairs, augment=True, shuffle=True)
        val_dataset = self.create_tf_dataset(val_pairs, augment=False, shuffle=False)

        return train_dataset, val_dataset

    def get_test_dataset(self) -> tf.data.Dataset:
        """
        Obtiene dataset de prueba

        Returns:
            test_dataset
        """
        data_pairs = self.scan_dataset('Testing')

        if len(data_pairs) == 0:
            raise ValueError(
                "No se encontraron pares de imágenes y máscaras en el conjunto de prueba."
            )

        print(f"\n✓ Dataset de prueba: {len(data_pairs)} pares")

        test_dataset = self.create_tf_dataset(data_pairs, augment=False, shuffle=False)

        return test_dataset


if __name__ == "__main__":
    # Prueba del data loader
    data_loader = BrainTumorDataLoader(
        data_dir='path/to/dataset',
        img_size=(256, 256),
        batch_size=8
    )

    print("Data loader inicializado correctamente")