"""
dataset_helper.py - Utilidad para verificar y preparar el dataset
"""

import os
import argparse
from pathlib import Path
from collections import defaultdict
import cv2
import numpy as np


def check_dataset_structure(data_dir: str):
    """
    Verifica la estructura del dataset y muestra un reporte detallado

    Args:
        data_dir: Directorio raíz del dataset
    """
    data_dir = Path(data_dir)

    print("\n" + "=" * 80)
    print("VERIFICACIÓN DE ESTRUCTURA DEL DATASET")
    print("=" * 80)
    print(f"\nDirectorio base: {data_dir.absolute()}")

    if not data_dir.exists():
        print(f"\n❌ ERROR: El directorio {data_dir} no existe")
        return

    # Verificar subsets
    subsets = ['Training', 'Testing']
    classes = ['glioma', 'meningioma', 'notumor', 'pituitary']

    total_images = 0
    total_masks = 0
    total_pairs = 0

    for subset in subsets:
        subset_dir = data_dir / subset

        print(f"\n{'─' * 80}")
        print(f"📁 {subset}")
        print(f"{'─' * 80}")

        if not subset_dir.exists():
            print(f"  ❌ No existe: {subset_dir}")
            continue

        subset_stats = defaultdict(lambda: {'images': 0, 'masks': 0, 'pairs': 0})

        for tumor_class in classes:
            class_dir = subset_dir / tumor_class

            if not class_dir.exists():
                print(f"  ⚠ {tumor_class}: No existe")
                continue

            # Buscar imágenes
            img_extensions = ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']
            img_files = []
            for ext in img_extensions:
                img_files.extend(class_dir.glob(ext))

            # También buscar en subcarpeta 'images'
            images_subdir = class_dir / 'images'
            if images_subdir.exists():
                for ext in img_extensions:
                    img_files.extend(images_subdir.glob(ext))

            img_files = list(set(img_files))
            img_files = [f for f in img_files if '_mask' not in f.stem.lower()]

            # Buscar máscaras
            mask_files = []

            # En la misma carpeta con sufijo
            for img_file in img_files:
                for suffix in ['_mask', '_Mask', '_MASK']:
                    for ext in ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']:
                        mask_candidate = img_file.parent / f"{img_file.stem}{suffix}{ext}"
                        if mask_candidate.exists():
                            mask_files.append(mask_candidate)
                            break

            # En carpeta masks
            masks_dir = class_dir / 'masks'
            if masks_dir.exists():
                for ext in img_extensions:
                    mask_files.extend(masks_dir.glob(ext))

            mask_files = list(set(mask_files))

            # Contar pares válidos
            pairs = 0
            for img_file in img_files:
                # Buscar máscara correspondiente
                mask_found = False

                for suffix in ['_mask', '_Mask', '_MASK', '']:
                    for ext in ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']:
                        mask_candidate = img_file.parent / f"{img_file.stem}{suffix}{ext}"
                        if mask_candidate.exists() and '_mask' in mask_candidate.stem.lower():
                            mask_found = True
                            break
                    if mask_found:
                        break

                if not mask_found and masks_dir.exists():
                    for ext in ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']:
                        mask_candidate = masks_dir / f"{img_file.stem}{ext}"
                        if mask_candidate.exists():
                            mask_found = True
                            break

                if mask_found:
                    pairs += 1

            subset_stats[tumor_class]['images'] = len(img_files)
            subset_stats[tumor_class]['masks'] = len(mask_files)
            subset_stats[tumor_class]['pairs'] = pairs

            status = "✓" if pairs > 0 else "❌"
            print(
                f"  {status} {tumor_class:.<20} Imágenes: {len(img_files):>3} | Máscaras: {len(mask_files):>3} | Pares: {pairs:>3}")

            total_images += len(img_files)
            total_masks += len(mask_files)
            total_pairs += pairs

    print(f"\n{'═' * 80}")
    print(f"RESUMEN TOTAL")
    print(f"{'═' * 80}")
    print(f"  Total de imágenes: {total_images}")
    print(f"  Total de máscaras: {total_masks}")
    print(f"  Total de pares válidos: {total_pairs}")
    print(f"{'═' * 80}\n")

    if total_pairs == 0:
        print("⚠ PROBLEMA DETECTADO: No se encontraron pares válidos de imágenes y máscaras\n")
        print_dataset_help()


def print_dataset_help():
    """Imprime ayuda sobre cómo estructurar el dataset"""
    print("\n" + "=" * 80)
    print("GUÍA: CÓMO ESTRUCTURAR EL DATASET")
    print("=" * 80)
    print("\nEl dataset debe seguir una de estas estructuras:\n")

    print("📌 OPCIÓN 1: Máscaras con sufijo '_mask'")
    print("-" * 40)
    print("dataset/")
    print("├── Training/")
    print("│   ├── glioma/")
    print("│   │   ├── img001.jpg")
    print("│   │   ├── img001_mask.jpg  ← mismo nombre + '_mask'")
    print("│   │   ├── img002.jpg")
    print("│   │   └── img002_mask.jpg")
    print("│   ├── meningioma/")
    print("│   ├── notumor/")
    print("│   └── pituitary/")
    print("└── Testing/")
    print("    └── (misma estructura)")

    print("\n📌 OPCIÓN 2: Carpeta de máscaras separada")
    print("-" * 40)
    print("dataset/")
    print("├── Training/")
    print("│   ├── glioma/")
    print("│   │   ├── img001.jpg")
    print("│   │   ├── img002.jpg")
    print("│   │   └── masks/")
    print("│   │       ├── img001.jpg  ← mismo nombre en carpeta masks/")
    print("│   │       └── img002.jpg")
    print("│   └── ...")
    print("└── Testing/")

    print("\n📌 OPCIÓN 3: Carpetas images/ y masks/ separadas")
    print("-" * 40)
    print("dataset/")
    print("├── Training/")
    print("│   ├── glioma/")
    print("│   │   ├── images/")
    print("│   │   │   ├── img001.jpg")
    print("│   │   │   └── img002.jpg")
    print("│   │   └── masks/")
    print("│   │       ├── img001.jpg")
    print("│   │       └── img002.jpg")
    print("│   └── ...")
    print("└── Testing/")

    print("\n" + "=" * 80)
    print("REQUISITOS IMPORTANTES")
    print("=" * 80)
    print("1. Las máscaras deben tener el MISMO NOMBRE BASE que las imágenes")
    print("2. Las máscaras deben ser imágenes BINARIAS:")
    print("   - Píxeles de fondo: 0 (negro)")
    print("   - Píxeles de tumor: 255 (blanco)")
    print("3. Formatos soportados: .jpg, .jpeg, .png")
    print("4. Las 4 clases de tumor deben estar en carpetas separadas:")
    print("   - glioma/")
    print("   - meningioma/")
    print("   - notumor/")
    print("   - pituitary/")
    print("=" * 80 + "\n")


def verify_mask_format(mask_path: str):
    """
    Verifica si una máscara tiene el formato correcto

    Args:
        mask_path: Ruta a la máscara

    Returns:
        bool: True si la máscara es válida
    """
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

    if mask is None:
        print(f"❌ Error leyendo máscara: {mask_path}")
        return False

    unique_values = np.unique(mask)

    print(f"\n📊 Análisis de máscara: {Path(mask_path).name}")
    print(f"  - Dimensiones: {mask.shape}")
    print(f"  - Valores únicos: {unique_values}")
    print(f"  - Rango: [{mask.min()}, {mask.max()}]")

    # Verificar si es binaria
    is_binary = len(unique_values) <= 2

    if is_binary:
        print(f"  ✓ Máscara binaria válida")

        # Calcular porcentaje de tumor
        if len(unique_values) == 2:
            tumor_pixels = np.sum(mask > 0)
            total_pixels = mask.size
            tumor_percent = (tumor_pixels / total_pixels) * 100
            print(f"  - Porcentaje de tumor: {tumor_percent:.2f}%")
    else:
        print(f"  ⚠ Advertencia: La máscara tiene más de 2 valores")
        print(f"    Se recomienda binarizar (0 = fondo, 255 = tumor)")

    return is_binary


def sample_dataset(data_dir: str, num_samples: int = 5):
    """
    Muestra ejemplos de imágenes y máscaras del dataset

    Args:
        data_dir: Directorio del dataset
        num_samples: Número de ejemplos a mostrar
    """
    import matplotlib.pyplot as plt

    data_dir = Path(data_dir)

    print("\n" + "=" * 80)
    print(f"MUESTREANDO {num_samples} EJEMPLOS DEL DATASET")
    print("=" * 80)

    from data_loader import BrainTumorDataLoader

    loader = BrainTumorDataLoader(str(data_dir))
    data_pairs = loader.scan_dataset('Training')

    if len(data_pairs) == 0:
        print("❌ No se encontraron datos para visualizar")
        return

    # Tomar muestras aleatorias
    import random
    samples = random.sample(data_pairs, min(num_samples, len(data_pairs)))

    fig, axes = plt.subplots(num_samples, 3, figsize=(12, 4 * num_samples))

    if num_samples == 1:
        axes = axes.reshape(1, -1)

    for idx, (img_path, mask_path) in enumerate(samples):
        # Cargar imagen y máscara
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        # Visualizar
        axes[idx, 0].imshow(img)
        axes[idx, 0].set_title(f'Imagen\n{Path(img_path).name}', fontsize=10)
        axes[idx, 0].axis('off')

        axes[idx, 1].imshow(mask, cmap='gray')
        axes[idx, 1].set_title(f'Máscara\n{Path(mask_path).name}', fontsize=10)
        axes[idx, 1].axis('off')

        axes[idx, 2].imshow(img)
        axes[idx, 2].imshow(mask, alpha=0.5, cmap='Reds')
        axes[idx, 2].set_title('Superposición', fontsize=10)
        axes[idx, 2].axis('off')

    plt.tight_layout()
    plt.savefig('dataset_samples.png', dpi=150, bbox_inches='tight')
    print("\n✓ Visualización guardada en: dataset_samples.png")
    plt.show()


def main():
    parser = argparse.ArgumentParser(
        description='Utilidad para verificar y preparar el dataset de tumores cerebrales'
    )

    parser.add_argument('data_dir', type=str, help='Directorio del dataset')
    parser.add_argument('--check', action='store_true',
                        help='Verificar estructura del dataset')
    parser.add_argument('--verify-mask', type=str, metavar='PATH',
                        help='Verificar formato de una máscara específica')
    parser.add_argument('--sample', action='store_true',
                        help='Visualizar ejemplos del dataset')
    parser.add_argument('--num-samples', type=int, default=5,
                        help='Número de ejemplos a visualizar (default: 5)')
    parser.add_argument('--help-structure', action='store_true',
                        help='Mostrar guía de estructuración del dataset')

    args = parser.parse_args()

    if args.help_structure:
        print_dataset_help()
        return

    if args.check:
        check_dataset_structure(args.data_dir)

    if args.verify_mask:
        verify_mask_format(args.verify_mask)

    if args.sample:
        sample_dataset(args.data_dir, args.num_samples)

    if not any([args.check, args.verify_mask, args.sample, args.help_structure]):
        # Por defecto, hacer verificación
        check_dataset_structure(args.data_dir)


if __name__ == "__main__":
    main()