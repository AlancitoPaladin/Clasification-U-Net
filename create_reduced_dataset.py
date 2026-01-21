"""
create_reduced_dataset.py - Crea un dataset reducido y balanceado con máscaras automáticas
"""

import argparse
import random
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


class AdvancedMaskGenerator:
    """
    Generador avanzado de máscaras con múltiples métodos

    Métodos disponibles:
    - 'kmeans': K-means clustering (MEJOR CALIDAD, más lento)
    - 'grabcut': GrabCut algorithm (MUY BUENA CALIDAD, lento)
    - 'watershed': Watershed segmentation (BUENA CALIDAD, velocidad media)
    - 'otsu': Otsu thresholding (RÁPIDO, calidad básica)
    - 'adaptive': Adaptive thresholding (RÁPIDO, bueno para contraste variable)
    """

    def __init__(self, method='kmeans'):
        """
        Args:
            method: Método de segmentación ('kmeans', 'grabcut', 'watershed', 'otsu', 'adaptive')
        """
        self.method = method

    def preprocess_image(self, img):
        """Preprocesamiento común para todos los métodos"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # CLAHE para mejorar contraste
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)

        # Reducción de ruido más agresiva
        denoised = cv2.fastNlMeansDenoising(enhanced, None, h=10, templateWindowSize=7, searchWindowSize=21)

        return denoised

    def segment_kmeans(self, img):
        """
        K-means clustering - MEJOR BALANCE CALIDAD/VELOCIDAD
        Agrupa píxeles en 3 clusters: fondo oscuro, tumor, fondo brillante
        """
        gray = self.preprocess_image(img)

        # Reshape para K-means
        pixels = gray.reshape((-1, 1))
        pixels = np.float32(pixels)

        # K-means con K=3 para mejor separación
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
        k = 3
        _, labels, centers = cv2.kmeans(pixels, k, None, criteria, 10, cv2.KMEANS_PP_CENTERS)

        # Convertir de vuelta a imagen
        labels = labels.reshape(gray.shape)
        centers = centers.flatten()

        # Identificar el cluster del tumor (generalmente el de intensidad media)
        sorted_indices = np.argsort(centers)
        middle_cluster = sorted_indices[1]  # Cluster medio

        # Crear máscara del tumor
        mask = (labels == middle_cluster).astype(np.uint8) * 255

        # Si el tumor está en el cluster más brillante (casos especiales)
        if np.sum(mask) < gray.size * 0.05:  # Menos del 5% de píxeles
            brightest_cluster = sorted_indices[2]
            mask = (labels == brightest_cluster).astype(np.uint8) * 255

        # Limpieza morfológica agresiva
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=3)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)

        return mask

    def segment_grabcut(self, img):
        """
        GrabCut - MEJOR CALIDAD (más lento)
        Segmentación interactiva que separa foreground/background
        """
        # Crear máscara inicial
        mask = np.zeros(img.shape[:2], np.uint8)

        # Definir ROI (región de interés) - asumimos tumor en el centro
        h, w = img.shape[:2]
        margin_h, margin_w = int(h * 0.15), int(w * 0.15)
        rect = (margin_w, margin_h, w - 2 * margin_w, h - 2 * margin_h)

        # Modelos de background y foreground
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)

        # Aplicar GrabCut con más iteraciones para mejor resultado
        cv2.grabCut(img, mask, rect, bgd_model, fgd_model, 7, cv2.GC_INIT_WITH_RECT)

        # Crear máscara binaria (0=fondo, 1=foreground)
        mask2 = np.where((mask == 2) | (mask == 0), 0, 1).astype('uint8')
        result_mask = mask2 * 255

        # Limpieza morfológica
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        result_mask = cv2.morphologyEx(result_mask, cv2.MORPH_CLOSE, kernel, iterations=3)
        result_mask = cv2.morphologyEx(result_mask, cv2.MORPH_OPEN, kernel, iterations=2)

        return result_mask

    def segment_watershed(self, img):
        """
        Watershed - BUENA CALIDAD, velocidad media
        Basado en gradientes morfológicos
        """
        gray = self.preprocess_image(img)

        # Aplicar Otsu para obtener máscara inicial
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Operaciones morfológicas para obtener sure background
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        sure_bg = cv2.dilate(thresh, kernel, iterations=3)

        # Distance transform para obtener sure foreground
        dist_transform = cv2.distanceTransform(thresh, cv2.DIST_L2, 5)
        _, sure_fg = cv2.threshold(dist_transform, 0.5 * dist_transform.max(), 255, 0)
        sure_fg = np.uint8(sure_fg)

        # Unknown region
        unknown = cv2.subtract(sure_bg, sure_fg)

        # Marker labeling
        _, markers = cv2.connectedComponents(sure_fg)
        markers = markers + 1
        markers[unknown == 255] = 0

        # Aplicar watershed
        img_color = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        markers = cv2.watershed(img_color, markers)

        # Crear máscara final
        mask = np.zeros_like(gray)
        mask[markers > 1] = 255  # Marcar como tumor todas las regiones excepto fondo

        # Limpieza morfológica
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

        return mask

    def segment_otsu(self, img):
        """Otsu thresholding - RÁPIDO, calidad básica"""
        gray = self.preprocess_image(img)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Limpieza morfológica
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

        return mask

    def segment_adaptive(self, img):
        """Adaptive thresholding - RÁPIDO, bueno para contraste variable"""
        gray = self.preprocess_image(img)

        # Adaptive thresholding con ventana grande
        mask = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 21, 5
        )

        # Limpieza morfológica
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

        return mask

    def post_process_mask(self, mask):
        """
        Post-procesamiento común para todas las máscaras
        - Invertir si es necesario
        - Mantener solo el componente más grande
        - Rellenar huecos
        """
        # Invertir si la máscara está mayormente blanca
        if np.mean(mask) > 200:
            mask = cv2.bitwise_not(mask)

        # Encontrar contornos
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if len(contours) == 0:
            return mask

        # Mantener solo los componentes grandes (área > 5% de la imagen)
        min_area = mask.size * 0.05
        large_contours = [c for c in contours if cv2.contourArea(c) > min_area]

        if len(large_contours) == 0:
            # Si no hay contornos grandes, mantener el más grande
            large_contours = [max(contours, key=cv2.contourArea)]

        # Crear máscara refinada
        refined_mask = np.zeros_like(mask)
        cv2.drawContours(refined_mask, large_contours, -1, 255, -1)

        # Rellenar huecos pequeños
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        refined_mask = cv2.morphologyEx(refined_mask, cv2.MORPH_CLOSE, kernel, iterations=2)

        # Suavizar bordes
        refined_mask = cv2.GaussianBlur(refined_mask, (3, 3), 0)
        _, refined_mask = cv2.threshold(refined_mask, 127, 255, cv2.THRESH_BINARY)

        return refined_mask

    def generate_mask(self, img):
        """
        Genera máscara usando el método especificado

        Args:
            img: Imagen BGR

        Returns:
            Máscara binaria optimizada
        """
        # Seleccionar método de segmentación
        if self.method == 'kmeans':
            mask = self.segment_kmeans(img)
        elif self.method == 'grabcut':
            mask = self.segment_grabcut(img)
        elif self.method == 'watershed':
            mask = self.segment_watershed(img)
        elif self.method == 'otsu':
            mask = self.segment_otsu(img)
        elif self.method == 'adaptive':
            mask = self.segment_adaptive(img)
        else:
            raise ValueError(f"Método desconocido: {self.method}")

        # Post-procesamiento común
        mask = self.post_process_mask(mask)

        return mask


def create_reduced_dataset(source_dir, output_dir, train_per_class=300, test_per_class=21,
                           img_size=(256, 256), method='kmeans', seed=42):
    """
    Crea un dataset reducido y balanceado con máscaras automáticas

    Args:
        source_dir: Directorio del dataset original
        output_dir: Directorio de salida
        train_per_class: Imágenes por clase en entrenamiento
        test_per_class: Imágenes por clase en prueba
        img_size: Tamaño de redimensionamiento
        method: Método de segmentación ('kmeans', 'grabcut', 'watershed', 'otsu', 'adaptive')
        seed: Semilla para reproducibilidad
    """
    random.seed(seed)
    np.random.seed(seed)

    source_dir = Path(source_dir)
    output_dir = Path(output_dir)

    print("\n" + "=" * 80)
    print("CREACIÓN DE DATASET REDUCIDO CON MÁSCARAS AVANZADAS")
    print("=" * 80)
    print(f"Dataset origen: {source_dir}")
    print(f"Dataset destino: {output_dir}")
    print(f"Imágenes por clase (entrenamiento): {train_per_class}")
    print(f"Imágenes por clase (prueba): {test_per_class}")
    print(f"Tamaño de imágenes: {img_size}")
    print(f"Método de segmentación: {method.upper()}")
    print("=" * 80)

    # Información sobre los métodos
    method_info = {
        'kmeans': '🎯 K-means (RECOMENDADO): Mejor balance calidad/velocidad',
        'grabcut': '⭐ GrabCut: Mejor calidad, más lento (~2x)',
        'watershed': '💧 Watershed: Buena calidad, velocidad media',
        'otsu': '⚡ Otsu: Más rápido, calidad básica',
        'adaptive': '🔄 Adaptive: Rápido, bueno para contraste variable'
    }
    print(f"\n{method_info.get(method, 'Método desconocido')}\n")

    # Crear generador de máscaras
    mask_gen = AdvancedMaskGenerator(method=method)

    classes = ['glioma', 'meningioma', 'notumor', 'pituitary']

    stats = {
        'total_processed': 0,
        'total_train': 0,
        'total_test': 0,
        'by_class': {}
    }

    for tumor_class in classes:
        print(f"\n{'─' * 80}")
        print(f"📁 Procesando clase: {tumor_class}")
        print(f"{'─' * 80}")

        # Buscar imágenes en Training del dataset original
        train_source = source_dir / 'Training' / tumor_class

        if not train_source.exists():
            print(f"⚠ No se encontró: {train_source}")
            continue

        # Obtener todas las imágenes disponibles
        img_extensions = ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']
        all_images = []
        for ext in img_extensions:
            all_images.extend(train_source.glob(ext))

        all_images = [img for img in all_images if '_mask' not in img.stem.lower()]
        all_images = sorted(list(set(all_images)))

        print(f"  Imágenes disponibles: {len(all_images)}")

        if len(all_images) < (train_per_class + test_per_class):
            print(
                f"  ⚠ ADVERTENCIA: Solo hay {len(all_images)} imágenes, pero se necesitan {train_per_class + test_per_class}")
            total_needed = train_per_class + test_per_class
            train_per_class_adjusted = int(len(all_images) * 0.93)  # 93% para train
            test_per_class_adjusted = len(all_images) - train_per_class_adjusted
            print(f"  Ajustando: {train_per_class_adjusted} train, {test_per_class_adjusted} test")
        else:
            train_per_class_adjusted = train_per_class
            test_per_class_adjusted = test_per_class

        # Mezclar y seleccionar aleatoriamente
        random.shuffle(all_images)

        train_images = all_images[:train_per_class_adjusted]
        test_images = all_images[train_per_class_adjusted:train_per_class_adjusted + test_per_class_adjusted]

        print(f"  Seleccionadas: {len(train_images)} train, {len(test_images)} test")

        stats['by_class'][tumor_class] = {
            'train': len(train_images),
            'test': len(test_images)
        }

        # Procesar imágenes de entrenamiento
        train_output_dir = output_dir / 'Training' / tumor_class
        train_output_dir.mkdir(parents=True, exist_ok=True)

        print(f"  Generando máscaras de entrenamiento...")
        for idx, img_path in enumerate(tqdm(train_images, desc="  Training")):
            try:
                # Leer y redimensionar imagen
                img = cv2.imread(str(img_path))
                if img is None:
                    continue

                img_resized = cv2.resize(img, img_size)

                # Generar máscara
                mask = mask_gen.generate_mask(img_resized)

                # Guardar imagen
                img_name = f"{tumor_class}_train_{idx:04d}.jpg"
                mask_name = f"{tumor_class}_train_{idx:04d}_mask.jpg"

                cv2.imwrite(str(train_output_dir / img_name), img_resized)
                cv2.imwrite(str(train_output_dir / mask_name), mask)

                stats['total_processed'] += 1
                stats['total_train'] += 1

            except Exception as e:
                print(f"    Error procesando {img_path.name}: {e}")

        # Procesar imágenes de prueba
        test_output_dir = output_dir / 'Testing' / tumor_class
        test_output_dir.mkdir(parents=True, exist_ok=True)

        print(f"  Generando máscaras de prueba...")
        for idx, img_path in enumerate(tqdm(test_images, desc="  Testing ")):
            try:
                # Leer y redimensionar imagen
                img = cv2.imread(str(img_path))
                if img is None:
                    continue

                img_resized = cv2.resize(img, img_size)

                # Generar máscara
                mask = mask_gen.generate_mask(img_resized)

                # Guardar imagen
                img_name = f"{tumor_class}_test_{idx:04d}.jpg"
                mask_name = f"{tumor_class}_test_{idx:04d}_mask.jpg"

                cv2.imwrite(str(test_output_dir / img_name), img_resized)
                cv2.imwrite(str(test_output_dir / mask_name), mask)

                stats['total_processed'] += 1
                stats['total_test'] += 1

            except Exception as e:
                print(f"    Error procesando {img_path.name}: {e}")

    # Resumen final
    print("\n" + "=" * 80)
    print("RESUMEN DEL DATASET CREADO")
    print("=" * 80)

    print("\n📊 Por clase:")
    print(f"{'Clase':<15} {'Training':<12} {'Testing':<12} {'Total':<12}")
    print("─" * 60)

    for tumor_class in classes:
        if tumor_class in stats['by_class']:
            train = stats['by_class'][tumor_class]['train']
            test = stats['by_class'][tumor_class]['test']
            total = train + test
            print(f"{tumor_class:<15} {train:<12} {test:<12} {total:<12}")

    print("─" * 60)
    print(f"{'TOTAL':<15} {stats['total_train']:<12} {stats['total_test']:<12} {stats['total_processed']:<12}")

    print("\n" + "=" * 80)
    print("✓ DATASET CREADO EXITOSAMENTE")
    print("=" * 80)
    print(f"\n📁 Ubicación: {output_dir}")
    print(f"\n📊 Estadísticas:")
    print(f"   - Total de imágenes procesadas: {stats['total_processed']}")
    print(f"   - Pares entrenamiento: {stats['total_train']}")
    print(f"   - Pares prueba: {stats['total_test']}")

    print("\n💡 Siguiente paso:")
    print(f"   python train.py --data_dir {output_dir} --batch_size 8 --epochs 50")
    print("=" * 80 + "\n")

    return stats


def visualize_samples(dataset_dir, num_samples=5):
    """
    Visualiza muestras del dataset creado

    Args:
        dataset_dir: Directorio del dataset
        num_samples: Número de muestras a visualizar
    """
    import matplotlib.pyplot as plt

    dataset_dir = Path(dataset_dir)
    classes = ['glioma', 'meningioma', 'notumor', 'pituitary']

    print(f"\n📸 Visualizando {num_samples} muestras de cada clase...")

    fig, axes = plt.subplots(len(classes), num_samples * 3, figsize=(num_samples * 4, len(classes) * 3))

    for class_idx, tumor_class in enumerate(classes):
        class_dir = dataset_dir / 'Training' / tumor_class

        # Obtener imágenes
        img_files = [f for f in class_dir.glob('*.jpg') if '_mask' not in f.name]
        img_files = sorted(img_files)[:num_samples]

        for sample_idx, img_path in enumerate(img_files):
            # Cargar imagen y máscara
            img = cv2.imread(str(img_path))
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            mask_path = img_path.parent / (img_path.stem + '_mask.jpg')
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

            # Visualizar
            col_idx = sample_idx * 3

            # Imagen original
            axes[class_idx, col_idx].imshow(img_rgb)
            if sample_idx == 0:
                axes[class_idx, col_idx].set_ylabel(tumor_class, fontsize=12, fontweight='bold')
            axes[class_idx, col_idx].axis('off')
            if class_idx == 0:
                axes[class_idx, col_idx].set_title('Original', fontsize=10)

            # Máscara
            axes[class_idx, col_idx + 1].imshow(mask, cmap='gray')
            axes[class_idx, col_idx + 1].axis('off')
            if class_idx == 0:
                axes[class_idx, col_idx + 1].set_title('Máscara', fontsize=10)

            # Superposición
            overlay = img_rgb.copy()
            overlay[mask > 127] = [255, 0, 0]
            blended = cv2.addWeighted(img_rgb, 0.7, overlay, 0.3, 0)
            axes[class_idx, col_idx + 2].imshow(blended)
            axes[class_idx, col_idx + 2].axis('off')
            if class_idx == 0:
                axes[class_idx, col_idx + 2].set_title('Overlay', fontsize=10)

    plt.tight_layout()
    output_path = 'dataset_samples_preview.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✓ Visualización guardada en: {output_path}")
    plt.show()


def main():
    parser = argparse.ArgumentParser(
        description='Crea un dataset reducido y balanceado con máscaras automáticas'
    )

    parser.add_argument('source_dir', type=str,
                        help='Directorio del dataset original')
    parser.add_argument('--output_dir', type=str, default='dataset_reduced',
                        help='Directorio de salida (default: dataset_reduced)')
    parser.add_argument('--train_per_class', type=int, default=300,
                        help='Imágenes por clase en entrenamiento (default: 300)')
    parser.add_argument('--test_per_class', type=int, default=21,
                        help='Imágenes por clase en prueba (default: 21)')
    parser.add_argument('--img_size', type=int, default=256,
                        help='Tamaño de imagen (default: 256)')
    parser.add_argument('--method', type=str, default='kmeans',
                        choices=['kmeans', 'grabcut', 'watershed', 'otsu', 'adaptive'],
                        help='Método de segmentación (default: kmeans)')
    parser.add_argument('--visualize', action='store_true',
                        help='Visualizar muestras del dataset creado')
    parser.add_argument('--seed', type=int, default=42,
                        help='Semilla aleatoria (default: 42)')

    args = parser.parse_args()

    # Crear dataset
    stats = create_reduced_dataset(
        source_dir=args.source_dir,
        output_dir=args.output_dir,
        train_per_class=args.train_per_class,
        test_per_class=args.test_per_class,
        img_size=(args.img_size, args.img_size),
        method=args.method,
        seed=args.seed
    )

    # Visualizar si se solicita
    if args.visualize:
        visualize_samples(args.output_dir, num_samples=3)


if __name__ == "__main__":
    main()
