"""
generate_masks.py - Generador automático de máscaras para segmentación
"""

import os
import cv2
import numpy as np
from pathlib import Path
import argparse
from tqdm import tqdm


class MaskGenerator:
    """
    Genera máscaras de segmentación a partir de imágenes de tumores cerebrales
    usando técnicas de procesamiento de imágenes
    """

    def __init__(self, method='otsu'):
        """
        Args:
            method: Método de segmentación ('otsu', 'adaptive', 'kmeans', 'grabcut')
        """
        self.method = method

    def preprocess_image(self, img):
        """Preprocesa la imagen para mejor segmentación"""
        # Convertir a escala de grises
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Aplicar CLAHE para mejorar contraste
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)

        # Reducir ruido
        denoised = cv2.fastNlMeansDenoising(enhanced, None, h=10)

        return denoised

    def segment_otsu(self, img):
        """Segmentación usando Otsu thresholding"""
        gray = self.preprocess_image(img)

        # Aplicar desenfoque gaussiano
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # Otsu thresholding
        _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Operaciones morfológicas para limpiar
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

        return mask

    def segment_adaptive(self, img):
        """Segmentación usando adaptive thresholding"""
        gray = self.preprocess_image(img)

        # Adaptive thresholding
        mask = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 11, 2
        )

        # Invertir si es necesario
        if np.mean(mask) > 127:
            mask = cv2.bitwise_not(mask)

        # Limpieza morfológica
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

        return mask

    def segment_kmeans(self, img):
        """Segmentación usando K-means clustering"""
        gray = self.preprocess_image(img)

        # Reshape para K-means
        pixels = gray.reshape((-1, 1))
        pixels = np.float32(pixels)

        # K-means con K=2 (tumor y fondo)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
        k = 2
        _, labels, centers = cv2.kmeans(pixels, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)

        # Convertir de vuelta a imagen
        labels = labels.reshape(gray.shape)

        # El tumor suele ser más brillante, así que tomamos el cluster con mayor intensidad
        tumor_label = 1 if centers[1] > centers[0] else 0
        mask = (labels == tumor_label).astype(np.uint8) * 255

        # Limpieza morfológica
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=3)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)

        return mask

    def segment_grabcut(self, img):
        """Segmentación usando GrabCut (más preciso pero más lento)"""
        # Crear máscara inicial
        mask = np.zeros(img.shape[:2], np.uint8)

        # Definir rectángulo que probablemente contiene el tumor (centro de la imagen)
        h, w = img.shape[:2]
        rect = (int(w * 0.1), int(h * 0.1), int(w * 0.8), int(h * 0.8))

        # Modelos de fondo y primer plano
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)

        # Aplicar GrabCut
        cv2.grabCut(img, mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)

        # Crear máscara binaria
        mask2 = np.where((mask == 2) | (mask == 0), 0, 1).astype('uint8')
        result_mask = mask2 * 255

        # Limpieza morfológica
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        result_mask = cv2.morphologyEx(result_mask, cv2.MORPH_CLOSE, kernel, iterations=2)

        return result_mask

    def generate_mask(self, img):
        """
        Genera máscara usando el método especificado

        Args:
            img: Imagen BGR

        Returns:
            Máscara binaria
        """
        if self.method == 'otsu':
            return self.segment_otsu(img)
        elif self.method == 'adaptive':
            return self.segment_adaptive(img)
        elif self.method == 'kmeans':
            return self.segment_kmeans(img)
        elif self.method == 'grabcut':
            return self.segment_grabcut(img)
        else:
            raise ValueError(f"Método desconocido: {self.method}")

    def refine_mask(self, mask, min_area=500):
        """
        Refina la máscara eliminando componentes pequeños

        Args:
            mask: Máscara binaria
            min_area: Área mínima de componentes a mantener

        Returns:
            Máscara refinada
        """
        # Encontrar contornos
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Crear máscara limpia
        refined_mask = np.zeros_like(mask)

        if len(contours) > 0:
            # Mantener solo los contornos grandes
            for contour in contours:
                area = cv2.contourArea(contour)
                if area > min_area:
                    cv2.drawContours(refined_mask, [contour], -1, 255, -1)

        return refined_mask


def process_dataset(data_dir, output_dir, method='otsu', visualize=False):
    """
    Procesa todo el dataset generando máscaras

    Args:
        data_dir: Directorio del dataset original
        output_dir: Directorio para guardar dataset con máscaras
        method: Método de segmentación
        visualize: Si mostrar visualizaciones
    """
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)

    print("\n" + "=" * 80)
    print("GENERACIÓN AUTOMÁTICA DE MÁSCARAS")
    print("=" * 80)
    print(f"Método: {method}")
    print(f"Dataset origen: {data_dir}")
    print(f"Dataset destino: {output_dir}")

    generator = MaskGenerator(method=method)

    subsets = ['Training', 'Testing']
    classes = ['glioma', 'meningioma', 'notumor', 'pituitary']

    total_processed = 0

    for subset in subsets:
        subset_dir = data_dir / subset

        if not subset_dir.exists():
            print(f"\n⚠ {subset} no existe, saltando...")
            continue

        print(f"\n{'─' * 80}")
        print(f"📁 Procesando {subset}")
        print(f"{'─' * 80}")

        for tumor_class in classes:
            class_dir = subset_dir / tumor_class

            if not class_dir.exists():
                continue

            # Buscar imágenes
            img_extensions = ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']
            img_files = []
            for ext in img_extensions:
                img_files.extend(class_dir.glob(ext))

            img_files = sorted(list(set(img_files)))

            if len(img_files) == 0:
                continue

            print(f"\n  {tumor_class}: {len(img_files)} imágenes")

            # Crear directorio de salida
            output_class_dir = output_dir / subset / tumor_class
            output_class_dir.mkdir(parents=True, exist_ok=True)

            # Procesar cada imagen
            for img_path in tqdm(img_files, desc=f"  Generando máscaras"):
                # Leer imagen
                img = cv2.imread(str(img_path))

                if img is None:
                    print(f"    ⚠ Error leyendo: {img_path.name}")
                    continue

                # Generar máscara
                try:
                    mask = generator.generate_mask(img)
                    mask = generator.refine_mask(mask)

                    # Guardar imagen original
                    output_img_path = output_class_dir / img_path.name
                    cv2.imwrite(str(output_img_path), img)

                    # Guardar máscara
                    mask_name = img_path.stem + '_mask' + img_path.suffix
                    output_mask_path = output_class_dir / mask_name
                    cv2.imwrite(str(output_mask_path), mask)

                    total_processed += 1

                    # Visualización opcional
                    if visualize and total_processed <= 5:
                        import matplotlib.pyplot as plt

                        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
                        axes[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                        axes[0].set_title('Original')
                        axes[0].axis('off')

                        axes[1].imshow(mask, cmap='gray')
                        axes[1].set_title('Máscara Generada')
                        axes[1].axis('off')

                        overlay = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).copy()
                        overlay[mask > 0] = [255, 0, 0]
                        axes[2].imshow(cv2.addWeighted(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), 0.7, overlay, 0.3, 0))
                        axes[2].set_title('Superposición')
                        axes[2].axis('off')

                        plt.tight_layout()
                        plt.savefig(f'mask_example_{total_processed}.png')
                        plt.close()

                except Exception as e:
                    print(f"    ❌ Error procesando {img_path.name}: {e}")

    print(f"\n{'═' * 80}")
    print(f"✓ PROCESO COMPLETADO")
    print(f"{'═' * 80}")
    print(f"Total de imágenes procesadas: {total_processed}")
    print(f"Dataset con máscaras guardado en: {output_dir}")
    print(f"{'═' * 80}\n")


def main():
    parser = argparse.ArgumentParser(
        description='Genera máscaras de segmentación automáticamente'
    )

    parser.add_argument('data_dir', type=str,
                        help='Directorio del dataset original (sin máscaras)')
    parser.add_argument('--output_dir', type=str, default='dataset_with_masks',
                        help='Directorio de salida para dataset con máscaras')
    parser.add_argument('--method', type=str, default='otsu',
                        choices=['otsu', 'adaptive', 'kmeans', 'grabcut'],
                        help='Método de segmentación (default: otsu)')
    parser.add_argument('--visualize', action='store_true',
                        help='Guardar visualizaciones de las primeras 5 máscaras')

    args = parser.parse_args()

    print("\n⚠ IMPORTANTE: Las máscaras generadas automáticamente son aproximaciones")
    print("   Para mejores resultados, se recomienda anotación manual o supervisada\n")

    response = input("¿Deseas continuar? (s/n): ")
    if response.lower() != 's':
        print("Operación cancelada")
        return

    process_dataset(args.data_dir, args.output_dir, args.method, args.visualize)

    print("\n💡 Siguiente paso:")
    print(f"   python train.py --data_dir {args.output_dir}")


if __name__ == "__main__":
    main()