"""
predict.py - Funciones para inferencia y visualización de resultados
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import cv2
import tensorflow as tf
from pathlib import Path
from typing import List, Tuple, Optional

from metrics import dice_coefficient, bce_dice_loss, get_metrics


class BrainTumorPredictor:
    """
    Clase para realizar predicciones con el modelo entrenado
    """

    def __init__(self, model_path: str, img_size: Tuple[int, int] = (256, 256)):
        """
        Inicializa el predictor

        Args:
            model_path: Ruta al modelo guardado (.h5)
            img_size: Tamaño de las imágenes de entrada
        """
        self.img_size = img_size
        self.model = self.load_model(model_path)
        print(f"✓ Modelo cargado desde: {model_path}")

    def load_model(self, model_path: str):
        """
        Carga el modelo con dependencias personalizadas

        Args:
            model_path: Ruta al modelo

        Returns:
            Modelo de Keras cargado
        """
        custom_objects = {
            'bce_dice_loss': bce_dice_loss,
            'dice_coefficient': dice_coefficient,
        }

        # Agregar otras métricas
        for metric in get_metrics():
            custom_objects[metric.__name__] = metric

        model = tf.keras.models.load_model(model_path, custom_objects=custom_objects)
        return model

    def preprocess_image(self, img_path: str) -> np.ndarray:
        """
        Preprocesa una imagen para predicción

        Args:
            img_path: Ruta de la imagen

        Returns:
            Imagen preprocesada
        """
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, self.img_size)
        img = img.astype(np.float32) / 255.0

        return img

    def predict(self, img: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """
        Realiza predicción sobre una imagen

        Args:
            img: Imagen preprocesada
            threshold: Umbral para binarización

        Returns:
            Máscara predicha (binaria)
        """
        # Expandir dimensiones para batch
        img_batch = np.expand_dims(img, axis=0)

        # Predicción
        pred_mask = self.model.predict(img_batch, verbose=0)[0]

        # Binarizar
        pred_mask = (pred_mask > threshold).astype(np.uint8)

        return pred_mask

    def predict_from_path(self, img_path: str, threshold: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
        """
        Realiza predicción desde una ruta de imagen

        Args:
            img_path: Ruta de la imagen
            threshold: Umbral para binarización

        Returns:
            Tuple (imagen original, máscara predicha)
        """
        img = self.preprocess_image(img_path)
        pred_mask = self.predict(img, threshold)

        return img, pred_mask

    def visualize_prediction(self, img: np.ndarray, pred_mask: np.ndarray,
                             gt_mask: Optional[np.ndarray] = None,
                             save_path: Optional[str] = None):
        """
        Visualiza la predicción

        Args:
            img: Imagen original
            pred_mask: Máscara predicha
            gt_mask: Máscara ground truth (opcional)
            save_path: Ruta para guardar la visualización (opcional)
        """
        if gt_mask is not None:
            fig, axes = plt.subplots(1, 4, figsize=(16, 4))

            # Imagen original
            axes[0].imshow(img)
            axes[0].set_title('Imagen Original', fontsize=12, fontweight='bold')
            axes[0].axis('off')

            # Ground truth
            axes[1].imshow(img)
            axes[1].imshow(gt_mask.squeeze(), alpha=0.5, cmap='Reds')
            axes[1].set_title('Ground Truth', fontsize=12, fontweight='bold')
            axes[1].axis('off')

            # Predicción
            axes[2].imshow(img)
            axes[2].imshow(pred_mask.squeeze(), alpha=0.5, cmap='Greens')
            axes[2].set_title('Predicción', fontsize=12, fontweight='bold')
            axes[2].axis('off')

            # Superposición
            overlay = img.copy()
            overlay[pred_mask.squeeze() > 0] = [0, 1, 0]  # Verde para predicción
            if gt_mask is not None:
                overlay[gt_mask.squeeze() > 0] = [1, 0, 0]  # Rojo para GT

            axes[3].imshow(overlay)
            axes[3].set_title('Superposición', fontsize=12, fontweight='bold')
            axes[3].axis('off')

        else:
            fig, axes = plt.subplots(1, 3, figsize=(12, 4))

            # Imagen original
            axes[0].imshow(img)
            axes[0].set_title('Imagen Original', fontsize=12, fontweight='bold')
            axes[0].axis('off')

            # Predicción
            axes[1].imshow(pred_mask.squeeze(), cmap='gray')
            axes[1].set_title('Máscara Predicha', fontsize=12, fontweight='bold')
            axes[1].axis('off')

            # Overlay
            axes[2].imshow(img)
            axes[2].imshow(pred_mask.squeeze(), alpha=0.5, cmap='Greens')
            axes[2].set_title('Superposición', fontsize=12, fontweight='bold')
            axes[2].axis('off')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Visualización guardada en: {save_path}")

        plt.show()

    def batch_predict(self, image_paths: List[str], output_dir: str, threshold: float = 0.5):
        """
        Realiza predicciones en lote

        Args:
            image_paths: Lista de rutas de imágenes
            output_dir: Directorio para guardar resultados
            threshold: Umbral para binarización
        """
        os.makedirs(output_dir, exist_ok=True)

        print(f"\nRealizando predicciones en {len(image_paths)} imágenes...")

        for i, img_path in enumerate(image_paths):
            print(f"[{i + 1}/{len(image_paths)}] Procesando: {os.path.basename(img_path)}")

            img, pred_mask = self.predict_from_path(img_path, threshold)

            # Guardar visualización
            save_path = os.path.join(output_dir, f'prediction_{i:04d}.png')
            self.visualize_prediction(img, pred_mask, save_path=save_path)
            plt.close()

        print(f"\n✓ Predicciones completadas. Resultados en: {output_dir}")


def evaluate_model(model_path: str, test_dataset, output_dir: str):
    """
    Evalúa el modelo en el dataset de prueba

    Args:
        model_path: Ruta al modelo
        test_dataset: Dataset de prueba
        output_dir: Directorio para guardar resultados
    """
    print("\n" + "=" * 80)
    print("EVALUACIÓN DEL MODELO")
    print("=" * 80)

    predictor = BrainTumorPredictor(model_path)

    # Evaluar en el dataset
    print("\nCalculando métricas...")
    results = predictor.model.evaluate(test_dataset, verbose=1)

    # Guardar resultados
    os.makedirs(output_dir, exist_ok=True)

    metrics_names = predictor.model.metrics_names
    results_dict = dict(zip(metrics_names, results))

    print("\n" + "-" * 80)
    print("RESULTADOS DE EVALUACIÓN")
    print("-" * 80)

    for metric, value in results_dict.items():
        print(f"{metric:.<30} {value:.4f}")

    # Guardar en archivo
    results_path = os.path.join(output_dir, 'evaluation_results.txt')
    with open(results_path, 'w') as f:
        f.write("RESULTADOS DE EVALUACIÓN\n")
        f.write("=" * 80 + "\n\n")
        for metric, value in results_dict.items():
            f.write(f"{metric:.<30} {value:.4f}\n")

    print(f"\n✓ Resultados guardados en: {results_path}")

    return results_dict


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Realizar predicciones con U-Net')
    parser.add_argument('--model_path', type=str, required=True,
                        help='Ruta al modelo guardado (.h5)')
    parser.add_argument('--image_path', type=str,
                        help='Ruta a una imagen individual')
    parser.add_argument('--images_dir', type=str,
                        help='Directorio con múltiples imágenes')
    parser.add_argument('--output_dir', type=str, default='predictions',
                        help='Directorio de salida')
    parser.add_argument('--threshold', type=float, default=0.5,
                        help='Umbral de binarización')

    args = parser.parse_args()

    predictor = BrainTumorPredictor(args.model_path)

    if args.image_path:
        # Predicción individual
        img, pred_mask = predictor.predict_from_path(args.image_path, args.threshold)
        predictor.visualize_prediction(img, pred_mask)

    elif args.images_dir:
        # Predicción en lote
        image_paths = list(Path(args.images_dir).glob('*.jpg')) + \
                      list(Path(args.images_dir).glob('*.png'))
        predictor.batch_predict(image_paths, args.output_dir, args.threshold)

    else:
        print("Error: Debe proporcionar --image_path o --images_dir")