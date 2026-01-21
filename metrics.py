"""
metrics.py - Implementación de métricas y funciones de pérdida personalizadas
"""

import tensorflow as tf
from tensorflow.keras import backend as K


def dice_coefficient(y_true, y_pred, smooth=1e-6):
    """
    Calcula el Coeficiente Dice (F1-Score para segmentación)

    Args:
        y_true: Ground truth masks (batch_size, height, width, 1)
        y_pred: Predicted masks (batch_size, height, width, 1)
        smooth: Factor de suavizado para evitar división por cero

    Returns:
        Coeficiente Dice (valor entre 0 y 1, más alto es mejor)
    """
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)

    intersection = K.sum(y_true_f * y_pred_f)
    union = K.sum(y_true_f) + K.sum(y_pred_f)

    dice = (2. * intersection + smooth) / (union + smooth)

    return dice


def dice_loss(y_true, y_pred, smooth=1e-6):
    """
    Calcula la Dice Loss (1 - Dice Coefficient)

    Args:
        y_true: Ground truth masks
        y_pred: Predicted masks
        smooth: Factor de suavizado

    Returns:
        Dice Loss (valor entre 0 y 1, más bajo es mejor)
    """
    return 1 - dice_coefficient(y_true, y_pred, smooth)


def bce_dice_loss(y_true, y_pred, bce_weight=0.5, dice_weight=0.5):
    """
    Combinación de Binary Cross-Entropy y Dice Loss

    Esta combinación es efectiva para segmentación con clases desbalanceadas:
    - BCE: Penaliza errores a nivel de píxel
    - Dice: Penaliza errores a nivel de región/objeto

    Args:
        y_true: Ground truth masks
        y_pred: Predicted masks
        bce_weight: Peso para BCE (default: 0.5)
        dice_weight: Peso para Dice Loss (default: 0.5)

    Returns:
        Loss combinada ponderada
    """
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    bce = K.mean(bce)

    dice = dice_loss(y_true, y_pred)

    combined_loss = bce_weight * bce + dice_weight * dice

    return combined_loss


def iou_score(y_true, y_pred, smooth=1e-6):
    """
    Calcula el IoU (Intersection over Union) o Jaccard Index

    Args:
        y_true: Ground truth masks
        y_pred: Predicted masks
        smooth: Factor de suavizado

    Returns:
        IoU score (valor entre 0 y 1)
    """
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)

    intersection = K.sum(y_true_f * y_pred_f)
    union = K.sum(y_true_f) + K.sum(y_pred_f) - intersection

    iou = (intersection + smooth) / (union + smooth)

    return iou


def precision_score(y_true, y_pred, smooth=1e-6):
    """
    Calcula la precisión para segmentación

    Args:
        y_true: Ground truth masks
        y_pred: Predicted masks
        smooth: Factor de suavizado

    Returns:
        Precision score
    """
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)

    true_positives = K.sum(y_true_f * y_pred_f)
    predicted_positives = K.sum(y_pred_f)

    precision = (true_positives + smooth) / (predicted_positives + smooth)

    return precision


def recall_score(y_true, y_pred, smooth=1e-6):
    """
    Calcula el recall (sensibilidad) para segmentación

    Args:
        y_true: Ground truth masks
        y_pred: Predicted masks
        smooth: Factor de suavizado

    Returns:
        Recall score
    """
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)

    true_positives = K.sum(y_true_f * y_pred_f)
    actual_positives = K.sum(y_true_f)

    recall = (true_positives + smooth) / (actual_positives + smooth)

    return recall


def get_metrics():
    """
    Retorna la lista de métricas personalizadas para el modelo

    Returns:
        Lista de funciones de métricas
    """
    return [
        dice_coefficient,
        iou_score,
        precision_score,
        recall_score
    ]


if __name__ == "__main__":
    # Prueba de las métricas
    import numpy as np

    y_true = tf.constant(np.random.randint(0, 2, (4, 256, 256, 1)), dtype=tf.float32)
    y_pred = tf.constant(np.random.random((4, 256, 256, 1)), dtype=tf.float32)

    print("Prueba de métricas:")
    print(f"Dice Coefficient: {dice_coefficient(y_true, y_pred).numpy():.4f}")
    print(f"Dice Loss: {dice_loss(y_true, y_pred).numpy():.4f}")
    print(f"BCE + Dice Loss: {bce_dice_loss(y_true, y_pred).numpy():.4f}")
    print(f"IoU Score: {iou_score(y_true, y_pred).numpy():.4f}")
    print(f"Precision: {precision_score(y_true, y_pred).numpy():.4f}")
    print(f"Recall: {recall_score(y_true, y_pred).numpy():.4f}")