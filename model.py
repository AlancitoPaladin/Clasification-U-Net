"""
model.py - Definición de la arquitectura U-Net para segmentación semántica
"""

import tensorflow as tf
from tensorflow.keras import layers, models


def conv_block(inputs, filters, batch_norm=True):
    """
    Bloque de convolución con dos capas Conv2D + BatchNormalization + ReLU

    Args:
        inputs: Tensor de entrada
        filters: Número de filtros de la convolución
        batch_norm: Si aplicar Batch Normalization

    Returns:
        Tensor de salida del bloque
    """
    x = layers.Conv2D(filters, (3, 3), padding='same', kernel_initializer='he_normal')(inputs)
    if batch_norm:
        x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)

    x = layers.Conv2D(filters, (3, 3), padding='same', kernel_initializer='he_normal')(x)
    if batch_norm:
        x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)

    return x


def encoder_block(inputs, filters, batch_norm=True):
    """
    Bloque del encoder: Conv Block + MaxPooling

    Args:
        inputs: Tensor de entrada
        filters: Número de filtros
        batch_norm: Si aplicar Batch Normalization

    Returns:
        Tuple (skip_connection, pooled_output)
    """
    skip = conv_block(inputs, filters, batch_norm)
    pool = layers.MaxPooling2D((2, 2))(skip)
    return skip, pool


def decoder_block(inputs, skip_connection, filters, batch_norm=True):
    """
    Bloque del decoder: UpSampling + Concatenación + Conv Block

    Args:
        inputs: Tensor de entrada del nivel inferior
        skip_connection: Conexión de salto del encoder
        filters: Número de filtros
        batch_norm: Si aplicar Batch Normalization

    Returns:
        Tensor de salida del bloque
    """
    x = layers.UpSampling2D((2, 2))(inputs)
    x = layers.Conv2D(filters, (2, 2), padding='same', kernel_initializer='he_normal')(x)
    if batch_norm:
        x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)

    x = layers.concatenate([x, skip_connection])
    x = conv_block(x, filters, batch_norm)

    return x


def build_unet(input_shape=(256, 256, 3), num_classes=1, filters_base=64, batch_norm=True):
    """
    Construye la arquitectura U-Net completa con skip connections

    Args:
        input_shape: Forma de la imagen de entrada (height, width, channels)
        num_classes: Número de clases (1 para segmentación binaria)
        filters_base: Número base de filtros (se duplica en cada nivel)
        batch_norm: Si aplicar Batch Normalization

    Returns:
        Modelo Keras U-Net compilado
    """
    inputs = layers.Input(shape=input_shape)

    # Encoder (Contracción)
    skip1, pool1 = encoder_block(inputs, filters_base, batch_norm)
    skip2, pool2 = encoder_block(pool1, filters_base * 2, batch_norm)
    skip3, pool3 = encoder_block(pool2, filters_base * 4, batch_norm)
    skip4, pool4 = encoder_block(pool3, filters_base * 8, batch_norm)

    # Bottleneck (Puente)
    bottleneck = conv_block(pool4, filters_base * 16, batch_norm)

    # Decoder (Expansión)
    dec4 = decoder_block(bottleneck, skip4, filters_base * 8, batch_norm)
    dec3 = decoder_block(dec4, skip3, filters_base * 4, batch_norm)
    dec2 = decoder_block(dec3, skip2, filters_base * 2, batch_norm)
    dec1 = decoder_block(dec2, skip1, filters_base, batch_norm)

    # Capa de salida
    outputs = layers.Conv2D(num_classes, (1, 1), activation='sigmoid', padding='same')(dec1)

    model = models.Model(inputs=inputs, outputs=outputs, name='U-Net')

    return model


def get_model_summary(input_shape=(256, 256, 3)):
    """
    Función auxiliar para obtener el resumen del modelo

    Args:
        input_shape: Forma de la imagen de entrada
    """
    model = build_unet(input_shape=input_shape)
    return model.summary()


if __name__ == "__main__":
    # Prueba de construcción del modelo
    model = build_unet(input_shape=(256, 256, 3))
    print("Modelo U-Net creado exitosamente")
    print(f"Número de parámetros: {model.count_params():,}")
    model.summary()