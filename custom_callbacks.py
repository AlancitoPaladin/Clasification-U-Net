"""
custom_callbacks.py - Callbacks personalizados para detener el entrenamiento
"""

import tensorflow as tf
from tensorflow.keras.callbacks import Callback
import numpy as np


class StopAtAccuracy(Callback):
    """
    Detiene el entrenamiento cuando se alcanza una exactitud objetivo

    Args:
        target_accuracy: Exactitud objetivo (0.0 - 1.0)
        monitor: Métrica a monitorear (ej: 'val_accuracy', 'val_dice_coefficient')
        verbose: Si imprimir mensajes
    """

    def __init__(self, target_accuracy=0.95, monitor='val_accuracy', verbose=1):
        super(StopAtAccuracy, self).__init__()
        self.target_accuracy = target_accuracy
        self.monitor = monitor
        self.verbose = verbose

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        current_accuracy = logs.get(self.monitor)

        if current_accuracy is not None:
            if current_accuracy >= self.target_accuracy:
                if self.verbose > 0:
                    print(f"\n🎯 META ALCANZADA!")
                    print(f"   Época {epoch + 1}: {self.monitor} = {current_accuracy:.4f}")
                    print(f"   Objetivo: {self.target_accuracy:.4f}")
                    print(f"   ✓ Deteniendo entrenamiento...")
                self.model.stop_training = True


class StopAtMetricThreshold(Callback):
    """
    Detiene el entrenamiento cuando se alcanza un umbral en cualquier métrica

    Args:
        thresholds: Diccionario de métricas y sus umbrales
                   Ejemplo: {'val_accuracy': 0.95, 'val_dice_coefficient': 0.90}
        mode: 'any' (cualquier métrica) o 'all' (todas las métricas)
        verbose: Si imprimir mensajes
    """

    def __init__(self, thresholds=None, mode='any', verbose=1):
        super(StopAtMetricThreshold, self).__init__()
        self.thresholds = thresholds or {}
        self.mode = mode
        self.verbose = verbose

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}

        met_thresholds = []
        for metric, threshold in self.thresholds.items():
            current_value = logs.get(metric)
            if current_value is not None:
                met_threshold = current_value >= threshold
                met_thresholds.append(met_threshold)

                if self.verbose > 1:
                    status = "✓" if met_threshold else "✗"
                    print(f"   {status} {metric}: {current_value:.4f} (objetivo: {threshold:.4f})")

        # Decidir si detener
        should_stop = False
        if self.mode == 'any' and any(met_thresholds):
            should_stop = True
            reason = "al menos una métrica alcanzó su objetivo"
        elif self.mode == 'all' and all(met_thresholds):
            should_stop = True
            reason = "todas las métricas alcanzaron sus objetivos"

        if should_stop:
            if self.verbose > 0:
                print(f"\n🎯 META ALCANZADA en época {epoch + 1}!")
                print(f"   Razón: {reason}")
                print(f"   Métricas actuales:")
                for metric, threshold in self.thresholds.items():
                    current_value = logs.get(metric)
                    if current_value is not None:
                        print(f"     - {metric}: {current_value:.4f} (objetivo: {threshold:.4f})")
                print(f"   ✓ Deteniendo entrenamiento...")
            self.model.stop_training = True


class AdaptiveEarlyStopping(Callback):
    """
    Early Stopping adaptativo que ajusta la patience según el progreso

    Si el modelo mejora rápidamente, permite más épocas.
    Si mejora lentamente, reduce la patience.

    Args:
        monitor: Métrica a monitorear
        min_delta: Mejora mínima considerada significativa
        patience: Patience inicial
        mode: 'min' o 'max'
        min_patience: Patience mínima
        max_patience: Patience máxima
        verbose: Si imprimir mensajes
    """

    def __init__(self, monitor='val_loss', min_delta=0.001, patience=10,
                 mode='min', min_patience=5, max_patience=20, verbose=1):
        super(AdaptiveEarlyStopping, self).__init__()
        self.monitor = monitor
        self.min_delta = min_delta
        self.patience = patience
        self.current_patience = patience
        self.mode = mode
        self.min_patience = min_patience
        self.max_patience = max_patience
        self.verbose = verbose

        self.wait = 0
        self.best = None
        self.improvement_history = []

        if mode == 'min':
            self.monitor_op = np.less
            self.min_delta *= -1
        else:
            self.monitor_op = np.greater
            self.min_delta *= 1

    def on_train_begin(self, logs=None):
        self.wait = 0
        self.best = np.Inf if self.mode == 'min' else -np.Inf

    def on_epoch_end(self, epoch, logs=None):
        current = logs.get(self.monitor)

        if current is None:
            return

        # Verificar mejora
        if self.monitor_op(current - self.min_delta, self.best):
            improvement = abs(current - self.best)
            self.improvement_history.append(improvement)

            # Ajustar patience según velocidad de mejora
            if len(self.improvement_history) >= 3:
                recent_improvements = self.improvement_history[-3:]
                avg_improvement = np.mean(recent_improvements)

                if avg_improvement > 0.01:  # Mejora rápida
                    self.current_patience = min(self.current_patience + 1, self.max_patience)
                    if self.verbose > 1:
                        print(f"   Mejora rápida detectada. Patience aumentada a {self.current_patience}")
                elif avg_improvement < 0.001:  # Mejora lenta
                    self.current_patience = max(self.current_patience - 1, self.min_patience)
                    if self.verbose > 1:
                        print(f"   Mejora lenta detectada. Patience reducida a {self.current_patience}")

            self.best = current
            self.wait = 0

            if self.verbose > 0:
                print(f"   ✓ Mejora: {self.monitor} = {current:.4f}")
        else:
            self.wait += 1
            if self.verbose > 1:
                print(f"   Época sin mejora: {self.wait}/{self.current_patience}")

            if self.wait >= self.current_patience:
                if self.verbose > 0:
                    print(f"\n🛑 Early Stopping Adaptativo")
                    print(f"   Épocas sin mejora: {self.wait}")
                    print(f"   Mejor {self.monitor}: {self.best:.4f}")
                    print(f"   Deteniendo entrenamiento...")
                self.model.stop_training = True


class TimeBasedStopping(Callback):
    """
    Detiene el entrenamiento después de un tiempo límite

    Args:
        max_time_minutes: Tiempo máximo en minutos
        verbose: Si imprimir mensajes
    """

    def __init__(self, max_time_minutes=60, verbose=1):
        super(TimeBasedStopping, self).__init__()
        self.max_time_seconds = max_time_minutes * 60
        self.verbose = verbose
        self.start_time = None

    def on_train_begin(self, logs=None):
        import time
        self.start_time = time.time()
        if self.verbose > 0:
            print(f"⏱️  Tiempo máximo configurado: {self.max_time_seconds / 60:.0f} minutos")

    def on_epoch_end(self, epoch, logs=None):
        import time
        elapsed_time = time.time() - self.start_time

        if elapsed_time >= self.max_time_seconds:
            if self.verbose > 0:
                print(f"\n⏱️  TIEMPO LÍMITE ALCANZADO!")
                print(f"   Tiempo transcurrido: {elapsed_time / 60:.1f} minutos")
                print(f"   Tiempo límite: {self.max_time_seconds / 60:.0f} minutos")
                print(f"   Deteniendo entrenamiento...")
            self.model.stop_training = True


class ProgressiveThresholdStopping(Callback):
    """
    Detiene cuando se alcanza un umbral que aumenta progresivamente

    Útil para evitar detenciones prematuras mientras el modelo aún mejora rápido

    Args:
        initial_threshold: Umbral inicial
        final_threshold: Umbral final objetivo
        monitor: Métrica a monitorear
        warmup_epochs: Épocas antes de empezar a verificar
        patience_after_threshold: Épocas adicionales después de alcanzar umbral
    """

    def __init__(self, initial_threshold=0.70, final_threshold=0.95,
                 monitor='val_accuracy', warmup_epochs=10, patience_after_threshold=5,
                 verbose=1):
        super(ProgressiveThresholdStopping, self).__init__()
        self.initial_threshold = initial_threshold
        self.final_threshold = final_threshold
        self.monitor = monitor
        self.warmup_epochs = warmup_epochs
        self.patience_after_threshold = patience_after_threshold
        self.verbose = verbose

        self.current_threshold = initial_threshold
        self.epochs_after_threshold = 0
        self.threshold_met = False

    def on_epoch_end(self, epoch, logs=None):
        if epoch < self.warmup_epochs:
            return

        # Calcular umbral progresivo
        progress = (epoch - self.warmup_epochs) / 50  # Ajustar según épocas totales
        progress = min(progress, 1.0)
        self.current_threshold = (self.initial_threshold +
                                  (self.final_threshold - self.initial_threshold) * progress)

        current_value = logs.get(self.monitor)

        if current_value is not None:
            if self.verbose > 1:
                print(f"   {self.monitor}: {current_value:.4f} / {self.current_threshold:.4f}")

            if current_value >= self.current_threshold:
                if not self.threshold_met:
                    self.threshold_met = True
                    if self.verbose > 0:
                        print(f"\n✓ Umbral progresivo alcanzado: {current_value:.4f} >= {self.current_threshold:.4f}")

                self.epochs_after_threshold += 1

                if self.epochs_after_threshold >= self.patience_after_threshold:
                    if self.verbose > 0:
                        print(f"\n🎯 META PROGRESIVA ALCANZADA!")
                        print(f"   {self.monitor}: {current_value:.4f}")
                        print(f"   Umbral: {self.current_threshold:.4f}")
                        print(f"   Épocas manteniendo umbral: {self.epochs_after_threshold}")
                        print(f"   Deteniendo entrenamiento...")
                    self.model.stop_training = True
            else:
                self.epochs_after_threshold = 0
                self.threshold_met = False


if __name__ == "__main__":
    # Ejemplo de uso
    print("Callbacks personalizados disponibles:")
    print("\n1. StopAtAccuracy")
    print("   - Detiene al alcanzar exactitud objetivo")
    print("   - Uso: StopAtAccuracy(target_accuracy=0.95, monitor='val_accuracy')")

    print("\n2. StopAtMetricThreshold")
    print("   - Detiene al alcanzar múltiples umbrales")
    print("   - Uso: StopAtMetricThreshold({'val_accuracy': 0.95, 'val_dice': 0.90})")

    print("\n3. AdaptiveEarlyStopping")
    print("   - Early stopping con patience adaptativa")
    print("   - Uso: AdaptiveEarlyStopping(monitor='val_loss', patience=10)")

    print("\n4. TimeBasedStopping")
    print("   - Detiene después de tiempo límite")
    print("   - Uso: TimeBasedStopping(max_time_minutes=120)")

    print("\n5. ProgressiveThresholdStopping")
    print("   - Umbral que aumenta progresivamente")
    print("   - Uso: ProgressiveThresholdStopping(initial_threshold=0.70, final_threshold=0.95)")