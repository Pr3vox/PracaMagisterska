import os
from pathlib import Path
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import layers, models
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# 1. Ścieżka niezależna od konkretnego komputera
data_dir = Path(os.path.dirname(os.path.abspath(__file__))) / "Podział_Kategorie"

# Ustawienia (4 foldy i 8 epok – szybszy przebieg roboczy)
IMG_HEIGHT = 224
IMG_WIDTH = 224
BATCH_SIZE = 4
EPOCHS = 8
LEARNING_RATE = 1e-4
N_SPLITS = 4

# Pobranie nazw klas i listy plików wraz z etykietami (wymagane przez StratifiedKFold)
class_names = sorted([d.name for d in data_dir.iterdir() if d.is_dir()])
num_classes = len(class_names)
print(f"Klasy: {class_names}")

file_paths = []
labels = []
valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

for class_idx, class_name in enumerate(class_names):
    class_dir = data_dir / class_name
    for img_path in sorted(class_dir.iterdir()):
        if img_path.is_file() and img_path.suffix.lower() in valid_exts:
            file_paths.append(str(img_path))
            labels.append(class_idx)

file_paths = np.array(file_paths)
labels = np.array(labels)
print(f"Łączna liczba zdjęć: {len(file_paths)}")

# Augmentacja (działa tylko w trakcie treningu)
data_augmentation = models.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.15),
])


# Wczytanie obrazu i pre-processing pod ResNet50
def prepare(path, label):
    img_bytes = tf.io.read_file(path)
    image = tf.io.decode_image(img_bytes, channels=3, expand_animations=False)
    image = tf.image.resize(image, [IMG_HEIGHT, IMG_WIDTH])
    image = tf.cast(image, tf.float32)
    return preprocess_input(image), label


def build_model():
    base_model = ResNet50(
        input_shape=(IMG_HEIGHT, IMG_WIDTH, 3),
        include_top=False,
        weights="imagenet"
    )
    base_model.trainable = False

    model = models.Sequential([
        layers.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3)),
        data_augmentation,
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(num_classes, activation="softmax")
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


# 2. 4-krotna stratyfikowana walidacja krzyżowa
skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=123)
AUTOTUNE = tf.data.AUTOTUNE

all_y_true = []
all_y_pred = []
fold_accuracies = []
last_model = None

for fold, (train_idx, val_idx) in enumerate(skf.split(file_paths, labels), start=1):
    print(f"\n--- Fold {fold}/{N_SPLITS} ---")
    X_train, y_train = file_paths[train_idx], labels[train_idx]
    X_val, y_val = file_paths[val_idx], labels[val_idx]

    # 3. Ważenie klas liczone na zbiorze treningowym danego foldu
    computed_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.unique(y_train),
        y=y_train
    )
    class_weight = {int(cls): float(w) for cls, w in zip(np.unique(y_train), computed_weights)}

    train_ds = (
        tf.data.Dataset.from_tensor_slices((X_train, y_train))
        .shuffle(len(X_train), seed=123 + fold)
        .map(prepare, num_parallel_calls=AUTOTUNE)
        .batch(BATCH_SIZE)
        .prefetch(AUTOTUNE)
    )

    val_ds = (
        tf.data.Dataset.from_tensor_slices((X_val, y_val))
        .map(prepare, num_parallel_calls=AUTOTUNE)
        .batch(BATCH_SIZE)
        .prefetch(AUTOTUNE)
    )

    model = build_model()

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6),
    ]

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
        class_weight=class_weight,
        verbose=1
    )

    fold_true = []
    fold_pred = []
    for images, batch_labels in val_ds:
        predictions = model.predict(images, verbose=0)
        fold_pred.extend(np.argmax(predictions, axis=1))
        fold_true.extend(batch_labels.numpy())

    fold_acc = accuracy_score(fold_true, fold_pred)
    fold_accuracies.append(fold_acc)
    print(f"Fold {fold} Accuracy: {fold_acc:.4f}")

    all_y_true.extend(fold_true)
    all_y_pred.extend(fold_pred)
    last_model = model

# Podsumowanie wszystkich foldów
print(f"\n=== Podsumowanie {N_SPLITS}-krotnej stratyfikowanej walidacji krzyżowej ===")
print(f"Średnie Accuracy po foldach: {np.mean(fold_accuracies):.4f} (+/- {np.std(fold_accuracies):.4f})")
print(f"Łączne Accuracy (wszystkie próbki walidacyjne): {accuracy_score(all_y_true, all_y_pred):.4f}\n")

report = classification_report(
    all_y_true,
    all_y_pred,
    labels=range(num_classes),
    target_names=class_names,
    output_dict=True,
    zero_division=0
)

print(f"{'Klasa':<15} | {'Precision':<12} | {'Recall':<12}")
print("-" * 45)
for name in class_names:
    print(f"{name:<15} | {report[name]['precision']:<12.4f} | {report[name]['recall']:<12.4f}")

print("\nMacierz pomyłek (łączna):")
print(confusion_matrix(all_y_true, all_y_pred, labels=range(num_classes)))

# Zapis modelu
base_dir = Path(os.path.dirname(os.path.abspath(__file__)))
model_path = base_dir / "model_3.h5"
last_model.save(model_path)
print(f"\nModel zapisany jako '{model_path}'.")