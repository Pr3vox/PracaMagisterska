import os
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import preprocess_input

base_dir = Path(os.path.dirname(os.path.abspath(__file__)))
model_path = base_dir / "model_3.h5"
img_path = base_dir / "nowe_zdjecie.jpg"

model = tf.keras.models.load_model(model_path)
class_names = ["Czyste", "Krzyżowe", "Organiczne"]

img = tf.keras.utils.load_img(img_path, target_size=(224, 224))
img_array = tf.keras.utils.img_to_array(img)
img_array = tf.expand_dims(img_array, 0)
img_array = preprocess_input(img_array)

predictions = model.predict(img_array)[0]
predicted_class = class_names[np.argmax(predictions)]
confidence = 100 * np.max(predictions)

print(f"To zdjęcie należy do klasy: {predicted_class} z pewnością wynoszącą {confidence:.2f}%.")