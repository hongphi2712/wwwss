import tensorflow as tf
import numpy as np
from preprocess import extract_feature

model = tf.keras.models.load_model(
    "../model/wake_word_model.h5"
)

file = "../dataset/non_wake/clip_0.m4a"

feature = extract_feature(file)

feature = feature[np.newaxis, ..., np.newaxis]

pred = model.predict(feature)

if pred > 0.5:

    print("Wake word detected")

else:

    print("No wake word")