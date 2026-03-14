import sounddevice as sd
import numpy as np
import tensorflow as tf
from preprocess import extract_feature
import tempfile
import soundfile as sf
import speech_recognition as sr
import os
import difflib

SAMPLE_RATE = 16000
DURATION = 2  # Increased to 2 seconds for better STT

# Define wake words
WAKE_WORDS = ["hey siri"]
TARGET_WAKE = "hey siri"

print("Loading model...")

model = tf.keras.models.load_model("../model/wake_word_model.h5")

# Initialize speech recognizer
recognizer = sr.Recognizer()

print("Listening... (press Ctrl+C to stop)")

while True:

    audio = sd.rec(
        int(DURATION * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1
    )

    sd.wait()

    audio = audio.flatten()

    # Check for silence/low energy
    rms = np.sqrt(np.mean(audio**2))
    if rms < 0.01:  # Adjust threshold as needed
        print("Silence detected")
        continue

    temp_file = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)

    sf.write(temp_file.name, audio, SAMPLE_RATE)

    # Speech to text
    try:
        with sr.AudioFile(temp_file.name) as source:
            audio_data = recognizer.record(source)
            text = recognizer.recognize_google(audio_data, language="en-US").lower()
            print(f"Recognized: '{text}'")
    except sr.UnknownValueError:
        text = ""
        print("Could not understand audio")
    except sr.RequestError:
        text = ""
        print("STT service error")

    feature = extract_feature(temp_file.name)

    feature = feature[np.newaxis, ..., np.newaxis]

    pred = model.predict(feature, verbose=0)[0][0]

    # Check if wake word detected and text matches or is similar
    similarity = difflib.SequenceMatcher(None, text, TARGET_WAKE).ratio()
    if pred > 0.95 and (text in WAKE_WORDS or similarity > 0.7):
        print("🔥 Wake word detected!", round(pred,3), f"Text: '{text}' (similarity: {similarity:.2f})")
    else:
        print("...", round(pred,3), f"Text: '{text}' (similarity: {similarity:.2f})")

    # Clean up temp file
    try:
        os.unlink(temp_file.name)
    except PermissionError:
        pass  # File might still be in use