
import pickle
from pathlib import Path

import numpy as np
import tensorflow as tf

from emotiontext_ai.config import class_names
from emotiontext_ai.cleaning import clean_text
from emotiontext_ai.preprocessing import (
    convert_texts_to_sequences,
    pad_text_sequences
)


# Define project paths
project_root = Path(__file__).resolve().parents[2]
models_dir = project_root / "models"

model_path = models_dir / "lstm_best.keras"
tokenizer_path = models_dir / "tokenizer.pkl"


# Load model and tokenizer once
model = None
tokenizer = None


def load_artifacts():
    global model, tokenizer

    if model is None:
        model = tf.keras.models.load_model(model_path)

    if tokenizer is None:
        with open(tokenizer_path, "rb") as file:
            tokenizer = pickle.load(file)


def predict_text(text):

    # Validate input
    if not isinstance(text, str):
        raise ValueError("Input must be a string.")

    text = clean_text(text)

    if not text:
        raise ValueError("Input text cannot be empty.")

    # Load trained model and tokenizer
    load_artifacts()

    # Preprocess input text
    sequences = convert_texts_to_sequences(tokenizer, [text])
    padded_sequences = pad_text_sequences(sequences)

    # Make prediction
    probabilities = model.predict(padded_sequences, verbose=0)[0]

    predicted_index = int(np.argmax(probabilities))
    predicted_emotion = class_names[predicted_index]

    # Organize probabilities
    emotion_probabilities = {
        emotion: float(probability)
        for emotion, probability in zip(class_names, probabilities)
    }

    return {
        "predicted_emotion": predicted_emotion,
        "probabilities": emotion_probabilities
    }


if __name__ == "__main__":

    examples = [
        "I feel so sad and lonely today.",
        "I am extremely happy with my life.",
        "I love spending time with you.",
        "I am so angry about what happened.",
        "I am scared about my future.",
        "I cannot believe this amazing surprise!"
    ]

    for example in examples:
        result = predict_text(example)

        print(f"\nText: {example}")
        print(f"Predicted emotion: {result['predicted_emotion']}")

        for emotion, probability in result["probabilities"].items():
            print(f"{emotion}: {probability:.4f}")
