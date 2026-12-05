from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense

from emotiontext_ai.config import (
    max_vocab_size,
    embedding_dim,
    rnn_units,
    num_classes
)


def build_lstm_model():
    model = Sequential([
        Embedding(
            input_dim=max_vocab_size,
            output_dim=embedding_dim,
            mask_zero=True
        ),
        LSTM(rnn_units),
        Dense(num_classes, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model