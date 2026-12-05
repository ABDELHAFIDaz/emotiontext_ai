
import time
import pickle
from pathlib import Path

import pandas as pd
import tensorflow as tf

from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from emotiontext_ai.config import (
    batch_size,
    epochs,
    random_seed
)

from emotiontext_ai.models import build_lstm_model

from emotiontext_ai.preprocessing import (
    create_tokenizer,
    convert_texts_to_sequences,
    pad_text_sequences,
    encode_labels,
    calculate_class_weights
)


tf.keras.utils.set_random_seed(random_seed)


project_root = Path(__file__).resolve().parents[2]

processed_dir = project_root / "data" / "processed"
models_dir = project_root / "models"

models_dir.mkdir(parents=True, exist_ok=True)


def train_model():

    train_df = pd.read_csv(processed_dir / "train.csv")
    validation_df = pd.read_csv(processed_dir / "validation.csv")

    train_texts = train_df["text"].astype(str).tolist()
    validation_texts = validation_df["text"].astype(str).tolist()

    y_train = train_df["label"].values
    y_validation = validation_df["label"].values

    tokenizer = create_tokenizer(train_texts)

    train_sequences = convert_texts_to_sequences(tokenizer, train_texts)
    validation_sequences = convert_texts_to_sequences(tokenizer, validation_texts)

    X_train = pad_text_sequences(train_sequences)
    X_validation = pad_text_sequences(validation_sequences)

    y_train_encoded = encode_labels(y_train)
    y_validation_encoded = encode_labels(y_validation)

    class_weights = calculate_class_weights(y_train)

    model = build_lstm_model()

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True
    )

    model_checkpoint = ModelCheckpoint(
        filepath=str(models_dir / "lstm_best.keras"),
        monitor="val_loss",
        save_best_only=True
    )

    callbacks = [early_stopping, model_checkpoint]

    start_time = time.time()

    history = model.fit(
        X_train,
        y_train_encoded,
        validation_data=(X_validation, y_validation_encoded),
        batch_size=batch_size,
        epochs=epochs,
        class_weight=class_weights,
        callbacks=callbacks
    )

    training_time = time.time() - start_time

    tokenizer_path = models_dir / "tokenizer.pkl"

    with open(tokenizer_path, "wb") as file:
        pickle.dump(tokenizer, file)

    print("\nTraining completed.")
    print(f"Training time: {training_time:.2f} seconds")
    print(f"Epochs completed: {len(history.history['loss'])}")
    print(f"Best validation accuracy: {max(history.history['val_accuracy']):.4f}")
    print(f"Best validation loss: {min(history.history['val_loss']):.4f}")
    print(f"Model saved to: {models_dir / 'lstm_best.keras'}")
    print(f"Tokenizer saved to: {tokenizer_path}")


if __name__ == "__main__":
    train_model()
