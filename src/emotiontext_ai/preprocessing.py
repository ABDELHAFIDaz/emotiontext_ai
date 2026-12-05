import numpy as np

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical

from sklearn.utils.class_weight import compute_class_weight

from emotiontext_ai.config import (
    max_vocab_size,
    max_sequence_length,
    oov_token,
    num_classes
)


def create_tokenizer(train_texts):
    tokenizer = Tokenizer(
        num_words=max_vocab_size,
        oov_token=oov_token
    )

    tokenizer.fit_on_texts(train_texts)

    return tokenizer


def convert_texts_to_sequences(tokenizer, texts):
    sequences = tokenizer.texts_to_sequences(texts)

    return sequences


def pad_text_sequences(sequences):
    padded_sequences = pad_sequences(
        sequences,
        maxlen=max_sequence_length,
        padding="post",
        truncating="post"
    )

    return padded_sequences


def encode_labels(labels):
    encoded_labels = to_categorical(
        labels,
        num_classes=num_classes
    )

    return encoded_labels


def calculate_class_weights(labels):
    classes = np.unique(labels)

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=labels
    )

    class_weights = dict(zip(classes, weights))

    return class_weights