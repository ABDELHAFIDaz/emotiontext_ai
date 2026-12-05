
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


def evaluate_model(model, X, y, class_names):
    """
    Evaluate a trained model and display its performance.
    """

    # Generate predictions
    probabilities = model.predict(X, verbose=0)
    predictions = np.argmax(probabilities, axis=1)

    # Calculate accuracy
    accuracy = accuracy_score(y, predictions)

    # Generate classification report
    report = classification_report(
        y,
        predictions,
        target_names=class_names,
        digits=4
    )

    # Generate confusion matrix
    matrix = confusion_matrix(y, predictions)

    print(f"Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(report)

    print("Confusion Matrix:")
    print(matrix)

    return {
        "accuracy": accuracy,
        "predictions": predictions,
        "probabilities": probabilities,
        "classification_report": report,
        "confusion_matrix": matrix
    }
