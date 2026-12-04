
import os
import torch
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from src.models.digit_cnn import DigitCNN
from src.data_loader import get_data_loaders


def evaluate_model(checkpoint_path="outputs/checkpoints/best_model.pth"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"Model checkpoint not found: {checkpoint_path}. "
            "Train the model first."
        )

    _, _, test_loader = get_data_loaders()

    model = DigitCNN().to(device)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.numpy())

    accuracy = accuracy_score(all_labels, all_predictions)

    print("\nTEST RESULTS")
    print("=" * 50)
    print(f"Test Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(
        classification_report(
            all_labels,
            all_predictions,
            digits=4,
            zero_division=0
        )
    )

    # Generate confusion matrix
    cm = confusion_matrix(
        all_labels,
        all_predictions,
        labels=list(range(10))
    )

    os.makedirs("outputs/plots", exist_ok=True)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=list(range(10))
    )

    display.plot(cmap="Blues", values_format="d")
    plt.title("MNIST Test Set Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        "outputs/plots/confusion_matrix.png",
        dpi=300
    )
    plt.close()

    print("Confusion matrix saved to outputs/plots/")

    return accuracy, cm


if __name__ == "__main__":
    evaluate_model()
