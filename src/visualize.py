
import os
import matplotlib.pyplot as plt


def plot_training_history(history, output_dir="outputs/plots"):
    os.makedirs(output_dir, exist_ok=True)

    epochs = range(1, len(history["train_loss"]) + 1)

    # Plot training and validation loss
    plt.figure(figsize=(9, 5))
    plt.plot(epochs, history["train_loss"], marker="o", label="Training Loss")
    plt.plot(epochs, history["val_loss"], marker="s", label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        os.path.join(output_dir, "loss_curve.png"),
        dpi=300
    )
    plt.close()

    # Plot training and validation accuracy
    plt.figure(figsize=(9, 5))
    plt.plot(
        epochs,
        history["train_accuracy"],
        marker="o",
        label="Training Accuracy"
    )
    plt.plot(
        epochs,
        history["val_accuracy"],
        marker="s",
        label="Validation Accuracy"
    )
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training and Validation Accuracy")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        os.path.join(output_dir, "accuracy_curve.png"),
        dpi=300
    )
    plt.close()

    print("Training graphs saved to:", output_dir)
