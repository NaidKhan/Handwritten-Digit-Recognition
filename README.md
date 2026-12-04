# Handwritten Digit Recognition Using PyTorch

A deep learning project for recognizing handwritten digits (0-9) using a Convolutional Neural Network (CNN) built with PyTorch.

## Project Overview

This project implements a CNN to classify handwritten digits from the MNIST dataset. It includes data preprocessing, model training, validation, performance evaluation, and result visualization.

## Model Architecture

The CNN includes:

- Three convolutional feature-extraction stages
- Batch normalization and ReLU activation
- Max pooling and dropout
- Adaptive average pooling
- A fully connected classification layer

The model accepts grayscale images of size 28 x 28 and predicts one of ten digit classes.

## Dataset

The project uses the MNIST handwritten digit dataset:

| Dataset | Number of Images |
|---|---:|
| Training | 55,000 |
| Validation | 5,000 |
| Testing | 10,000 |

The official MNIST test set is kept separate from training and validation.

## Performance

**Test Accuracy: 99.58%**

Evaluation was performed on all 10,000 images in the official MNIST test set.

Additional evaluation metrics include precision, recall, F1-score, and a confusion matrix.

## Project Structure

```text
Handwritten-Digit-Recognition/
|
|-- src/
|   |-- models/
|   |   |-- digit_cnn.py
|   |-- data_loader.py
|   |-- train.py
|   |-- evaluate.py
|   |-- visualize.py
|
|-- outputs/
|   |-- plots/
|       |-- accuracy_curve.png
|       |-- loss_curve.png
|       |-- confusion_matrix.png
|
|-- tests/
|-- requirements.txt
|-- .gitignore
|-- README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/NaidKhan/Handwritten-Digit-Recognition.git
cd Handwritten-Digit-Recognition
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Note: The listed PyTorch versions were tested with CPU support. For other hardware configurations, install the appropriate PyTorch build.

## Training

Run the training module:

```bash
python -m src.train
```

The training process includes validation, learning-rate scheduling, early stopping, and saving the best model checkpoint.

## Evaluation

Run the evaluation module:

```bash
python -m src.evaluate
```

The evaluation script reports classification metrics and generates a confusion matrix.

## Visualizations

The project generates:

- Training and validation accuracy curves
- Training and validation loss curves
- Test-set confusion matrix

These visualizations are saved in `outputs/plots/`.

## Technologies Used

- Python
- PyTorch
- Torchvision
- NumPy
- Matplotlib
- Scikit-learn

## Future Improvements

- Add a graphical interface for handwritten digit prediction.
- Evaluate performance on custom handwritten images.
- Compare additional CNN architectures.
- Add automated unit tests.