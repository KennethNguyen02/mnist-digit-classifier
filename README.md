# MNIST Digit Classifier

This project was developed as part of a school project at **Konkuk University in Seoul** in the course **Advanced AI**.

The project uses **TensorFlow/Keras** to train a neural network on the **MNIST dataset** for handwritten digit classification, and **OpenCV** to preprocess custom input images for prediction.

## Features

- Train a neural network on the MNIST dataset
- Evaluate model accuracy on the test set
- Save the trained model as `.keras`
- Predict handwritten digits from external image files

## Tech Stack

- Python
- TensorFlow / Keras
- NumPy
- OpenCV

## Project Structure

- `train.py` – trains the model on MNIST and saves it
- `predict.py` – loads the saved model and predicts a digit from an input image

## Model Architecture

The model is a simple feedforward neural network with:

- `Flatten` input layer for `28x28` images
- Two hidden `Dense` layers with ReLU activation
- One output layer with Softmax activation for 10 digit classes

## How It Works

### Training
The model is trained on the MNIST dataset:
- pixel values are normalized to the range `[0, 1]`
- trained for 5 epochs
- evaluated on the MNIST test set

### Prediction
For custom image prediction:
- the input image is loaded in grayscale
- resized to `28x28`
- inverted to match MNIST formatting
- normalized and reshaped
- passed through the trained model

## Example Output

```bash
Accuracy: 97.xx%
Predicted number: 5
