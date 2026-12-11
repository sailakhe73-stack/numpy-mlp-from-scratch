# numpy-mlp-from-scratch
From-scratch Python MLP predicts student pass/fail using study hours and attendance. Built with NumPy and Matplotlib, it uses normalized inputs, two ReLU layers (4 and 3 neurons), and a sigmoid output. Trained for 1,000 epochs with manual backpropagation, it tracks loss, measures accuracy, and estimates pass probability.
# NumPy MLP from Scratch (`numpy-mlp-from-scratch`)

## Overview
* **What It Is**
  * A binary classification Multi-Layer Perceptron (MLP) implemented in Python using `NumPy` and `Matplotlib` without high-level deep learning libraries.
  * Built around a 10-sample dataset with two input features (study hours and attendance percentage) and binary target labels (`0` or `1`).
* **What It Does**
  * Standardizes input features using the dataset's mean and standard deviation before training and inference.
  * Runs forward passes to produce probability outputs and calculates binary cross-entropy loss across training epochs.
  * Plots the training loss curve over epochs, prints initial and final loss values, and computes training accuracy alongside actual vs. predicted class labels.
  * Predicts the pass/fail probability and class for a new sample (`4.5` study hours and `72%` attendance) using the training normalization parameters.
* **How It Is Made**
  * Uses a 2-input architecture with two hidden layers (`4` and `3` neurons) applying ReLU activations and a single output neuron applying a sigmoid activation (with input clipping).
  * Sets a fixed random seed (`42`), scales initial weights by `0.1`, and initializes biases as zeros.
  * Trains for `1,000` epochs with a learning rate of `0.01`, computing gradients layer by layer via backpropagation (`dZ`, `dW`, `db` with ReLU derivatives) and updating weights and biases via gradient descent[cite: 1, 2, 3, 4, 5, 6, 7].

## Dependencies
* `numpy`
* `matplotlib`[cite: 1]

## Results Summary
* **Epochs & Learning Rate:** `1,000` epochs, learning rate `0.01`[cite: 4]
* **Loss:** Decreases from `0.6931` (initial) to `0.6927` (final)[cite: 4, 6]
* **Training Accuracy:** `80.0%`[cite: 6]
* **Sample Prediction (`4.5` study hours, `72%` attendance):** Probability `0.5` -> Predicted Class: `Fail`[cite: 6, 7]
