# Imports
import numpy as np
from tensorflow.keras.datasets import mnist

# Loads the data
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Setting up weights and biases
w1 = np.random.rand(10, 784) - 0.5
b1 = np.random.rand(10, 1) - 0.5
w2 = np.random.rand(10, 10) - 0.5
b2 = np.random.rand(10, 1) - 0.5

# Relu function
def relu(x):
    return np.maximum(0,x)

# Derivative of Relu function
def d_relu(x):
    return x > 0

# Softmax function
def softmax(x):
    e = np.exp(x - x.max(axis=0, keepdims=True))
    return e / e.sum(axis=0, keepdims=True)

# Changes y to be size (10, n)
def change_y(y):
    encoded = np.zeros((10, y.size))
    encoded[y, np.arange(y.size)] = 1
    return encoded

# Forwards propagation function
def forward_prop(W1, B1, W2, B2, A0):
    Z1 = np.dot(W1, A0) + B1
    A1 = relu(Z1)
    Z2 = np.dot(W2, A1) + B2
    A2 = softmax(Z2)
    return A1, Z1, A2

# Backwards propagation function
def backward_prop(W2, Z1, A0, A1, A2, y):
    n = y.size
    dZ2 = A2 - change_y(y)

    dW2 = (1 / n) * np.dot(dZ2, A1.T)
    dB2 = (1 / n) * dZ2.sum(axis=1, keepdims=True)

    dZ1 = np.dot(W2.T, dZ2) * d_relu(Z1)
    dW1 = (1 / n) * np.dot(dZ1, A0.T)
    dB1 = (1 / n) * dZ1.sum(axis=1, keepdims=True)

    return dW1, dB1, dW2, dB2

# Updating the weights and biases
def update_vars(w1, b1, w2, b2, dw1, db1, dw2, db2, alpha):
    W1 = w1 - dw1 * alpha
    B1 = b1 - db1 * alpha
    W2 = w2 - dw2 * alpha
    B2 = b2 - db2 * alpha

    return W1, B1, W2, B2

# Getting the accuracy of the output
def get_accuracy(A2, y):
    predictions = np.argmax(A2, 0)
    return np.sum(predictions == y) / y.size

# Training the model on the training data
def gradient_descent(x, y, i, alpha):
    A0 = x.reshape(-1, 784).T / 255
    W1, B1, W2, B2 = w1, b1, w2, b2

    for z in range(i):
        A1, Z1, A2 = forward_prop(W1, B1, W2, B2, A0)
        dW1, dB1, dW2, dB2 = backward_prop(W2, Z1, A0, A1, A2, y)
        W1, B1, W2, B2 = update_vars(W1, B1, W2, B2, dW1, dB1, dW2, dB2, alpha)
        if ((z + 1) % 50) == 0 or z == 0:
            print("Iteration:", z + 1)
            print("Accuracy:", get_accuracy(A2, y))
    return W1, B1, W2, B2

# Testing the model on the testing data
def testing(W1, B1, W2, B2, x, y):
    A0 = x.reshape(-1, 784).T / 255
    A1, Z1, A2 = forward_prop(W1, B1, W2, B2, A0)
    print("---Test Results---")
    print("Accuracy:", get_accuracy(A2, y))

W1, B1, W2, B2 = gradient_descent(x_train, y_train, 500, 0.1)

testing(W1, B1, W2, B2, x_test, y_test)
