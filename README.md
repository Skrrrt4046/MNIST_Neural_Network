# MNIST Handwritten Digit Classifier — From Scratch in NumPy
 
A two-layer neural network that classifies handwritten digits (0–9) from the MNIST dataset, built without any deep learning framework. The forward pass, backward pass, and gradient descent updates are all written by hand in NumPy.
 
## Results
 
| Metric | Value |
|---|---|
| Test accuracy | **85.6%** on the held-out 10,000-image test set |
| Training set | 60,000 images |
| Training | Full-batch gradient descent, 500 iterations, learning rate 0.1 |
| Parameters | 7,960 |
 
## Architecture
 
```
Input (784)  →  Hidden layer (10, ReLU)  →  Output layer (10, softmax)
```
 
Each 28×28 grayscale image is flattened into a 784-dimensional vector. The network has one hidden layer of 10 ReLU units and an output layer of 10 units, one per digit, with softmax producing class probabilities.
 
| Layer | Weights | Biases | Parameters |
|---|---|---|---|
| Hidden | W1: 10 × 784 | b1: 10 × 1 | 7,850 |
| Output | W2: 10 × 10 | b2: 10 × 1 | 110 |
 
## How It Works
 
The equations below use NumPy-style notation: `@` is matrix multiplication, `*` is element-wise multiplication, and `.T` is transpose. `X` holds a batch of `m` images, one image per column, and `Y` holds their one-hot labels.
 
### Forward pass
 
```
Z1 = W1 @ X + b1
A1 = ReLU(Z1)              # max(0, Z1)
Z2 = W2 @ A1 + b2
A2 = softmax(Z2)           # exp(z_i) / sum_j exp(z_j), for each column
```
 
### Loss
 
Cross-entropy between the predicted probabilities and the true labels:
 
```
L = -(1/m) * sum(Y * log(A2))
```
 
### Backward pass
 
Softmax and cross-entropy combine into a simple output gradient, which is then propagated back through the network with the chain rule:
 
```
dZ2 = A2 - Y
dW2 = (1/m) * dZ2 @ A1.T
db2 = (1/m) * sum(dZ2)            # summed over examples
 
dZ1 = (W2.T @ dZ2) * (Z1 > 0)     # ReLU derivative: 1 where Z1 > 0, else 0
dW1 = (1/m) * dZ1 @ X.T
db1 = (1/m) * sum(dZ1)
```
 
### Update
 
Every parameter moves against its gradient with learning rate `alpha = 0.1`:
 
```
W1 -= alpha * dW1        b1 -= alpha * db1
W2 -= alpha * dW2        b2 -= alpha * db2
```
 
Training uses **full-batch** gradient descent: each of the 500 iterations computes gradients over all 60,000 training images before taking one step.
 
## Getting Started
 
### Requirements
 
- Python 3
- NumPy
### Data
 
Download the MNIST dataset (60,000 training images and 10,000 test images) and place it in a `data/` folder in the project root.
 
### Run
 
```bash
python mnist_nn.py
```
 
The script trains the network, prints accuracy as training progresses, and reports final accuracy on the test set.
 
## What I Learned
 
- **Backpropagation by hand.** Deriving and coding each gradient made the chain rule concrete: every layer's gradient is built from the layer after it.
- **Why softmax and cross-entropy pair well.** Their combined gradient simplifies to `A2 - Y`, which is both clean and numerically stable.
- **Matrix shapes matter.** Most bugs showed up as shape mismatches, so tracking the dimensions of every matrix was the fastest way to debug.
- **What frameworks automate.** PyTorch's autograd does all of the backward pass above automatically; writing it once by hand shows exactly what that saves.
## Possible Improvements
 
The 10-unit hidden layer and full-batch training keep the model simple but cap its accuracy. Likely next steps:
 
- **Mini-batch stochastic gradient descent** for more updates per pass through the data and faster convergence
- **A wider hidden layer** (e.g., 128 units) for more capacity
- **He initialization**, which suits ReLU layers and helps training start well
- **Learning-rate tuning** or a decay schedule
 
