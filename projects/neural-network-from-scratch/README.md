# Neural Network from Scratch (C++)

A compact multilayer perceptron implemented using only the C++ standard library. It learns the XOR function using a 2-3-1 network, sigmoid activations, binary cross-entropy-compatible output gradients, and manual backpropagation.

## Build and run
```bash
g++ -std=c++17 -O2 -Wall -Wextra main.cpp -o xor_mlp
./xor_mlp
```

## Concepts demonstrated
- Dense-layer forward propagation
- Chain-rule backpropagation
- Gradient-descent parameter updates
- Deterministic experiment setup and classification threshold

The small network is intended for learning and code review, not as a production ML framework. Extend it with mini-batches, configurable architectures, loss tracking, and gradient checks.
