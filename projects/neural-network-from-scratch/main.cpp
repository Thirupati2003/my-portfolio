// A small fully-connected neural network trained with backpropagation.
// Demonstration: learn XOR using one hidden layer. C++17, no ML libraries.
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>
using Vec = std::vector<double>;
using Matrix = std::vector<Vec>;

struct MLP {
    Matrix w1{{0.4, -0.3}, {-0.2, 0.5}, {0.1, 0.2}};
    Vec b1{0.0, 0.0, 0.0};
    Vec w2{0.2, -0.4, 0.3};
    double b2 = 0.0;

    static double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }

    std::pair<Vec, double> forward(const Vec& x) const {
        Vec h(3);
        for (int j = 0; j < 3; ++j)
            h[j] = sigmoid(w1[j][0] * x[0] + w1[j][1] * x[1] + b1[j]);
        double z = b2;
        for (int j = 0; j < 3; ++j) z += w2[j] * h[j];
        return {h, sigmoid(z)};
    }

    void train_one(const Vec& x, double target, double lr) {
        auto [h, prediction] = forward(x);
        const double delta_out = prediction - target; // BCE + sigmoid derivative
        Vec delta_hidden(3);
        for (int j = 0; j < 3; ++j)
            delta_hidden[j] = delta_out * w2[j] * h[j] * (1.0 - h[j]);
        for (int j = 0; j < 3; ++j) w2[j] -= lr * delta_out * h[j];
        b2 -= lr * delta_out;
        for (int j = 0; j < 3; ++j) {
            w1[j][0] -= lr * delta_hidden[j] * x[0];
            w1[j][1] -= lr * delta_hidden[j] * x[1];
            b1[j] -= lr * delta_hidden[j];
        }
    }
};

int main() {
    const std::vector<Vec> x{{0,0}, {0,1}, {1,0}, {1,1}};
    const Vec y{0,1,1,0};
    MLP net;
    std::mt19937 rng(42);
    std::vector<int> order{0,1,2,3};
    const double lr = 0.8;
    for (int epoch = 0; epoch < 30000; ++epoch) {
        std::shuffle(order.begin(), order.end(), rng);
        for (int i : order) net.train_one(x[i], y[i], lr);
    }
    std::cout << std::fixed << std::setprecision(4);
    for (int i = 0; i < 4; ++i) {
        const double p = net.forward(x[i]).second;
        std::cout << x[i][0] << " XOR " << x[i][1] << " -> " << p
                  << " (class " << (p >= 0.5) << ")\n";
    }
}
