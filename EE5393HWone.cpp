#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using State = std::array<int, 3>;          // [A, B, C]
using Weights = std::array<double, 3>;     // [P(X1), P(X2), P(X3)]

// Compute P(Xk | state) where k in {1,2,3}
double getProbability(const State& s, int X) {
    const double a = static_cast<double>(s[0]);
    const double b = static_cast<double>(s[1]);
    const double c = static_cast<double>(s[2]);

    const double r1 = 0.5 * a * (a - 1.0) * b;
    const double r2 = a * c * (c - 1.0);
    const double r3 = 3.0 * c * b;

    const double denom = r1 + r2 + r3;
    if (denom <= 0.0) return 0.0; // guard against division-by-zero / invalid states

    if (X == 1) return r1 / denom;
    if (X == 2) return r2 / denom;
    return r3 / denom; // X == 3
}

// Apply stoichiometry update for a chosen reaction ("X1","X2","X3")
State setState(const State& s, int choiceIndex) {
    // choiceIndex: 0 -> X1, 1 -> X2, 2 -> X3
    State next = s;
    switch (choiceIndex) {
        case 0: // X1: [a-2, b-1, c+4]
            next = {s[0] - 2, s[1] - 1, s[2] + 4};
            break;
        case 1: // X2: [a-1, b+3, c-2]
            next = {s[0] - 1, s[1] + 3, s[2] - 2};
            break;
        case 2: // X3: [a+2, b-1, c-1]
            next = {s[0] + 2, s[1] - 1, s[2] - 1};
            break;
    }
    return next;
}

// Run 7 reaction events and return final probabilities [P(X1),P(X2),P(X3)]
Weights simulate(State state, std::mt19937& rng) {
    for (int step = 0; step < 7; ++step) {
        Weights w{
            getProbability(state, 1),
            getProbability(state, 2),
            getProbability(state, 3),
        };

        // If all probs are 0, break (invalid/degenerate)
        const double sum = w[0] + w[1] + w[2];
        if (sum <= 0.0) break;

        std::discrete_distribution<int> pick({w[0], w[1], w[2]});
        const int choice = pick(rng);
        state = setState(state, choice);
    }

    return Weights{
        getProbability(state, 1),
        getProbability(state, 2),
        getProbability(state, 3),
    };
}

std::string bar(double p, int width = 30) {
    // p in [0,1]
    int filled = static_cast<int>(std::round(p * width));
    if (filled < 0) filled = 0;
    if (filled > width) filled = width;
    return std::string(filled, '#') + std::string(width - filled, '.');
}

int main() {
    // Same initial conditions and trial count as the Python
    const State initial{9, 8, 7};
    const int numTrials = 1000;

    // RNG
    std::random_device rd;
    std::mt19937 rng(rd()); // for reproducible runs: std::mt19937 rng(12345);

    std::vector<Weights> results;
    results.reserve(numTrials);

    for (int i = 0; i < numTrials; ++i) {
        results.push_back(simulate(initial, rng));
    }

    // Mean
    Weights mean{0.0, 0.0, 0.0};
    for (const auto& r : results) {
        mean[0] += r[0];
        mean[1] += r[1];
        mean[2] += r[2];
    }
    mean[0] /= numTrials; mean[1] /= numTrials; mean[2] /= numTrials;

    // Variance (population) and stddev
    Weights var{0.0, 0.0, 0.0};
    for (const auto& r : results) {
        var[0] += (r[0] - mean[0]) * (r[0] - mean[0]);
        var[1] += (r[1] - mean[1]) * (r[1] - mean[1]);
        var[2] += (r[2] - mean[2]) * (r[2] - mean[2]);
    }
    var[0] /= numTrials; var[1] /= numTrials; var[2] /= numTrials;

    Weights sd{std::sqrt(var[0]), std::sqrt(var[1]), std::sqrt(var[2])};

    // ---- DIFFERENT OUTPUT FORMAT ----
    std::cout << "\n=== Monte Carlo CRN Summary (7 steps, " << numTrials << " trials) ===\n";
    std::cout << "Initial state: [A,B,C] = [" << initial[0] << "," << initial[1] << "," << initial[2] << "]\n\n";

    // Table header
    std::cout << std::left
              << std::setw(6)  << "Rxn"
              << std::setw(14) << "Mean(p)"
              << std::setw(14) << "StdDev"
              << std::setw(14) << "Var"
              << "Visual\n";
    std::cout << std::string(70, '-') << "\n";

    const std::array<std::string, 3> labels{"X1", "X2", "X3"};
    for (int i = 0; i < 3; ++i) {
        std::cout << std::left
                  << std::setw(6)  << labels[i]
                  << std::setw(14) << (std::to_string(mean[i] * 100.0).substr(0, 6) + "%")
                  << std::setw(14) << sd[i]
                  << std::setw(14) << var[i]
                  << bar(mean[i]) << "\n";
    }

    // Also print a compact CSV-like line (useful for copy/paste)
    std::cout << "\nCSV:\n";
    std::cout << "metric,X1,X2,X3\n";
    std::cout << "mean," << mean[0] << "," << mean[1] << "," << mean[2] << "\n";
    std::cout << "variance," << var[0] << "," << var[1] << "," << var[2] << "\n";
    std::cout << "stddev," << sd[0] << "," << sd[1] << "," << sd[2] << "\n\n";

    return 0;
}