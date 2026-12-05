# GoModel 🧠⚡

A zero-dependency, from-scratch machine learning and neural network tutorial written in pure **Go (Golang)**. 

This repository demonstrates the core mathematical mechanics behind AI models—progressing from a single-layer Bigram language model to a Multi-Layer Perceptron (MLP) neural network—using only the Go standard library (`math`, `math/rand`, `bufio`, `os`, `strings`, `time`). No PyTorch, TensorFlow, or external C bindings required.

---

## 📂 Repository Structure

| File | Description | Architecture & Highlights |
| :--- | :--- | :--- |
| **`basic-main.go`** | **Bigram Language Model** | Trains a `27 × 27` weight matrix (729 parameters) on an embedded 25-name dataset using full-batch gradient descent to learn 1-character transition probabilities. |
| **`advance-main.go`** | **Character-Level Neural Network (MLP)** | Trains on 32,033 names (228,146 training examples) using **5-char context windows, 16D Embeddings, a 128-neuron Hidden Layer (`tanh`), Backpropagation, Kaiming Initialization, Cosine Learning Rate Decay, and Temperature Sampling**. |
| **`names.txt`** | **Training Dataset** | Dataset of 32,033 first names (sourced from Andrej Karpathy's *makemore*) used to train `advance-main.go`. |

---

## 🚀 Quick Start

### Prerequisites
* **Go 1.18+** installed on your machine.

### 1. Clone the Repository
```bash
git clone https://github.com
cd GoModel
```

### 2. Run the Basic Bigram Model
Trains in **~266ms** on 25 embedded names:
```bash
go run basic-main.go
```

### 3. Run the Advanced Neural Network
Trains in **~1m31s** on `names.txt` (228,146 examples) and generates 15 new names:
```bash
go run advance-main.go
```

---

## 📊 Actual Terminal Outputs

### Output 1: `basic-main.go` (1-Character Context Bigram Model)
Because `basic-main.go` only looks at 1 previous character on a small 25-name list, it trains in milliseconds and produces simple, experimental letter combinations:

```text
--- Training Started ---
Epoch     1 | Loss: 3.2943
Epoch  2000 | Loss: 1.7415
Epoch  4000 | Loss: 1.6870
Epoch  6000 | Loss: 1.6714
Epoch  8000 | Loss: 1.6642
Epoch 10000 | Loss: 1.6600
--- Training Finished in 266.660708ms ---

Generated Names:
1. wiammmelivia
2. eluch
3. s
4. ola
5. eliso
```

### Output 2: `advance-main.go` (5-Character Context MLP Neural Network)
Trained on all 32,033 names with a 128-neuron hidden layer and cosine learning rate decay, the network learns realistic phonetic rules and produces natural names (`della`, `jaydon`, `micole`, `brissia`):

```text
Loaded 228146 training examples (Context: 5 chars)
--- Training Optimized Neural Network ---
Step  5000 | Avg Loss: 2.3109 | LR: 0.0964
Step 10000 | Avg Loss: 2.1983 | LR: 0.0861
Step 15000 | Avg Loss: 2.1593 | LR: 0.0707
Step 20000 | Avg Loss: 2.1264 | LR: 0.0525
Step 25000 | Avg Loss: 2.1025 | LR: 0.0343
Step 30000 | Avg Loss: 2.0876 | LR: 0.0189
Step 35000 | Avg Loss: 2.0781 | LR: 0.0086
Step 40000 | Avg Loss: 2.0771 | LR: 0.0050
--- Finished in 1m31.67138775s ---

Generated Names (Temperature 0.85):
 1. soan
 2. sulo
 3. dorte
 4. micole
 5. shrie
 6. ketten
 7. fhoddin
 8. brissia
 9. kath
10. della
11. lupharren
12. radowian
13. petti
14. jaydon
15. aza
```

---

## 🔬 How It Works Under the Hood

Every AI model—from a simple bigram matrix to a modern Large Language Model (LLM)—relies on the exact same 4-step training loop implemented in this repo:

1. **Forward Pass:** Converts input characters into learned numerical vectors (**Embeddings**), passes them through weighted neural layers (`W1`, `b1`, `tanh`, `W2`, `b2`), and outputs probabilities via **Softmax**.
2. **Loss Calculation:** Measures how far the model's prediction was from the true next character using **Cross-Entropy Loss** (`-log(prob)`).
3. **Backward Pass (Backpropagation):** Uses calculus to trace the error backward through every layer and compute gradients (`dW2`, `dW1`, `dC`).
4. **Parameter Update:** Nudges every weight slightly in the opposite direction of the gradient using a **Cosine Annealing** learning rate schedule.

### Key Optimizations in `advance-main.go`
* **5-Character Sliding Context (`blockSize = 5`):** Looks at the 5 preceding characters to predict the next one, preventing run-on syllables.
* **Kaiming Initialization:** Scales initial weights by `(5/3) / sqrt(fanIn)` so `tanh` neurons stay active from step 1.
* **Mini-Batch Gradient Descent:** Trains across 40,000 steps with a batch size of 64 for smooth convergence across 228,146 examples.
* **Temperature Sampling (`0.85`):** Sharpens output probability distributions during inference for cleaner, natural-sounding names.

---

## 🗺️ Learning Roadmap (From Scratch to LLMs)

- [x] **Step 1:** Bigram Language Model & Gradient Descent (`basic-main.go`)
- [x] **Step 2:** Embeddings, Hidden Layers & Backpropagation (`advance-main.go`)
- [ ] **Step 3:** Train / Validation Split (evaluating generalization vs. memorization)
- [ ] **Step 4:** Self-Attention Mechanism (building a mini-Transformer in pure Go)
- [ ] **Step 5:** Model Serialization (saving and loading trained weights to disk)

---

## 🙏 Acknowledgments 
* Dataset (`names.txt`) sourced from [Andrej Karpathy's makemore](https://github.com) neural network series.

