"""
perceptron.py
-------------
Perceptron text classifier trained on IMDB 50k dataset.
No external libraries used.
Labels: 1 = positive, -1 = negative
"""

import random
import math

# ─────────────────────────────────────────────────────────────────────────────
# Load IMDB Dataset
# ─────────────────────────────────────────────────────────────────────────────

def load_imdb(filepath):
    dataset = []
    with open(filepath, encoding="utf-8") as f:
        next(f)  # skip header
        for line in f:
            parts = line.strip().rsplit(",", 1)
            if len(parts) == 2:
                text, label = parts[0], parts[1].strip()
                numeric = 1 if label == "positive" else -1
                dataset.append((text, numeric))
    return dataset

# ─────────────────────────────────────────────────────────────────────────────
# Tokenization & Vocabulary
# ─────────────────────────────────────────────────────────────────────────────

def tokenize(text):
    return text.lower().split()


def build_vocab(dataset):
    vocab = {}
    for text, label in dataset:
        for token in tokenize(text):
            if token not in vocab:
                vocab[token] = len(vocab)
    return vocab

# ─────────────────────────────────────────────────────────────────────────────
# Vectorize  (sparse dict to save memory on large vocab)
# ─────────────────────────────────────────────────────────────────────────────

def vectorize(text, vocab):
    tokens = tokenize(text)
    vector = {}
    for token in tokens:
        if token in vocab:
            vector[vocab[token]] = 1
    return vector

# ─────────────────────────────────────────────────────────────────────────────
# Train / Test Split  (80/20, seed=42 for reproducibility)
# ─────────────────────────────────────────────────────────────────────────────

def train_test_split(dataset, test_size=0.2, seed=42):
    data = list(dataset)
    random.seed(seed)
    random.shuffle(data)
    split = int(len(data) * (1 - test_size))
    return data[:split], data[split:]

# ─────────────────────────────────────────────────────────────────────────────
# Perceptron Model
# ─────────────────────────────────────────────────────────────────────────────

def predict(x, w, b):
    """Score = dot(w, x) + b. Returns +1 or -1."""
    score = sum(w.get(i, 0.0) * v for i, v in x.items()) + b
    return 1 if score >= 0 else -1


def update(x, y, w, b):
    """Update weights only on mistakes."""
    if predict(x, w, b) != y:
        for i, v in x.items():
            w[i] = w.get(i, 0.0) + y * v
        b += y
    return w, b


def train(train_set, vocab, epochs=10):
    w = {}
    b = 0.0
    for epoch in range(epochs):
        errors = 0
        for text, label in train_set:
            x = vectorize(text, vocab)
            if predict(x, w, b) != label:
                errors += 1
            w, b = update(x, label, w, b)
        print(f"  Epoch {epoch + 1:2d} | errors: {errors}")
    return w, b

# ─────────────────────────────────────────────────────────────────────────────
# Evaluation  (no libraries)
# ─────────────────────────────────────────────────────────────────────────────

def evaluate(test_set, vocab, w, b):
    y_true = [label for _, label in test_set]
    y_pred = [predict(vectorize(text, vocab), w, b) for text, _ in test_set]

    TP = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1  and yp == 1)
    FP = sum(1 for yt, yp in zip(y_true, y_pred) if yt == -1 and yp == 1)
    FN = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1  and yp == -1)
    TN = sum(1 for yt, yp in zip(y_true, y_pred) if yt == -1 and yp == -1)

    accuracy  = (TP + TN) / len(y_true)
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    recall    = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    print("\n=== Results ===")
    print(f"  Accuracy  : {accuracy:.4f}")
    print(f"  Precision : {precision:.4f}")
    print(f"  Recall    : {recall:.4f}")
    print(f"  F1 Score  : {f1:.4f}")
    print(f"\n  Confusion Matrix")
    print(f"  TP={TP}  FP={FP}  FN={FN}  TN={TN}")
    print(f"  Total errors: {FP + FN} / {len(y_true)}")

    return y_true, y_pred

# ─────────────────────────────────────────────────────────────────────────────
# Top word weights
# ─────────────────────────────────────────────────────────────────────────────

def top_words(vocab, w, n=10):
    idx_to_word = {idx: word for word, idx in vocab.items()}
    valid    = [(idx, weight) for idx, weight in w.items() if idx in idx_to_word]
    sorted_w = sorted(valid, key=lambda x: x[1], reverse=True)

    print("\n=== Top Word Weights ===")
    print("  POSITIVE signal words:")
    for idx, weight in sorted_w[:n]:
        print(f"    {idx_to_word[idx]:25s}  {weight:+.1f}")
    print("  NEGATIVE signal words:")
    for idx, weight in sorted_w[-n:]:
        print(f"    {idx_to_word[idx]:25s}  {weight:+.1f}")

# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import os
    filepath = "/Users/radio/Downloads/IMDB Dataset.csv"

    print("Loading IMDB dataset...")
    dataset = load_imdb(filepath)
    print(f"Total samples: {len(dataset)}")

    print("Splitting 80/20 (seed=42)...")
    train_set, test_set = train_test_split(dataset)
    print(f"Train: {len(train_set)}  |  Test: {len(test_set)}")

    print("\nBuilding vocabulary from training data...")
    vocab = build_vocab(train_set)
    print(f"Vocabulary size: {len(vocab)}")

    print("\nTraining Perceptron (10 epochs)...")
    w, b = train(train_set, vocab, epochs=10)

    evaluate(test_set, vocab, w, b)
    top_words(vocab, w)