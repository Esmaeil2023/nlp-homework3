"""
perceptron.py
-------------
A complete Perceptron text classifier built from scratch.
No external libraries used.
Labels: 1 = spam, -1 = normal
"""

# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────

dataset = [
    ("free money now", 1),
    ("win money now", 1),
    ("call me now", -1),
    ("let's meet now", -1)
]

# ─────────────────────────────────────────────────────────────────────────────
# Tokenization & Vocabulary
# ─────────────────────────────────────────────────────────────────────────────

def tokenize(text):
    """Converts a string into a list of lowercase tokens."""
    return text.lower().split()


def build_vocab(dataset):
    """Returns a dict mapping each word to a unique index."""
    vocab = {}
    for text, label in dataset:
        for token in tokenize(text):
            if token not in vocab:
                vocab[token] = len(vocab)  # assign next available index
    return vocab


vocab = build_vocab(dataset)
print("Vocab:", vocab)

# ─────────────────────────────────────────────────────────────────────────────
# Vectorize
# ─────────────────────────────────────────────────────────────────────────────

def vectorize(text):
    """
    Converts text into a binary bag-of-words vector.
    Each position corresponds to a word in the vocab.
    1 if the word is present, 0 otherwise.
    """
    tokens = tokenize(text)
    vector = [0] * len(vocab)
    for token in tokens:
        if token in vocab:
            vector[vocab[token]] = 1
    return vector


print("vectorize('free money'):", vectorize("free money"))

# ─────────────────────────────────────────────────────────────────────────────
# Initialize model
# ─────────────────────────────────────────────────────────────────────────────

w = [0.0] * len(vocab)  # one weight per word
b = 0.0                 # bias

# ─────────────────────────────────────────────────────────────────────────────
# Predict
# ─────────────────────────────────────────────────────────────────────────────

def predict(x):
    """
    Computes dot product of weights and input, adds bias,
    then applies sign function: returns 1 if score >= 0, else -1.
    """
    score = sum(w[i] * x[i] for i in range(len(x))) + b
    return 1 if score >= 0 else -1

# ─────────────────────────────────────────────────────────────────────────────
# Update
# ─────────────────────────────────────────────────────────────────────────────

def update(x, y):
    """
    Perceptron update rule:
    If prediction is wrong, nudge weights toward correct answer.
    w = w + y * x
    b = b + y
    """
    global w, b
    y_pred = predict(x)
    if y_pred != y:                          # only update on mistakes
        for i in range(len(w)):
            w[i] += y * x[i]
        b += y

# ─────────────────────────────────────────────────────────────────────────────
# Training loop
# ─────────────────────────────────────────────────────────────────────────────

epochs = 10
for epoch in range(epochs):
    errors = 0
    for text, label in dataset:
        x = vectorize(text)
        y_pred = predict(x)
        if y_pred != label:
            errors += 1
        update(x, label)
    print(f"Epoch {epoch + 1}: {errors} error(s)")

# ─────────────────────────────────────────────────────────────────────────────
# Test the model
# ─────────────────────────────────────────────────────────────────────────────

print("\n=== Predictions ===")
tests = ["free money", "call me", "meet now"]
for t in tests:
    x = vectorize(t)
    print(f"  {t} -> {predict(x)}")

# ─────────────────────────────────────────────────────────────────────────────
# Inspect weights
# ─────────────────────────────────────────────────────────────────────────────

print("\n=== Word Weights ===")
for word, i in vocab.items():
    print(f"  {word:15} {w[i]:+.1f}")

print("\nPositive weights (spam indicators):",
      [word for word, i in vocab.items() if w[i] > 0])
print("Negative weights (normal indicators):",
      [word for word, i in vocab.items() if w[i] < 0])