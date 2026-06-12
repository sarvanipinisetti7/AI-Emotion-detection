import pandas as pd
import re
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# -----------------------------
# Load Dataset
# -----------------------------
print("Loading dataset...")

df = pd.read_csv("tweet_emotions.csv")

print("\nDataset Loaded Successfully!")
print("Dataset Size:", len(df))

# -----------------------------
# Text Preprocessing
# -----------------------------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text

df["content"] = df["content"].apply(clean_text)

# -----------------------------
# Features and Labels
# -----------------------------
X = df["content"]
y = df["sentiment"]

print("\nSentiment Distribution:")
print(y.value_counts())

# -----------------------------
# Emotion Distribution Graph
# -----------------------------
plt.figure(figsize=(10, 5))
y.value_counts().plot(kind="bar")

plt.title("Emotion Distribution")
plt.xlabel("Emotion")
plt.ylabel("Number of Tweets")

plt.tight_layout()
plt.savefig("emotion_distribution.png")
plt.show()

print("\nEmotion Distribution Graph Saved Successfully!")
print("File Name: emotion_distribution.png")

# -----------------------------
# Train-Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# -----------------------------
# TF-IDF Vectorization
# -----------------------------
vectorizer = TfidfVectorizer(
    max_features=5000,
    stop_words="english"
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# -----------------------------
# Model Training
# -----------------------------
model = LogisticRegression(max_iter=1000)

model.fit(X_train_vec, y_train)

# -----------------------------
# Predictions
# -----------------------------
y_pred = model.predict(X_test_vec)

# -----------------------------
# Accuracy
# -----------------------------
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

# -----------------------------
# Classification Report
# -----------------------------
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# -----------------------------
# Confusion Matrix
# -----------------------------
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(10, 8))
sns.heatmap(cm, cmap="Blues")

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()

print("\nConfusion Matrix Saved Successfully!")
print("File Name: confusion_matrix.png")

# -----------------------------
# User Input Prediction
# -----------------------------
while True:

    user_text = input(
        "\nEnter a sentence (or type 'exit' to quit): "
    )

    if user_text.lower() == "exit":
        print("Program Ended.")
        break

    cleaned_text = clean_text(user_text)

    user_vector = vectorizer.transform([cleaned_text])

    prediction = model.predict(user_vector)

    print("Predicted Emotion:", prediction[0])