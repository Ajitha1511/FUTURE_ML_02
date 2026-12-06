
import pandas as pd
import re
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Project paths
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "customer_support_tickets.csv"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)

# Load dataset
print("Loading dataset...")

df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# Check required columns
required_columns = [
    "Ticket Description",
    "Ticket Type",
    "Ticket Priority"
]

for column in required_columns:
    if column not in df.columns:
        raise ValueError("Missing column: " + column)

# Clean missing values
df = df.dropna(
    subset=["Ticket Description", "Ticket Type", "Ticket Priority"]
).copy()

# Combine subject and description
if "Ticket Subject" in df.columns:
    df["Ticket Subject"] = df["Ticket Subject"].fillna("").astype(str)
    df["ticket_text"] = (
        df["Ticket Subject"] + " " +
        df["Ticket Description"].astype(str)
    )
else:
    df["ticket_text"] = df["Ticket Description"].astype(str)

# Text cleaning
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

df["clean_text"] = df["ticket_text"].apply(clean_text)

# Train and evaluate model
def train_model(target_column, model_filename, model_name):

    print("\nTraining", model_name, "model...")

    X = df["clean_text"]
    y = df[target_column].astype(str).str.strip()

    valid = y.ne("") & X.ne("")
    X = X[valid]
    y = y[valid]

    if y.nunique() < 2 or y.value_counts().min() < 2:
        raise ValueError(
            "Each class needs at least two examples for stratified splitting."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            stop_words="english",
            max_features=10000,
            ngram_range=(1, 2)
        )),
        ("classifier", LogisticRegression(
            max_iter=2000,
            class_weight="balanced"
        ))
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    # Evaluation
    accuracy = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(
        y_test, predictions, average="macro", zero_division=0
    )
    weighted_f1 = f1_score(
        y_test, predictions, average="weighted", zero_division=0
    )

    labels = model.named_steps["classifier"].classes_

    matrix = confusion_matrix(
        y_test, predictions, labels=labels
    )

    print("\n==========", model_name, "RESULTS ==========")
    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("Macro F1 Score:", round(macro_f1, 4))
    print("Weighted F1 Score:", round(weighted_f1, 4))

    print("\nClassification Report:")
    print(classification_report(
        y_test, predictions, zero_division=0
    ))

    print("\nConfusion Matrix:")
    print("Class labels:", list(labels))
    print(matrix)

    # Save model
    model_path = MODEL_DIR / model_filename
    joblib.dump(model, model_path)

    print("\nModel saved:", model_path)


# Train category model
train_model(
    "Ticket Type",
    "category_model.pkl",
    "Ticket Category"
)

# Train priority model
train_model(
    "Ticket Priority",
    "priority_model.pkl",
    "Ticket Priority"
)

print("\nBoth models trained successfully!")


