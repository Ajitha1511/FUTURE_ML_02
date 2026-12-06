
import pandas as pd
import re
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

# Project folders
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "customer_support_tickets.csv"
MODEL_DIR = BASE_DIR / "models"
SCREENSHOT_DIR = BASE_DIR / "screenshots"

SCREENSHOT_DIR.mkdir(exist_ok=True)

print("Loading dataset...")

df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# Prepare ticket text
if "Ticket Subject" in df.columns:
    df["Ticket Subject"] = df["Ticket Subject"].fillna("").astype(str)
    df["ticket_text"] = (
        df["Ticket Subject"] + " " +
        df["Ticket Description"].fillna("").astype(str)
    )
else:
    df["ticket_text"] = df["Ticket Description"].fillna("").astype(str)

# Clean text
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

df["clean_text"] = df["ticket_text"].apply(clean_text)

# Function to evaluate and plot a model
def evaluate_model(target_column, model_filename, model_name):

    print("\nEvaluating", model_name, "model...")

    X = df["clean_text"]
    y = df[target_column].astype(str).str.strip()

    valid = y.ne("") & X.ne("")
    X = X[valid]
    y = y[valid]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Load trained model
    model_path = MODEL_DIR / model_filename
    model = joblib.load(model_path)

    # Predict
    predictions = model.predict(X_test)

    # Evaluation
    accuracy = accuracy_score(y_test, predictions)

    print("\n==========", model_name, "==========")
    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("\nClassification Report:")
    print(classification_report(y_test, predictions, zero_division=0))

    # Confusion matrix
    labels = model.named_steps["classifier"].classes_

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=labels
    )

    print("Confusion Matrix:")
    print(matrix)

    # Plot confusion matrix
    plt.figure(figsize=(9, 6))

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels
    )

    plt.title(model_name + " Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.tight_layout()

    # Save image
    image_name = model_filename.replace(".pkl", "_confusion_matrix.png")
    image_path = SCREENSHOT_DIR / image_name

    plt.savefig(image_path, dpi=300)
    plt.close()

    print("Confusion matrix saved:", image_path)


# Evaluate both models
evaluate_model(
    "Ticket Type",
    "category_model.pkl",
    "Ticket Category"
)

evaluate_model(
    "Ticket Priority",
    "priority_model.pkl",
    "Ticket Priority"
)

print("\nBoth confusion matrices generated successfully!")
