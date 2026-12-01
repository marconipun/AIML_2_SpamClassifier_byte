from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data" / "SMSSpamCollection"
MODEL_DIR = ROOT / "models"
PLOTS_DIR = ROOT / "plots"
LABELS = ["ham", "spam"]


def load_messages():
    """Load the labelled SMS messages and remove duplicates before splitting."""
    rows = []

    with DATA_FILE.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                label, message = line.rstrip("\r\n").split("\t", 1)
                rows.append((label.strip().lower(), message.strip()))

    messages = pd.DataFrame(rows, columns=["label", "message"])
    print(f"Raw messages: {len(messages)}")

    valid_rows = messages["label"].isin(LABELS) & messages["message"].ne("")
    messages = messages.loc[valid_rows].copy()

    # Use a normalised key to detect copies while preserving the original text.
    messages["key"] = messages["message"].str.lower().str.split().str.join(" ")

    # Exclude texts with conflicting labels, then keep one copy of each text.
    label_counts = messages.groupby("key")["label"].transform("nunique")
    messages = messages.loc[label_counts.eq(1)].drop_duplicates("key")

    print(f"Messages after cleaning: {len(messages)}")
    return messages


def save_evaluation_plots(y_test, predictions):
    """Create both images using predictions from the held-out test set."""
    PLOTS_DIR.mkdir(exist_ok=True)

    scores = {
        "Overall accuracy": accuracy_score(y_test, predictions),
        "Spam precision": precision_score(
            y_test, predictions, pos_label="spam", zero_division=0
        ),
        "Spam recall": recall_score(
            y_test, predictions, pos_label="spam", zero_division=0
        ),
        "Spam F1": f1_score(
            y_test, predictions, pos_label="spam", zero_division=0
        ),
    }

    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    bars = ax.barh(list(scores.keys()), list(scores.values()), color="#2563eb")
    ax.bar_label(
        bars,
        labels=[f"{score:.1%}" for score in scores.values()],
        padding=5,
    )
    ax.invert_yaxis()
    ax.set_xlim(0, 1.15)
    ax.set_xticks(
        [0, 0.25, 0.5, 0.75, 1],
        ["0%", "25%", "50%", "75%", "100%"],
    )
    ax.set_title(f"SMS classifier performance on {len(y_test)} test messages")
    fig.savefig(PLOTS_DIR / "metrics.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4.5), constrained_layout=True)
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        predictions,
        labels=LABELS,
        cmap="Blues",
        colorbar=False,
        values_format="d",
        ax=ax,
    )
    ax.set_title("SMS classifier confusion matrix")
    fig.savefig(PLOTS_DIR / "confusion_matrix.png", dpi=200)
    plt.close(fig)


def main():
    messages = load_messages()

    # Keep 20% for testing, with similar spam proportions in both sets.
    X_train, X_test, y_train, y_test = train_test_split(
        messages["message"],
        messages["label"],
        test_size=0.2,
        random_state=42,
        stratify=messages["label"],
    )
    print(f"Training messages: {len(X_train)} | Test messages: {len(X_test)}")

    # Fit TF-IDF only on training data. Saving the pipeline lets us predict
    # directly from raw SMS text later.
    model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", MultinomialNB(alpha=0.1)),
    ])
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print("\nClassification report")
    print(classification_report(
        y_test, predictions, labels=LABELS, digits=3, zero_division=0
    ))

    print("Confusion matrix (rows = actual, columns = predicted)")
    print("Label order:", LABELS)
    print(confusion_matrix(y_test, predictions, labels=LABELS))

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_DIR / "spam_classifier.joblib")
    save_evaluation_plots(y_test, predictions)

    print("\nSaved models/spam_classifier.joblib")
    print("Saved plots/metrics.png")
    print("Saved plots/confusion_matrix.png")


if __name__ == "__main__":
    main()