from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent

# Read each SMS and its label.
rows = []
with (ROOT / "data" / "SMSSpamCollection").open(encoding="utf-8") as file:
    for line in file:
        if line.strip():
            label, message = line.rstrip("\r\n").split("\t", 1)
            rows.append((label.strip().lower(), message.strip()))

df = pd.DataFrame(rows, columns=["label", "message"])
df = df[df["label"].isin(["ham", "spam"]) & df["message"].ne("")].copy()

# Remove repeated texts before splitting so copies cannot cross into the test set.
df["key"] = df["message"].str.lower().str.split().str.join(" ")
label_count = df.groupby("key")["label"].transform("nunique")
df = df[label_count.eq(1)].drop_duplicates("key")

X_train, X_test, y_train, y_test = train_test_split(
    df["message"],
    df["label"],
    test_size=0.2,
    stratify=df["label"],
    random_state=42,
)

# Save both steps together so the model can accept raw SMS text later.
model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", MultinomialNB(alpha=0.1)),
])
model.fit(X_train, y_train)
predictions = model.predict(X_test)

print(f"Training messages: {len(X_train)} | Test messages: {len(X_test)}")
print(classification_report(y_test, predictions, digits=3, zero_division=0))
print("Confusion matrix (rows = actual, columns = predicted; order = ham, spam)")
print(confusion_matrix(y_test, predictions, labels=["ham", "spam"]))

model_dir = ROOT / "models"
model_dir.mkdir(exist_ok=True)
joblib.dump(model, model_dir / "spam_classifier.joblib")
print("Saved models/spam_classifier.joblib")