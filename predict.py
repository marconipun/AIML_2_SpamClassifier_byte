import argparse
import csv
from pathlib import Path

import joblib


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "spam_classifier.joblib"

EXAMPLES = [
    "Are we still meeting outside the library at 4?",
    "Congratulations! You won a cash prize. Call now to claim your reward.",
    "I left the charger on your desk. See you tomorrow.",
    "FREE entry! Text WIN to 80080 for a chance to win a holiday.",
    "Can you pick up some milk on your way home?",
    "URGENT! Your number has been selected for a bonus. Reply CLAIM now.",
    "The lecture has moved to room 204 today.",
    "Winner! Call our prize hotline today to collect your voucher.",
    "Running ten minutes late. I will meet you at the station.",
    "Exclusive offer! Reply YES now to receive your free ringtone.",
]


def main():
    parser = argparse.ArgumentParser(description="Classify SMS messages as ham or spam.")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("message", nargs="?", help="An SMS message in quotes")
    inputs.add_argument("--examples", action="store_true", help="Save 10 example predictions")
    args = parser.parse_args()

    if args.message is not None and not args.message.strip():
        parser.error("Enter a message containing at least one character.")

    model = joblib.load(MODEL_PATH)
    messages = EXAMPLES if args.examples else [args.message]
    probabilities = model.predict_proba(messages)

    rows = []
    for message, scores in zip(messages, probabilities):
        best_index = scores.argmax()
        label = model.classes_[best_index]
        confidence = float(scores[best_index])

        print(f"{label:4} | {confidence:6.1%} | {message}")
        rows.append({
            "message": message,
            "predicted_label": label,
            "confidence": round(confidence, 6),
        })

    if args.examples:
        output_path = ROOT / "reports" / "example_predictions.csv"
        output_path.parent.mkdir(exist_ok=True)

        with output_path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(
                file, fieldnames=["message", "predicted_label", "confidence"]
            )
            writer.writeheader()
            writer.writerows(rows)

        print("\nSaved reports/example_predictions.csv")


if __name__ == "__main__":
    main()