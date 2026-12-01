from collections import Counter
from pathlib import Path

data_file = Path(__file__).parent / "data" / "SMSSpamCollection"
label_counts = Counter()
examples = {}

with data_file.open(encoding="utf-8") as file:
    for line in file:
        if line.strip():
            label, message = line.rstrip("\r\n").split("\t", 1)
            label_counts[label] += 1
            examples.setdefault(label, message)

print("Total messages:", sum(label_counts.values()))

for label in ("ham", "spam"):
    print(f"\n{label}: {label_counts[label]} messages")
    print("Example:", examples[label])