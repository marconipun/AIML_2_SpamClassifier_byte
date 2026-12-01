# Spam SMS Classifier

Arithmatrix AI/ML Engineering Internship · Task 2

This Python project classifies an SMS message as `spam` or `ham` (legitimate). It uses TF-IDF to represent message text and Multinomial Naive Bayes to predict the label. On 1,032 held-out messages, the classifier achieved 98.3% accuracy and caught 114 of 128 spam messages.

## Try the saved model

Tested with Python 3.12.2. From Windows Command Prompt:

```cmd
git clone https://github.com/marconipun/AIML_2_SpamClassifier_byte.git
cd AIML_2_SpamClassifier_byte
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python predict.py "Can you send me the notes from today's lecture?"
```

Example output:

```text
ham  |  98.5% | Can you send me the notes from today's lecture?
```

The inference script loads `models/spam_classifier.joblib`, which contains both the fitted TF-IDF vectorizer and the classifier. The percentage is the model’s estimated probability for its predicted label.

To run all 10 example messages and save their predicted labels and confidence scores:

```cmd
python predict.py --examples
```

[View the 10 example predictions](reports/example_predictions.csv)

## Dataset and preprocessing

The [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) contains labelled SMS messages. The project loaded 5,574 raw messages from `data/SMSSpamCollection`: 4,827 ham and 747 spam.

1. Split each row at the first tab to separate its label from its message.
2. Trim whitespace, lowercase the labels, and keep non-empty messages labelled `ham` or `spam`.
3. Create a lowercase, whitespace-normalised key to identify repeated messages. Exclude keys with conflicting labels and keep one copy of each remaining message.
4. Split the 5,159 cleaned messages into 4,127 training messages and 1,032 test messages. A stratified 80/20 split preserved the class proportions, with `random_state=42` for reproducibility.
5. Fit the TF-IDF vectorizer and Multinomial Naive Bayes classifier (`alpha=0.1`) on the training set. Evaluate the fitted pipeline on the held-out test messages.

## Test results

| Metric | Result |
|---|---:|
| Overall accuracy | 98.3% |
| Spam precision | 96.6% |
| Spam recall | 89.1% |
| Spam F1-score | 0.927 |

| Actual label | Predicted ham | Predicted spam |
|---|---:|---:|
| Ham | 900 | 4 |
| Spam | 14 | 114 |

Of the 118 messages flagged as spam, 114 were actually spam. The more frequent error was missed spam: 14 spam messages passed through as legitimate, while 4 legitimate messages were flagged. These results describe performance on the SMS test set. Email performance was not evaluated.

![Test accuracy, spam precision, recall and F1-score](plots/metrics.png)

![Confusion matrix for the held-out SMS test set](plots/confusion_matrix.png)

## Reproduce the results

With the virtual environment active, run:

```cmd
python explore_data.py
python train_model.py
python predict.py --examples
```

`explore_data.py` prints the raw class counts and sample messages. `train_model.py` prints the test report and regenerates the saved model and both plots. `predict.py --examples` writes `reports/example_predictions.csv`.