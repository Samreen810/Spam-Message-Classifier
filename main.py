from pathlib import Path
import urllib.request
import zipfile

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    ConfusionMatrixDisplay
)
import joblib

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_FILE = DATA_DIR / "SMSSpamCollection"
MODEL_FILE = BASE_DIR / "spam_classifier.joblib"

DATA_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"


def download_dataset():
    """Download and extract the public UCI SMS Spam Collection dataset."""
    DATA_DIR.mkdir(exist_ok=True)
    zip_path = DATA_DIR / "sms_spam_collection.zip"
    print("Dataset not found. Downloading the UCI SMS Spam Collection...")
    urllib.request.urlretrieve(DATA_URL, zip_path)

    with zipfile.ZipFile(zip_path, "r") as archive:
        # The archive contains a file named SMSSpamCollection.
        member = next(
            (name for name in archive.namelist()
             if name.endswith("SMSSpamCollection")),
            None
        )
        if member is None:
            raise FileNotFoundError("Could not find SMSSpamCollection in the ZIP file.")
        with archive.open(member) as source, open(DATA_FILE, "wb") as target:
            target.write(source.read())

    zip_path.unlink(missing_ok=True)


def load_dataset():
    if not DATA_FILE.exists():
        download_dataset()

    data = pd.read_csv(
        DATA_FILE,
        sep="\t",
        header=None,
        names=["label", "message"],
        encoding="utf-8"
    )
    data = data.dropna()
    data["label"] = data["label"].str.strip().str.lower()
    data["message"] = data["message"].astype(str)
    data = data[data["label"].isin(["ham", "spam"])]
    return data


def main():
    data = load_dataset()
    print(f"\nTotal messages: {len(data)}")
    print("\nClass distribution:")
    print(data["label"].value_counts())

    X = data["message"]
    y = data["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            max_features=10000
        )),
        ("classifier", MultinomialNB())
    ])

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print("\nModel: TF-IDF + Multinomial Naive Bayes")
    print(f"Accuracy: {accuracy_score(y_test, predictions):.4f}")
    print("\nClassification report:")
    print(classification_report(y_test, predictions, zero_division=0))

    matrix = confusion_matrix(y_test, predictions, labels=["ham", "spam"])
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["Not Spam (Ham)", "Spam"]
    )
    display.plot(cmap="Blues", values_format="d")
    plt.title("Spam Message Classifier - Confusion Matrix")
    plt.tight_layout()
    plt.savefig(BASE_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    joblib.dump(model, MODEL_FILE)
    print(f"\nSaved trained model to: {MODEL_FILE}")
    print(f"Saved confusion matrix to: {BASE_DIR / 'confusion_matrix.png'}")
    print("\nRun 'python predict.py' to test your own message.")


if __name__ == "__main__":
    main()
