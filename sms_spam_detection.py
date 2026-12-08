from pathlib import Path
import urllib.request
import zipfile

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

DATA_URL = (
    "https://archive.ics.uci.edu/static/public/228/"
    "sms+spam+collection.zip"
)
BASE_DIR = Path(__file__).resolve().parent
ZIP_PATH = BASE_DIR / "sms_spam_collection.zip"
DATA_PATH = BASE_DIR / "SMSSpamCollection"


def download_dataset():
    if DATA_PATH.exists():
        return
    print("Downloading SMS Spam Collection dataset...")
    urllib.request.urlretrieve(DATA_URL, ZIP_PATH)
    with zipfile.ZipFile(ZIP_PATH, "r") as archive:
        # The UCI archive contains a file named SMSSpamCollection.
        member = next(
            (name for name in archive.namelist()
             if name.endswith("SMSSpamCollection")),
            None
        )
        if member is None:
            raise FileNotFoundError(
                "SMSSpamCollection was not found in the downloaded archive."
            )
        DATA_PATH.write_bytes(archive.read(member))
    print("Dataset downloaded successfully.")


def load_data():
    download_dataset()
    data = pd.read_csv(
        DATA_PATH,
        sep="\t",
        header=None,
        names=["label", "message"],
        encoding="utf-8",
    )
    data = data.dropna(subset=["label", "message"])
    data["label"] = data["label"].map({"ham": 0, "spam": 1})
    data = data.dropna(subset=["label"])
    data["label"] = data["label"].astype(int)
    return data


def evaluate_model(name, model, x_test, y_test):
    predictions = model.predict(x_test)
    print(f"\n===== {name} RESULTS =====")
    print(f"Accuracy : {accuracy_score(y_test, predictions):.4f}")
    print(f"Precision: {precision_score(y_test, predictions, zero_division=0):.4f}")
    print(f"Recall   : {recall_score(y_test, predictions, zero_division=0):.4f}")
    print(f"F1-score : {f1_score(y_test, predictions, zero_division=0):.4f}")
    print("Confusion matrix [ [TN, FP], [FN, TP] ]:")
    print(confusion_matrix(y_test, predictions))
    print("\nClassification report:")
    print(classification_report(
        y_test, predictions,
        target_names=["Ham", "Spam"],
        zero_division=0
    ))


def main():
    data = load_data()
    x_train, x_test, y_train, y_test = train_test_split(
        data["message"],
        data["label"],
        test_size=0.20,
        random_state=42,
        stratify=data["label"],
    )

    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        max_features=5000,
    )
    x_train_tfidf = vectorizer.fit_transform(x_train)
    x_test_tfidf = vectorizer.transform(x_test)

    # Entropy-based decision tree: ID3-style splitting by information gain.
    id3_tree = DecisionTreeClassifier(
        criterion="entropy",
        random_state=42,
    )
    id3_tree.fit(x_train_tfidf, y_train)

    naive_bayes = MultinomialNB()
    naive_bayes.fit(x_train_tfidf, y_train)

    evaluate_model("ID3-STYLE DECISION TREE", id3_tree, x_test_tfidf, y_test)
    evaluate_model("NAIVE BAYES", naive_bayes, x_test_tfidf, y_test)

    print("\n===== TEST YOUR OWN MESSAGE =====")
    message = input("Enter an SMS message: ").strip()
    if message:
        message_vector = vectorizer.transform([message])
        tree_result = id3_tree.predict(message_vector)[0]
        nb_result = naive_bayes.predict(message_vector)[0]
        print("Decision Tree:", "SPAM" if tree_result == 1 else "HAM")
        print("Naive Bayes  :", "SPAM" if nb_result == 1 else "HAM")
    else:
        print("No message entered; prediction skipped.")


if __name__ == "__main__":
    main()
