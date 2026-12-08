# SMS Spam Detection Using ID3 Decision Tree and Naïve Bayes

A machine-learning mini project that classifies SMS messages as **spam** or **ham** (legitimate message) using two classifiers.

## Models
1. **ID3-style Decision Tree:** `DecisionTreeClassifier(criterion="entropy")` selects splits using information gain. Scikit-learn's implementation is an entropy-based decision tree, commonly used for an ID3-style model; it is not a hand-coded textbook ID3 implementation.
2. **Naïve Bayes:** `MultinomialNB`, a common classifier for word-count / TF-IDF text features.

## Dataset
The script downloads the public UCI SMS Spam Collection dataset when run. Internet access is required for the first run. The dataset contains labeled SMS messages.

## Features
- Loads and prepares the SMS dataset
- Converts text into TF-IDF features
- Splits data into training and testing sets
- Trains both models
- Prints accuracy, precision, recall, F1-score, and confusion matrices
- Predicts the class of a user-entered message using both models

## Requirements
- Python 3.8+
- pandas
- scikit-learn

Install dependencies:
```bash
pip install -r requirements.txt
```

## Run
```bash
python sms_spam_detection.py
```

## Dataset source
UCI Machine Learning Repository — SMS Spam Collection:
https://archive.ics.uci.edu/dataset/228/sms+spam+collection

## Important note
The dataset is downloaded from the UCI archive by the script. If the download URL changes or your network blocks it, download the dataset manually from the UCI page and place `SMSSpamCollection` in this project folder.
