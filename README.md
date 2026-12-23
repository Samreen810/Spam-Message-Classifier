# SMS Spam Message Classifier

A beginner-friendly supervised machine learning project that predicts whether an SMS message is **SPAM** or **NOT SPAM (HAM)**.

## Machine learning concepts used

- Supervised learning: the model learns from messages already labelled as `spam` or `ham`.
- Text preprocessing and feature extraction.
- TF-IDF: converts message text into numerical features.
- Multinomial Naive Bayes: classifies messages using the learned word patterns.
- Train/test split and model evaluation.
- Accuracy, precision, recall, F1-score, and confusion matrix.

## Dataset

This project uses the public **SMS Spam Collection** dataset from the UCI Machine Learning Repository. The dataset is downloaded automatically the first time you run `main.py`, so an internet connection is needed for the first run.

The dataset contains SMS messages labelled:
- `ham` — a normal, non-spam message.
- `spam` — an unwanted or fraudulent promotional message.

## Project structure

```text
Spam_Message_Classifier/
│
├── data/
│   └── (dataset downloads here automatically)
├── main.py
├── predict.py
├── requirements.txt
└── README.md
```

After training, the project also creates:
- `spam_classifier.joblib` — saved trained model.
- `confusion_matrix.png` — model evaluation chart.

## How to run in VS Code

1. Download and extract this project ZIP.
2. Open the extracted `Spam_Message_Classifier` folder in VS Code.
3. Open the VS Code terminal: **Terminal → New Terminal**.
4. (Recommended) Create and activate a virtual environment:

   Windows:
   ```bash
   python -m venv venv
   venv\\Scripts\\activate
   ```

5. Install the required libraries:
   ```bash
   pip install -r requirements.txt
   ```

6. Train and evaluate the model:
   ```bash
   python main.py
   ```

7. Test your own messages:
   ```bash
   python predict.py
   ```

## Example messages to enter

Normal message:
```text
Hey, are we still meeting for lunch today?
```

Potential spam message:
```text
Congratulations! You have won a free prize. Claim your reward now!
```

Type `exit` to close the prediction program.

## Important note

This is an educational project. A prediction is not guaranteed to be correct, and the model should not be used as the only method for detecting scams or protecting personal information.
