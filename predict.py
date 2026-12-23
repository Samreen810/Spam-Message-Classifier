from pathlib import Path
import joblib

MODEL_FILE = Path(__file__).resolve().parent / "spam_classifier.joblib"


def main():
    if not MODEL_FILE.exists():
        print("Trained model not found. First run: python main.py")
        return

    model = joblib.load(MODEL_FILE)
    print("SMS Spam Detector")
    print("Type a message to check it. Enter 'exit' to stop.\n")

    while True:
        message = input("Enter message: ").strip()
        if message.lower() == "exit":
            print("Goodbye!")
            break
        if not message:
            print("Please enter a message.")
            continue

        prediction = model.predict([message])[0]
        if prediction == "spam":
            print("Result: SPAM message\n")
        else:
            print("Result: NOT SPAM (HAM) message\n")


if __name__ == "__main__":
    main()
