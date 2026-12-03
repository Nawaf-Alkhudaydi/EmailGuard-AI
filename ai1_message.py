
import re
import sys
from pathlib import Path

import joblib
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


# 1. File Paths

ROOT = Path(__file__).resolve().parent

DATA = ROOT / "data" / "email_dataset_150k_enriched.csv"

MODEL = ROOT / "models" / "message_model.pkl"

URL_PATTERN = re.compile(
    r"(?:https?://|www\.)[^\s<>\"']+",
    re.I
)

# we only show reasons when the risk is more than 40%
REASON_THRESHOLD = 0.40

# reason code words that point to that kind of request
# same codes as the Risk Code column in guidance.xlsx
MESSAGE_REASONS = {
    "CREDENTIALS": r"passwords?|passcodes?|otp|one.time code|verification code|security code|pin",
    "LOGIN": r"log ?in|sign ?in|verify your account|confirm your account|unlock|suspended|reactivate",
    "PAYMENT": r"payments?|pay|invoices?|bank|card|transfer|refund|fees?|billing|wire",
    "PERSONAL": r"national id|id number|identification|identity|passport|date of birth|home address|iqama|personal details",
    "ATTACHMENT": r"attach\w*|download\w*|open the file|documents?|zip|exe",
    "SUPPORT": r"technician|tech support|remote access|virus|share your screen|call this number|helpdesk",
    "QR": r"qr",
    "DELIVERY": r"parcels?|packages?|shipments?|delivery|courier|redeliver\w*",
    "URGENCY": r"urgent\w*|immediate\w*|within \w+ (?:minutes?|hours?|days?)|deadline|right now|final notice|act now|expir\w*",
    "PRIZE": r"won|winners?|prizes?|rewards?|gifts?|lottery|congratulations"
}

REASON_TEXT = {
    "CREDENTIALS": "The message asks for a password.",
    "LOGIN": "The message asks you to sign in or confirm your account.",
    "PAYMENT": "The message asks for money or payment details.",
    "PERSONAL": "The message asks for personal information.",
    "ATTACHMENT": "The message asks you to open a file.",
    "SUPPORT": "The message pretends to be technical support.",
    "QR": "The message asks you to scan a QR code.",
    "DELIVERY": "The message talks about a parcel or delivery.",
    "URGENCY": "The message pressures you to act quickly.",
    "PRIZE": "The message offers a prize or reward.",
    "MESSAGE_PATTERN": "The wording is similar to known phishing emails."
}


# 2. Prepare Message Text

def clean_text(text):

    # swap links with the word LINK, AI 1 cares about the text
    # and AI 3 is the one that checks links

    return URL_PATTERN.sub(
        " LINK ",
        str(text)
    ).strip()


# 3. Message AI Prediction

def analyze(subject, body):

    # gives back (risk, reasons)
    # example: (0.92, ["CREDENTIALS", "URGENCY"])

    message = clean_text(
        f"{subject} {body}"
    )

    if not message:
        return None, []

    model = joblib.load(MODEL)

    phishing_index = list(
        model.classes_
    ).index(1)

    probability = float(model.predict_proba(
        [message]
    )[0][phishing_index])

    reasons = []

    # say why the risk is high
    if probability > REASON_THRESHOLD:

        reasons = [
            code
            for code, words in MESSAGE_REASONS.items()
            if re.search(rf"\b(?:{words})\b", message, re.I)
        ]

        if not reasons:
            reasons = ["MESSAGE_PATTERN"]

    return probability, reasons


def predict(subject, body):

    return analyze(subject, body)[0]


# 4. Train Message AI

def train():

    print("Loading message dataset...")

    data = pd.read_csv(
        DATA,
        usecols=[
            "subject",
            "body_plain",
            "label"
        ],
        keep_default_na=False
    )

    # put subject and body together
    data["message"] = (
        data["subject"].astype(str)
        + " " +
        data["body_plain"].astype(str)
    ).map(clean_text)

    # make sure labels are numbers
    data["label"] = pd.to_numeric(
        data["label"],
        errors="coerce"
    )

    # drop empty or broken rows
    data = data[
        data["message"].ne("")
        & data["label"].isin([0, 1])
    ]

    # drop messages that have both labels
    data = data[
        data.groupby("message")["label"]
        .transform("nunique")
        .eq(1)
    ]

    # drop repeated messages
    data = data.drop_duplicates(
        subset=["message"]
    )

    print("Training records:", len(data))

    # 5. Split Dataset

    X_train, X_test, y_train, y_test = train_test_split(
        data["message"],
        data["label"].astype(int),
        test_size=0.2,
        random_state=42,
        stratify=data["label"]
    )

    # 6. Create Message AI Model

    model = Pipeline([

        (
            "tfidf",
            TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=45000,
                min_df=3
            )
        ),

        (
            "classifier",
            SGDClassifier(
                loss="log_loss",
                max_iter=45,
                class_weight="balanced",
                random_state=42
            )
        )

    ])

    # 7. Train and Evaluate Model

    print("\nTraining Message AI...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    print("\nMessage AI Classification Report:")

    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    # 8. Save Model

    MODEL.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(model, MODEL)

    print("\nMessage AI Model saved successfully!")


# 9. Run Program

if __name__ == "__main__":

    if "--train" in sys.argv:

        train()

    else:

        subject = input("Enter email subject: ")

        body = input("Enter email message: ")

        probability, reasons = analyze(
            subject,
            body
        )

        if probability is None:

            print("No message text was provided.")

        else:

            print(
                f"Message Risk: {probability * 100:.0f}%"
            )

            for code in reasons:
                print("-", REASON_TEXT[code])
