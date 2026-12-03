
import sys
from pathlib import Path

import joblib
import pandas as pd

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MultiLabelBinarizer

import ai1_message
import ai2_sender
import ai3_url


# 1. File Paths and Settings

ROOT = Path(__file__).resolve().parent

DATA = ROOT / "data" / "guidance.xlsx"

MODEL = ROOT / "models" / "guidance_model.pkl"

WEIGHTS = {
    "message": 0.30,
    "sender": 0.30,
    "url": 0.40
}

# questions we ask the user + the matching column in the excel file
USER_QUESTIONS = {
    "clicked": ("Have you opened the link? [y/N]: ", "Clicked Link"),
    "shared": ("Have you shared a password or code? [y/N]: ", "Shared Password"),
    "opened_file": ("Have you opened an attachment or downloaded a file? [y/N]: ", "Opened File"),
    "paid": ("Have you paid money or entered card details? [y/N]: ", "Sent Money")
}

# most dangerous risks go first
RISK_ORDER = [
    "SHARED", "PAID", "CLICKED", "OPENED_FILE", "GENERAL",
    "CREDENTIALS", "LINK", "PAYMENT", "LOGIN", "PERSONAL",
    "ATTACHMENT", "SENDER", "SUPPORT", "QR", "DELIVERY",
    "URGENCY", "PRIZE", "ROUTINE"
]


# 2. Classify Risk Level

# the 5 levels, each one starts from this percent
RISK_LEVELS = [
    (80, "Critical Risk"),
    (60, "High Risk"),
    (40, "Suspicious"),
    (20, "Low Risk"),
    (0, "Normal")
]


def classify(score):

    if score is None:
        return "Unavailable"

    # we use the rounded percent, same number the user sees
    percent = round(score * 100)

    for start, name in RISK_LEVELS:
        if percent >= start:
            return name


# 3. Calculate Overall Risk Score

def overall_score(scores):

    available = {
        name: value
        for name, value in scores.items()
        if value is not None
    }

    if not available:
        raise ValueError(
            "Enter a message, sender address, or URL."
        )

    # message 30% + sender 30% + url 40%
    # if something is missing we spread its weight on the rest
    weight_sum = sum(
        WEIGHTS[name]
        for name in available
    )

    weighted_sum = sum(
        WEIGHTS[name] * value
        for name, value in available.items()
    )

    return weighted_sum / weight_sum


# 4. Prepare Input for Guidance AI

def build_features(scores, reasons, answers):

    # we turn everything AI 4 knows into simple words
    # example: "message_high message_CREDENTIALS url_URL_BRAND clicked_yes"

    def level(value):

        if value is None:
            return "missing"

        if value < 0.20:
            return "low"

        if value <= 0.40:
            return "medium"

        return "high"

    words = []

    for name in ["message", "sender", "url"]:

        # risk level from each AI
        words.append(f"{name}_{level(scores[name])}")

        # reasons from each AI
        words += [f"{name}_{code}" for code in reasons[name]]

    words.append(f"overall_{level(overall_score(scores))}")

    # what the user answered
    for question, answer in answers.items():
        words.append(f"{question}_{'yes' if answer else 'no'}")

    return " ".join(words)


# 5. Read Training Examples from Excel

def read_examples():

    data = pd.read_excel(
        DATA,
        sheet_name="Training_Examples"
    ).fillna("")

    examples = []
    risk_labels = []

    def split(value):
        return [v.strip() for v in str(value).split("|") if v.strip()]

    for row in data.to_dict("records"):

        def score(column):
            value = str(row[column]).strip()
            return float(value) / 100 if value else None

        scores = {
            "message": score("Message Score %"),
            "sender": score("Sender Score %"),
            "url": score("URL Score %")
        }

        reasons = {
            "message": split(row["Message Reasons"]),
            "sender": split(row["Sender Reasons"]),
            "url": split(row["URL Reasons"])
        }

        answers = {
            question: str(row[column]).lower() == "yes"
            for question, (_, column) in USER_QUESTIONS.items()
        }

        examples.append(
            build_features(scores, reasons, answers)
        )

        risk_labels.append(split(row["Risk Codes"]))

    return examples, risk_labels


# 6. Train Guidance AI from Excel

def create_model():

    return Pipeline([

        # every word becomes a 0 or 1
        (
            "words",
            CountVectorizer(
                token_pattern=r"\S+",
                lowercase=False,
                binary=True
            )
        ),

        # one small yes/no model for each risk
        (
            "classifier",
            OneVsRestClassifier(
                LogisticRegression(
                    max_iter=1000,
                    C=3
                )
            )
        )
    ])


def train():

    print("Loading guidance examples from Excel...")

    examples, risk_labels = read_examples()

    # turn risk names into targets we can train on
    encoder = MultiLabelBinarizer()

    targets = encoder.fit_transform(risk_labels)

    X_train, X_test, y_train, y_test = train_test_split(
        examples,
        targets,
        test_size=0.20,
        random_state=42
    )

    print("\nTraining Guidance AI...")

    model = create_model()

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    print("Training examples:", len(examples))

    print(
        "Micro F1:",
        round(f1_score(y_test, predictions, average="micro"), 3)
    )

    print(
        "Exact match:",
        round((predictions == y_test).all(axis=1).mean(), 3)
    )

    # now train again on all examples for the final model
    model = create_model()

    model.fit(examples, targets)

    MODEL.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        {
            "model": model,
            "encoder": encoder
        },
        MODEL
    )

    print("\nGuidance AI Model saved successfully!")


# 7. Select Expected Risks

def select_risks(scores, reasons, answers):

    trained = joblib.load(MODEL)

    features = build_features(scores, reasons, answers)

    probabilities = trained["model"].predict_proba(
        [features]
    )[0]

    confidence = dict(zip(
        trained["encoder"].classes_,
        map(float, probabilities)
    ))

    # keep the risks the AI is sure enough about
    selected = [
        risk
        for risk, probability in confidence.items()
        if probability >= 0.35
    ]

    if not selected:
        selected = ["ROUTINE"]

    # sort them, most important first
    selected.sort(
        key=lambda risk: (
            RISK_ORDER.index(risk) if risk in RISK_ORDER else 99,
            -confidence[risk]
        )
    )

    return selected[:4]


# 8. Read Ordered Steps from Excel

def load_guidance(risk_codes):

    sheet = pd.read_excel(
        DATA,
        sheet_name="Risk_Steps"
    ).fillna("")

    recommendations = []

    for risk_code in risk_codes:

        rows = sheet[
            sheet["Risk Code"] == risk_code
        ].sort_values("Step Priority")

        if rows.empty:
            continue

        recommendations.append({

            "expected_risk": rows.iloc[0]["Expected Risk"],

            "problem_title": rows.iloc[0]["Problem Title"],

            "steps": [
                (row["Solution Title"], row["Solution Explanation"])
                for row in rows.to_dict("records")
            ]
        })

    return recommendations


# 9. Analyze Complete Email

def analyze(subject, message, sender, url="", answers=None):

    answers = answers or {q: False for q in USER_QUESTIONS}

    if not any([
        subject.strip(),
        message.strip(),
        sender.strip(),
        url.strip()
    ]):
        raise ValueError(
            "Please enter at least one email detail."
        )

    # find the links in the email
    urls = ai3_url.find_urls(
        " ".join([subject, message, url])
    )

    if url.strip() and not urls:
        urls = [url.strip()]

    urls = urls[:10]

    # run AI 1, 2 and 3
    # each one gives back (risk, reasons)
    message_risk, message_reasons = ai1_message.analyze(subject, message)

    sender_risk, sender_reasons = ai2_sender.analyze(sender)

    # if there are many links we take the worst one
    url_results = [ai3_url.analyze(link) for link in urls]

    url_risk, url_reasons = max(
        url_results,
        key=lambda result: result[0],
        default=(None, [])
    )

    scores = {
        "message": message_risk,
        "sender": sender_risk,
        "url": url_risk
    }

    reasons = {
        "message": message_reasons,
        "sender": sender_reasons,
        "url": url_reasons
    }

    overall = overall_score(scores)

    # AI 4 picks the risks
    risk_codes = select_risks(scores, reasons, answers)

    return {
        "scores": scores,
        "reasons": reasons,
        "overall": overall,
        "classification": classify(overall),
        "urls": urls,
        "expected_risks": load_guidance(risk_codes),

        # nothing found, so the steps are just tips for later
        "is_safe": risk_codes == ["ROUTINE"]
    }


# 10. Display Results and Safety Steps

def show(result):

    reason_text = {
        "message": ai1_message.REASON_TEXT,
        "sender": ai2_sender.REASON_TEXT,
        "url": ai3_url.REASON_TEXT
    }

    print("\n" + "=" * 60)
    print("          FOUR-AI PHISHING DETECTION")
    print("=" * 60)

    # score of each AI and why
    for name in ["message", "sender", "url"]:

        value = result["scores"][name]

        if "SENDER_UNSUPPORTED" in result["reasons"][name]:
            print(f"{name.title():8s} AI : Not calculated (domain not supported)")
            print(f"           - {reason_text[name]['SENDER_UNSUPPORTED']}")
            continue

        if value is None:
            print(f"{name.title():8s} AI : N/A")
            continue

        print(
            f"{name.title():8s} AI : "
            f"{value * 100:.0f}% ({classify(value)})"
        )

        for code in result["reasons"][name]:
            print(f"           - {reason_text[name][code]}")

    print("-" * 60)

    # only show the parts we actually used
    used = [
        f"{name.title()} {WEIGHTS[name] * 100:.0f}%"
        for name in ["message", "sender", "url"]
        if result["scores"][name] is not None
    ]

    print("FORMULA : " + " + ".join(used))

    if len(used) < 3:
        print("          (weights are rescaled to the available parts)")

    print(
        f'OVERALL : {result["overall"] * 100:.0f}% '
        f'({result["classification"]})'
    )

    if result["is_safe"]:

        print("\nNO WARNING SIGNS FOUND")

        print(
            "This email looks safe. These are general tips "
            "to stay safe with future emails."
        )

        for risk in result["expected_risks"]:
            for number, (title, explanation) in enumerate(risk["steps"], start=1):
                print(f"  {number}. {title}")
                print(f"     {explanation}")

        return

    print("\nEXPECTED RISKS AND SAFETY STEPS")

    for index, risk in enumerate(result["expected_risks"], start=1):

        print(f'\nExpected Risk {index}: {risk["expected_risk"]}')

        print(f'Problem: {risk["problem_title"]}')

        print("How to avoid this risk:")

        for number, (title, explanation) in enumerate(risk["steps"], start=1):
            print(f"  {number}. {title}")
            print(f"     {explanation}")

    print(
        "\nThese are experimental scores, "
        "not guaranteed phishing probabilities."
    )


# 11. Test with Example Emails

def demo():

    cases = [

        (
            "Account verification",
            "Please verify your password using this link immediately.",
            "security@alrajhi-verify.com",
            "http://alrajhi-verify.com/login",
            {"clicked": True, "shared": False, "opened_file": False, "paid": False}
        ),

        (
            "Team meeting",
            "Hello team, our meeting is tomorrow at 10 AM.",
            "s445006128@uqu.edu.sa",
            "",
            None
        )
    ]

    for subject, message, sender, url, answers in cases:

        show(analyze(subject, message, sender, url, answers))


# 12. Run Program

if __name__ == "__main__":

    if "--train" in sys.argv:

        train()

    elif "--demo" in sys.argv:

        demo()

    else:

        print("FOUR-AI PHISHING DETECTION SYSTEM")

        subject = input("Email subject: ")

        message = input("Email message: ")

        sender = input("Sender address: ")

        url = input("URL (optional): ")

        # ask what the user already did with the email
        answers = {
            question: input(text).strip().lower() == "y"
            for question, (text, _) in USER_QUESTIONS.items()
        }

        show(analyze(subject, message, sender, url, answers))
