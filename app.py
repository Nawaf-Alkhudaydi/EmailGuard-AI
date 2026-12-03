
from pathlib import Path

from flask import Flask, render_template, request, send_from_directory

import ai4_guidance


# 1. Website Settings

ROOT = Path(__file__).resolve().parent

# our html pages are in the same folder as app.py
app = Flask(
    __name__,
    template_folder=str(ROOT),
    static_folder=None
)

# reload the html files when we edit them
app.config["TEMPLATES_AUTO_RELOAD"] = True


# 2. Home Page (Email Form)

@app.route("/")
def home():

    return render_template("index.html")


@app.route("/style.css")
def style():

    # both pages use this css file
    return send_from_directory(ROOT, "style.css")


@app.route("/logo.png")
def logo():

    # the site logo (header + browser tab)
    return send_from_directory(ROOT, "logo.png")


# 3. Analyze Email and Show Results

@app.route("/analyze", methods=["POST"])
def analyze():

    # get the 3 inputs from the form
    url = request.form.get("url", "")
    sender = request.form.get("sender_email", "")
    message = request.form.get("message_text", "")

    # the 4 checkboxes (ticked = yes)
    answers = {
        question: request.form.get(question) == "yes"
        for question in ai4_guidance.USER_QUESTIONS
    }

    try:

        # run all 4 AIs
        result = ai4_guidance.analyze(
            subject="",
            message=message,
            sender=sender,
            url=url,
            answers=answers
        )

    except ValueError as error:

        return render_template(
            "result.html",
            error=str(error)
        )

    return render_template(
        "result.html",
        result=prepare_result(result)
    )


# 4. Prepare Results for the Page

def prepare_result(result):

    reason_text = {
        "message": ai4_guidance.ai1_message.REASON_TEXT,
        "sender": ai4_guidance.ai2_sender.REASON_TEXT,
        "url": ai4_guidance.ai3_url.REASON_TEXT
    }

    titles = {
        "message": ("Message AI", "✉"),
        "sender": ("Sender AI", "@"),
        "url": ("URL AI", "↗")
    }

    parts = []

    for name in ["message", "sender", "url"]:

        score = result["scores"][name]
        reasons = result["reasons"][name]

        parts.append({
            "title": titles[name][0],
            "icon": titles[name][1],
            "weight": round(ai4_guidance.WEIGHTS[name] * 100),
            "unsupported": "SENDER_UNSUPPORTED" in reasons,
            "percent": None if score is None else round(score * 100),
            "level": ai4_guidance.classify(score),
            "css": css_level(score),
            "reasons": [
                reason_text[name][code]
                for code in reasons
                if code != "SENDER_UNSUPPORTED"
            ]
        })

    return {
        "overall": round(result["overall"] * 100),
        "level": result["classification"],
        "css": css_level(result["overall"]),
        "parts": parts,

        # all 5 levels for the scale under the big number
        "scale": [
            {"name": name, "range": range_text, "css": css,
             "active": name == result["classification"]}
            for name, range_text, css in LEVEL_SCALE
        ],
        "risks": result["expected_risks"],
        "is_safe": result["is_safe"]
    }


# every level with its range and its color class
LEVEL_SCALE = [
    ("Normal", "0–19%", "level-normal"),
    ("Low Risk", "20–39%", "level-low"),
    ("Suspicious", "40–59%", "level-suspicious"),
    ("High Risk", "60–79%", "level-high"),
    ("Critical Risk", "80–100%", "level-critical")
]


def css_level(score):

    # css class for the risk color
    level = ai4_guidance.classify(score)

    for name, _, css in LEVEL_SCALE:
        if name == level:
            return css

    return "level-none"


# 5. Run Website

if __name__ == "__main__":

    print("Open the website: http://127.0.0.1:5000")

    app.run(debug=False)
