
import re
import sys
from pathlib import Path
from urllib.request import Request, urlopen
from io import BytesIO
from zipfile import ZipFile
from urllib.parse import urlparse

import joblib
import pandas as pd

import ai2_sender

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


# 1. File Paths

ROOT = Path(__file__).resolve().parent

DATA_FOLDER = ROOT / "data"

MODEL = ROOT / "models" / "url_model.pkl"

URL_PATTERN = re.compile(
    r"""(?:https?://|www\.)[^\s<>"'()]+""",
    re.I
)

# we only show reasons when the risk is more than 40%
REASON_THRESHOLD = 0.40

SHORTENERS = [
    "bit.ly", "tinyurl.com", "t.co", "goo.gl",
    "is.gd", "cutt.ly", "rb.gy", "ow.ly"
]

# real sites, but anyone can upload pages/files there
# scammers use them too so we don't trust them by default
USER_CONTENT_HOSTS = (
    "sites.google.com", "docs.google.com", "drive.google.com",
    "forms.gle", "firebaseapp.com", "web.app", "github.io",
    "000webhostapp.com", "blogspot.com", "wixsite.com", "weebly.com"
)

# signs in the website name that almost always mean a fake site
STRONG_SIGNS = (
    "brand_in_domain", "imitates_brand",
    "fake_trusted_domain", "has_punycode"
)

DOWNLOAD_FILES = (
    ".exe", ".zip", ".rar", ".apk", ".msi", ".scr", ".js"
)

REASON_TEXT = {
    "URL_IP": "The link uses numbers (an IP address) instead of a website name.",
    "URL_SHORTENER": "The link is shortened, so the real website is hidden.",
    "URL_NO_HTTPS": "The link is not secure (http instead of https).",
    "URL_AT_SIGN": "The link contains '@', which can hide the real website.",
    "URL_FAKE_GOV": "The website pretends to be a Saudi government or university website.",
    "URL_BRAND": "The website uses a company name, but not its official website.",
    "URL_IMITATION": "The website name imitates a known company.",
    "URL_RISKY_TLD": "The website ending is often used in phishing.",
    "URL_PUNYCODE": "The website uses hidden look-alike characters.",
    "URL_LOGIN_WORDS": "The link contains words like 'login' or 'verify'.",
    "URL_DOWNLOAD": "The link downloads a file.",
    "URL_PATTERN": "The link looks like known phishing links."
}


# 2. Find Latest URL Dataset



def current_url_dataset():

    files = sorted(
        DATA_FOLDER.glob("url_dataset*.csv"),
        key=lambda file: file.stat().st_mtime,
        reverse=True
    )

    if not files:
        raise FileNotFoundError(
            "No URL dataset found in data folder."
        )

    for file in files:
        try:
            columns = set(
                pd.read_csv(file, nrows=0)
                .columns.str.strip().str.lower()
            )

            if {"url", "type"}.issubset(columns):
                print("Selected URL dataset:", file.name)
                return file

        except (OSError, UnicodeError, pd.errors.ParserError):
            continue

    raise ValueError(
        "No valid URL dataset with 'url' and 'type' columns found."
    )

# 3. Extract URLs from Messages

def find_urls(text):

    results = []

    for match in URL_PATTERN.findall(
        str(text or "")
    ):

        url = match.rstrip(
            ".,;:!?]}"
        )

        if url.startswith("www."):
            url = "https://" + url

        if url not in results:
            results.append(url)

    return results


# 4. URL AI Prediction

def normalize_url(url):

    # remove "https://" and "www." so the AI looks at the
    # site and the path, not at how the link starts
    url = str(url or "").strip().lower()

    return re.sub(r"^https?://(www\.)?", "", url)


def url_reasons(url):

    # simple checks on the link text (we never open the link)
    host = urlparse(url).hostname or ""
    path = urlparse(url).path

    # check the site name using the same checks from AI 2
    domain = ai2_sender.check_domain(host)

    checks = {
        "URL_IP": re.fullmatch(r"[\d.]+", host),
        "URL_SHORTENER": host.removeprefix("www.") in SHORTENERS,
        "URL_NO_HTTPS": url.startswith("http://"),
        "URL_AT_SIGN": "@" in url,
        "URL_FAKE_GOV": domain["fake_trusted_domain"],
        "URL_BRAND": domain["brand_in_domain"],
        "URL_IMITATION": domain["imitates_brand"],
        "URL_RISKY_TLD": domain["risky_tld"],
        "URL_PUNYCODE": domain["has_punycode"],
        "URL_LOGIN_WORDS": re.search(
            r"login|signin|verify|account|password|update|secure", url
        ),
        "URL_DOWNLOAD": path.endswith(DOWNLOAD_FILES)
    }

    reasons = [code for code, found in checks.items() if found]

    return reasons or ["URL_PATTERN"]


def analyze(url):

    # gives back (risk, reasons)
    # example: (0.97, ["URL_BRAND", "URL_LOGIN_WORDS"])

    url = str(
        url or ""
    ).strip().lower()

    if not url:
        return None, []

    if not url.startswith(
        ("https://", "http://")
    ):

        url = "https://" + url

    # we only read the link text, we don't visit the site
    model = joblib.load(MODEL)

    phishing_index = list(
        model.classes_
    ).index(1)

    probability = float(model.predict_proba(
        [normalize_url(url)]
    )[0][phishing_index])

    # check the site name using the same checks from AI 2
    host = urlparse(url).hostname or ""
    domain = ai2_sender.check_domain(host)

    if domain["is_official"] and not host.endswith(USER_CONTENT_HOSTS):

        # it's the real website (like accounts.google.com or uqu.edu.sa)
        probability = min(probability, 0.05)

    elif any(domain[sign] for sign in STRONG_SIGNS):

        # the site copies a company or gov name
        # (like alinma-secure.com or moi-gov.sa.com)
        probability = max(probability, 0.85)

    elif re.fullmatch(r"[\d.]+", host):

        # just numbers (IP) instead of a real site name
        probability = max(probability, 0.70)

    reasons = []

    # say why the risk is high
    if probability > REASON_THRESHOLD:
        reasons = url_reasons(url)

    return probability, reasons


def predict(url):

    return analyze(url)[0]


# 5. Train URL AI

def train():

    print("Loading URL dataset...")

    data = pd.read_csv(
        current_url_dataset(),
        usecols=["url", "type"],
        keep_default_na=False
    )

    # clean the links the same way we do when predicting
    data["url"] = data["url"].map(normalize_url)

    # legitimate -> 0, phishing -> 1
    data["label"] = (
        data["type"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({
            "legitimate": 0,
            "phishing": 1
        })
    )

    # drop the broken rows
    data = data[
        data["label"].notna()
        & data["url"].str.len().between(5, 2048)
    ]

    # drop links that have both labels
    data = data[
        data.groupby("url")["label"]
        .transform("nunique")
        .eq(1)
    ]

    # drop repeated links
    data = data.drop_duplicates(
        subset=["url"]
    )

    print("Training records:", len(data))

    # 6. Split Dataset

    X_train, X_test, y_train, y_test = train_test_split(
        data["url"],
        data["label"].astype(int),
        test_size=0.2,
        random_state=42,
        stratify=data["label"]
    )

    # 7. Create URL AI Model

    model = Pipeline([

        (
            "tfidf",
            TfidfVectorizer(
                analyzer="char",
                ngram_range=(3, 5),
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

    # 8. Train and Evaluate Model

    print("\nTraining URL AI...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    print("\nURL AI Classification Report:")

    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    # 9. Save Model

    MODEL.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(model, MODEL)

    print("\nURL AI Model saved successfully!")


# 10. Add Additional Labeled URL Data

def expand_url_dataset():

    # careful: in the UCI file it's the opposite
    # 1 = legitimate, 0 = phishing

    source = (
        "https://archive.ics.uci.edu/static/public/967/"
        "phiusiil%2Bphishing%2Burl%2Bdataset.zip"
    )

    local_zip = DATA_FOLDER / "uci_phiusiil.zip"

    try:

        request = Request(
            source,
            headers={
                "User-Agent": "Mozilla/5.0"
            }
        )

        with urlopen(
            request,
            timeout=90
        ) as response:

            archive_bytes = response.read()

    except OSError as error:

        if not local_zip.exists():

            print(
                "Could not download UCI dataset:",
                error
            )

            print(
                "Save UCI ZIP as data/uci_phiusiil.zip"
            )

            return

        archive_bytes = local_zip.read_bytes()

    # 11. Read Additional Dataset

    with ZipFile(
        BytesIO(archive_bytes)
    ) as archive:

        csv_files = [
            name
            for name in archive.namelist()
            if name.lower().endswith(".csv")
            and "phiusiil" in name.lower()
        ]

        if not csv_files:
            raise ValueError(
                "UCI ZIP does not contain the expected CSV."
            )

        with archive.open(csv_files[0]) as csv_file:

            extra = pd.read_csv(
                csv_file,
                usecols=lambda col:
                    str(col).lower() in ("url", "label")
            )

    extra.columns = extra.columns.str.lower()

    if not {"url", "label"}.issubset(extra.columns):

        raise ValueError(
            "Expected URL and Label columns."
        )

    extra["type"] = pd.to_numeric(
        extra["label"],
        errors="coerce"
    ).map({
        1: "legitimate",
        0: "phishing"
    })

    extra = extra[["url", "type"]]

    # 12. Merge Both Datasets

    original = pd.read_csv(
        current_url_dataset(),
        usecols=["url", "type"]
    )

    combined = pd.concat(
        [original, extra],
        ignore_index=True
    )

    combined["url"] = (
        combined["url"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    combined["type"] = (
        combined["type"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    combined = combined[
        combined["type"].isin([
            "legitimate",
            "phishing"
        ])
        & combined["url"].str.len().between(5, 2048)
    ]

    # drop links with both labels
    combined = combined[
        combined.groupby("url")["type"]
        .transform("nunique")
        .eq(1)
    ]

    # drop repeated rows
    combined = combined.drop_duplicates(
        subset=["url"]
    )

    # 13. Save Expanded Dataset

    output = (
        DATA_FOLDER /
        f"url_dataset_{len(combined)}.csv"
    )

    combined.to_csv(
        output,
        index=False
    )

    print(
        f"Saved {len(combined):,} labeled URLs"
    )

    print("Dataset:", output.name)

    print(
        "Run: python ai3_url.py --train"
    )


# 14. Run Program

if __name__ == "__main__":

    if "--expand" in sys.argv:

        expand_url_dataset()

    elif "--train" in sys.argv:

        train()

    else:

        url = input("Enter URL: ")

        probability, reasons = analyze(url)

        if probability is None:

            print("URL Risk: N/A")

        else:

            print(
                f"URL Risk: {probability * 100:.0f}%"
            )

            for code in reasons:
                print("-", REASON_TEXT[code])
