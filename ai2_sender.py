
import re
import sys
from pathlib import Path
from email.utils import parseaddr

import joblib
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# 1. File Paths

ROOT = Path(__file__).resolve().parent

DATA = ROOT / "data" / "sender_dataset.csv"

MODEL = ROOT / "models" / "sender_model.pkl"


# 2. General Patterns

# if a safe domain shows up 30 times or more in our data, we count it as official
MIN_OFFICIAL_ROWS = 30

# words scammers like to stick next to a brand name
# (like paypal-verify.com or amazonhelp.com)
SUSPICIOUS_WORDS = [
    "verify",
    "verification",
    "secure",
    "security",
    "account",
    "login",
    "update",
    "confirm",
    "billing",
    "support",
    "help",
    "service"
]

# free email sites, anyone can make an account here
FREE_PROVIDERS = [
    "gmail.com",
    "yahoo.com",
    "hotmail.com",
    "outlook.com",
    "aol.com",
    "icloud.com",
    "mail.ru",
    "proton.me"
]

# endings we saw a lot in phishing domains
RISKY_TLDS = [
    ".xyz", ".top", ".tk", ".ml", ".ga",
    ".cf", ".gq", ".click", ".buzz", ".ru",
    # cheap endings we also see a lot in spam (like modersford.shop)
    ".bid", ".shop", ".store", ".online", ".site",
    ".icu", ".cfd", ".sbs", ".lol", ".rest",
    ".monster", ".fun", ".live", ".win", ".loan"
]

# numbers/letters people use to fake a real letter
# example: paypa1 -> paypal, amaz0n -> amazon
LOOKALIKE_CHARACTERS = {
    "0": "o",
    "1": "l",
    "3": "e",
    "4": "a",
    "5": "s",
    "7": "t",
    "rn": "m",
    "vv": "w"
}

# only real government and uni sites can get .gov.sa / .edu.sa
# so we trust them (like moi.gov.sa)
TRUSTED_SUFFIXES = [
    ".gov.sa",
    ".edu.sa"
]

# endings that have two parts, without this list
# "alrajhi-bank.com.sa" would give us "com" as the name
TWO_PART_TLDS = [
    ".com.sa",
    ".net.sa",
    ".org.sa",
    ".edu.sa",
    ".gov.sa",
    ".med.sa"
]

FEATURE_COLUMNS = [
    "is_official",
    "fake_trusted_domain",
    "brand_in_domain",
    "imitates_brand",
    "brand_distance",
    "free_mail_brand",
    "risky_tld",
    "domain_digits",
    "hyphens",
    "subdomains",
    "has_punycode",
    "suspicious_word",
    "looks_random"
]


# 3. Clean Sender Address

def clean_sender(sender):

    sender = parseaddr(
        str(sender or "")
    )[1].strip().lower()

    if not re.fullmatch(
        r"[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}",
        sender
    ):
        return None

    if len(sender) > 254:
        return None

    return sender


# 4. Helper Functions

def replace_lookalikes(text):

    # put the real letters back (0 -> o, 1 -> l ...)
    for fake, real in LOOKALIKE_CHARACTERS.items():
        text = text.replace(fake, real)

    return text


def edit_distance(a, b):

    # counts how many small edits we need to go from a to b
    # (add a letter, remove one, change one, or swap two next to each other)

    d = [
        [i + j if i * j == 0 else 0 for j in range(len(b) + 1)]
        for i in range(len(a) + 1)
    ]

    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):

            cost = 0 if a[i - 1] == b[j - 1] else 1

            d[i][j] = min(
                d[i - 1][j] + 1,         # delete
                d[i][j - 1] + 1,         # insert
                d[i - 1][j - 1] + cost   # replace
            )

            # swap case, like dhl -> hdl
            if (
                i > 1 and j > 1
                and a[i - 1] == b[j - 2]
                and a[i - 2] == b[j - 1]
            ):
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)

    return d[-1][-1]


def looks_random(text):

    # real names are words people can read
    # scam senders often use random junk like "u83s6f3uv986n3" or "lrkopdcdvs"
    text = re.sub(r"[^a-z0-9]", "", text)

    if len(text) < 8:
        return False

    digits = sum(c.isdigit() for c in text)
    letters = len(text) - digits
    vowels = sum(c in "aeiouy" for c in text)

    # how many times it jumps between a letter and a number (a8b2c9 -> many)
    jumps = sum(
        a.isdigit() != b.isdigit()
        for a, b in zip(text, text[1:])
    )

    # letters and numbers mixed together
    if digits >= 2 and jumps >= 3:
        return True

    # almost no vowels, nobody can read it
    if letters >= 8 and vowels / letters < 0.15:
        return True

    # 6 consonants in a row (like "pdcdvs")
    if re.search(r"[bcdfghjklmnpqrstvwxz]{6,}", text):
        return True

    return False


def get_domain_name(domain):

    # cut the ending (.com, .com.sa ...) and keep the main name
    for tld in TWO_PART_TLDS:
        if domain.endswith(tld):
            return domain[:-len(tld)].split(".")[-1]

    return domain.rsplit(".", 1)[0].split(".")[-1]


# 5. Learn Official Domains From Dataset

def learn_official_domains(data):

    # official domain = safe domain (label 0) that repeats a lot in the data
    # we get something like {"paypal.com": "paypal", "amazon.sa": "amazon"}
    # a company can have more than one (amazon.com and amazon.sa)

    counts = data.loc[
        data["label"] == 0, "domain"
    ].value_counts()

    official = counts[counts >= MIN_OFFICIAL_ROWS].index

    # skip gmail and the others, they are not companies
    return {
        domain: get_domain_name(domain)
        for domain in official
        if domain not in FREE_PROVIDERS
    }


# 6. Extract Sender Features

def domain_features(domain, official_domains):

    name = get_domain_name(domain)

    # same name but without - and without the number tricks
    plain_name = replace_lookalikes(name).replace("-", "")
    raw_name = name.replace("-", "")

    parts = re.split(r"[-.]", replace_lookalikes(domain))

    is_official = (
        any(domain.endswith(s) for s in TRUSTED_SUFFIXES)
        or any(
            domain == official or domain.endswith("." + official)
            for official in official_domains
        )
    )

    features = {
        "is_official": int(is_official),
        "fake_trusted_domain": 0,
        "brand_in_domain": 0,
        "imitates_brand": 0,
        "brand_distance": 5,
        "nearest_brand": "",

        "risky_tld": int(
            any(domain.endswith(t) for t in RISKY_TLDS)
        ),
        "domain_digits": sum(c.isdigit() for c in name),
        "hyphens": domain.count("-"),
        "subdomains": max(0, domain.count(".") - 1),
        "has_punycode": int("xn--" in domain),
        "suspicious_word": int(
            any(word in name for word in SUSPICIOUS_WORDS)
        ),

        # any part of the domain looks random
        # (u83s6f3uv986n3.com or abc.lrkopdcdvs.bid)
        "random_domain": int(any(
            looks_random(part)
            for part in domain.split(".")[:-1]
        ))
    }

    if is_official:
        return features

    # fake gov or uni domain, like moi-gov.sa.com
    features["fake_trusted_domain"] = int(any(
        suffix.strip(".") in domain.replace("-", ".")
        for suffix in TRUSTED_SUFFIXES
    ))

    for brand in sorted(set(official_domains.values())):

        # brand name used in a domain that is not the real one
        # like paypal.net, paypal-verify.com, amazonhelp.com, dhlsecure.com
        # also alrajhi-verify.com (it has most of "alrajhibank")
        if (
            brand in parts
            or (len(brand) >= 5 and brand in plain_name)
            or any(
                plain_name in (brand + word, word + brand)
                for word in SUSPICIOUS_WORDS
            )
            or any(
                len(p) >= 5
                and brand.startswith(p)
                and len(p) >= 0.6 * len(brand)
                for p in parts
            )
        ):
            features["brand_in_domain"] = 1
            features["nearest_brand"] = brand
            features["brand_distance"] = 0
            break

        # how close is this name to the brand?
        distance = min(
            edit_distance(plain_name, brand),
            edit_distance(raw_name, brand),
            5
        )

        if distance >= features["brand_distance"]:
            continue

        # 3 letter brands (sab, dhl) are close to normal words like "lab"
        # so we only count clear tricks: swapped letters (hdl),
        # a doubled letter (ddhl) or a number (1bm)
        if len(brand) <= 3 and not (
            sorted(raw_name) == sorted(brand)
            or re.sub(r"(.)\1", r"\1", raw_name) == brand
            or any(c.isdigit() for c in raw_name)
        ):
            continue

        features["brand_distance"] = distance
        features["nearest_brand"] = brand

        allowed_changes = 1 if len(brand) <= 4 else 2

        features["imitates_brand"] = int(
            distance <= allowed_changes
        )

    return features


def extract_features(addresses, official_domains):

    rows = []

    # same domain = same result, so we save it and don't redo the work
    cache = {}

    for sender in addresses:

        local, domain = sender.rsplit("@", 1)

        if domain not in cache:
            cache[domain] = domain_features(
                domain, official_domains
            )

        row = dict(cache[domain])

        # gmail (or similar) pretending to be a company
        # like paypal.support@gmail.com
        row["free_mail_brand"] = int(
            domain in FREE_PROVIDERS
            and any(
                len(brand) >= 3 and brand in replace_lookalikes(local)
                for brand in sorted(set(official_domains.values()))
            )
        )

        # the part before @ is random too, like
        # 6aa9890085c8fd37b187e857-927@...
        row["looks_random"] = int(
            row["random_domain"] or looks_random(local)
        )

        rows.append(row)

    return pd.DataFrame(rows)


# 7. Create Sender AI Model

def create_model():

    model = Pipeline([

        ("numbers", StandardScaler()),

        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=42
            )
        )
    ])

    return model


# 8. Sender AI Prediction

# we only show reasons when the risk is more than 40%
REASON_THRESHOLD = 0.40

# feature -> reason code we show to the user
REASON_FEATURES = {
    "fake_trusted_domain": "SENDER_FAKE_GOV",
    "brand_in_domain": "SENDER_BRAND",
    "imitates_brand": "SENDER_IMITATION",
    "free_mail_brand": "SENDER_FREE_MAIL",
    "risky_tld": "SENDER_RISKY_TLD",
    "has_punycode": "SENDER_PUNYCODE",
    "suspicious_word": "SENDER_TRUST_WORD",
    "looks_random": "SENDER_RANDOM"
}

REASON_TEXT = {
    "SENDER_FAKE_GOV": "The sender pretends to be a Saudi government or university domain.",
    "SENDER_BRAND": "The sender uses a company name, but not its official domain.",
    "SENDER_IMITATION": "The sender domain imitates a known company name.",
    "SENDER_FREE_MAIL": "The sender claims to be a company but uses a free email service.",
    "SENDER_RISKY_TLD": "The sender domain ending is often used in phishing.",
    "SENDER_PUNYCODE": "The sender domain uses hidden look-alike characters.",
    "SENDER_TRUST_WORD": "The sender domain uses a trust word such as 'verify' or 'support'.",
    "SENDER_RANDOM": "The sender address looks random, real companies use clear names.",
    "SENDER_PATTERN": "The sender address looks like known phishing addresses.",
    "SENDER_UNSUPPORTED": "Domain not supported: the AI was not trained on this domain, so the sender risk is not calculated."
}

# if we find one of these, we can still judge a domain
# even if it was never in our data
KNOWN_SIGNS = [
    "is_official",
    "fake_trusted_domain",
    "brand_in_domain",
    "imitates_brand",
    "free_mail_brand",
    "looks_random",
    "risky_tld"
]


def analyze(sender):

    # gives back (risk, reasons)
    # for example (0.99, ["SENDER_BRAND", "SENDER_TRUST_WORD"])

    sender = clean_sender(sender)

    if sender is None:
        return None, []

    saved = joblib.load(MODEL)

    row = extract_features(
        [sender],
        saved["official_domains"]
    )

    domain = sender.rsplit("@", 1)[1]

    # we never saw this domain and there is no sign to go on
    # so we don't guess, we just say it's not supported
    is_supported = (
        domain in saved.get("known_domains", set())
        or any(row[sign].iloc[0] for sign in KNOWN_SIGNS)
    )

    if not is_supported:
        return None, ["SENDER_UNSUPPORTED"]

    model = saved["model"]

    phishing_index = list(
        model.classes_
    ).index(1)

    probability = float(model.predict_proba(
        row[FEATURE_COLUMNS]
    )[0][phishing_index])

    reasons = []

    # say why the risk is high
    if probability > REASON_THRESHOLD:

        reasons = [
            code
            for feature, code in REASON_FEATURES.items()
            if row[feature].iloc[0]
        ]

        if not reasons:
            reasons = ["SENDER_PATTERN"]

    return probability, reasons


def predict(sender):

    return analyze(sender)[0]


def check_domain(domain):

    # AI 3 uses this to check the website name in a link
    official_domains = joblib.load(MODEL)["official_domains"]

    return domain_features(domain, official_domains)


# 9. Train Sender AI

def train():

    print("Loading sender dataset...")

    data = pd.read_csv(
        DATA,
        usecols=["sender", "label"],
        keep_default_na=False
    )

    # clean the emails first
    data["sender"] = data["sender"].map(
        clean_sender
    )

    # make sure labels are numbers
    data["label"] = pd.to_numeric(
        data["label"],
        errors="coerce"
    )

    # drop the broken rows
    data = data[
        data["sender"].notna()
        & data["label"].isin([0, 1])
    ].copy()

    # get the domain from the address
    data["domain"] = (
        data["sender"]
        .str.rsplit("@", n=1)
        .str[-1]
    )

    # drop addresses that have both labels
    data = data[
        data.groupby("sender")["label"]
        .transform("nunique")
        .eq(1)
    ]

    # drop repeated addresses
    data = data.drop_duplicates(
        subset=["sender"]
    ).reset_index(drop=True)

    print("Training records:", len(data))

    # 10. Split Dataset

    train_data, test_data = train_test_split(
        data,
        test_size=0.2,
        random_state=42,
        stratify=data["label"]
    )

    # 11. Train and Evaluate Model

    # we learn official domains from the training part only
    # (so the test stays fair)
    official_domains = learn_official_domains(
        train_data
    )

    print(
        "Official domains learned:",
        len(official_domains)
    )

    print("\nExtracting sender features...")

    X_train = extract_features(
        train_data["sender"], official_domains
    )[FEATURE_COLUMNS]

    X_test = extract_features(
        test_data["sender"], official_domains
    )[FEATURE_COLUMNS]

    print("\nTraining Sender AI...")

    model = create_model()

    model.fit(X_train, train_data["label"])

    predictions = model.predict(X_test)

    print("\nSender AI Classification Report:")

    print(
        classification_report(
            test_data["label"],
            predictions,
            digits=4,
            zero_division=0
        )
    )

    # 12. Train Final Sender AI

    print("Training Final Sender AI on all records...")

    official_domains = learn_official_domains(data)

    X = extract_features(
        data["sender"], official_domains
    )[FEATURE_COLUMNS]

    final_model = create_model()

    final_model.fit(X, data["label"])

    # 13. Save Model

    MODEL.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # save the model + the official domains it learned
    joblib.dump(
        {
            "model": final_model,
            "official_domains": official_domains,

            # every domain it saw while training
            "known_domains": set(data["domain"])
        },
        MODEL
    )

    print("\nSender AI Model saved successfully!")

    print("Model location:", MODEL)


# 14. Run Program

if __name__ == "__main__":

    if "--train" in sys.argv:

        train()

    else:

        sender = input(
            "Enter sender email address: "
        )

        probability, reasons = analyze(sender)

        if "SENDER_UNSUPPORTED" in reasons:

            print("Sender Risk: Not calculated (domain not supported)")

        elif probability is None:

            print("Invalid sender email address.")

        else:

            print(
                f"Sender Risk: {probability * 100:.0f}%"
            )

            for code in reasons:
                print("-", REASON_TEXT[code])
