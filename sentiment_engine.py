
import re
import torch
import streamlit as st
import pandas as pd
from transformers import pipeline


MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment-latest"

ASPECT_KEYWORDS = {
    "Battery": [
        "battery", "battery life", "backup", "charging", "charge",
        "charger", "drain"
    ],
    "Display": [
        "display", "screen", "brightness", "resolution", "touchscreen"
    ],
    "Camera": [
        "camera", "photo", "photos", "picture", "pictures",
        "video", "lens"
    ],
    "Performance": [
        "performance", "speed", "fast", "slow", "lag", "lagging",
        "processor", "ram", "gaming"
    ],
    "Build Quality": [
        "build", "quality", "material", "durable", "fragile",
        "design", "body"
    ],
    "Price": [
        "price", "cost", "value", "money", "expensive", "cheap",
        "worth"
    ]
}


# Load model only once
@st.cache_resource(show_spinner="Loading sentiment model...")
def load_sentiment_model():

    device = 0 if torch.cuda.is_available() else -1

    sentiment_pipeline = pipeline(
        "sentiment-analysis",
        model=MODEL_NAME,
        device=device
    )

    return sentiment_pipeline


def clean_review(text):

    if pd.isna(text):
        return ""

    text = str(text)

    text = re.sub(r"https?://\S+", "", text)

    text = re.sub(r"\s+", " ", text)

    return text.strip()


def normalize_sentiment(label):

    label = label.lower()

    if "positive" in label:
        return "Positive"

    if "negative" in label:
        return "Negative"

    if "neutral" in label:
        return "Neutral"

    return label.title()


def detect_aspects(review):

    review_lower = review.lower()

    detected = []

    for aspect, keywords in ASPECT_KEYWORDS.items():

        if any(keyword in review_lower for keyword in keywords):

            detected.append(aspect)

    return detected


def detect_authenticity(review):

    text = review.strip()

    reasons = []

    if len(text) < 15:
        reasons.append("Very short review")

    if len(text) > 3000:
        reasons.append("Unusually long review")

    words = text.lower().split()

    if len(words) >= 8:

        unique_words = set(words)

        if len(unique_words) / len(words) < 0.25:
            reasons.append("High word repetition")

    if re.search(r"(.)\1{5,}", text):
        reasons.append("Repeated characters")

    promotional_words = [
        "buy now",
        "click here",
        "limited offer",
        "best product ever",
        "100% guaranteed"
    ]

    if any(word in text.lower() for word in promotional_words):
        reasons.append("Promotional language")

    if text.count("!") >= 5:
        reasons.append("Excessive exclamation marks")

    if reasons:

        return {
            "authenticity": "Suspicious",
            "suspicious_reasons": ", ".join(reasons)
        }

    return {
        "authenticity": "Likely Genuine",
        "suspicious_reasons": "No suspicious patterns detected"
    }


def split_sentences(text):

    sentences = re.split(r"(?<=[.!?])\s+", text)

    return [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]


def analyze_reviews(reviews):

    reviews = [clean_review(review) for review in reviews]

    reviews = [review for review in reviews if review]

    if not reviews:

        return pd.DataFrame()

    sentiment_model = load_sentiment_model()

    # Bulk sentiment prediction
    predictions = sentiment_model(
        reviews,
        batch_size=8,
        truncation=True,
        max_length=128
    )

    results = []

    # Collect aspect sentences for batch prediction
    aspect_items = []

    for review_index, review in enumerate(reviews):

        sentences = split_sentences(review)

        detected_aspects = detect_aspects(review)

        for aspect in detected_aspects:

            keywords = ASPECT_KEYWORDS[aspect]

            matching_sentences = [
                sentence
                for sentence in sentences
                if any(
                    keyword in sentence.lower()
                    for keyword in keywords
                )
            ]

            if matching_sentences:

                aspect_items.append({
                    "review_index": review_index,
                    "aspect": aspect,
                    "text": " ".join(matching_sentences)
                })

    aspect_predictions = []

    if aspect_items:

        aspect_texts = [
            item["text"]
            for item in aspect_items
        ]

        aspect_predictions = sentiment_model(
            aspect_texts,
            batch_size=8,
            truncation=True,
            max_length=128
        )

    # Build aspect results for each review
    aspect_map = {}

    for item, prediction in zip(
        aspect_items,
        aspect_predictions
    ):

        aspect_map.setdefault(
            item["review_index"], {}
        )

        aspect_map[item["review_index"]][item["aspect"]] = (
            normalize_sentiment(prediction["label"])
        )

    for index, review in enumerate(reviews):

        prediction = predictions[index]

        sentiment = normalize_sentiment(
            prediction["label"]
        )

        confidence = round(
            float(prediction["score"]) * 100,
            2
        )

        authenticity_result = detect_authenticity(review)

        results.append({

            "review": review,

            "sentiment": sentiment,

            "confidence": confidence,

            "aspects": aspect_map.get(index, {}),

            "authenticity": authenticity_result["authenticity"],

            "suspicious_reasons": (
                authenticity_result["suspicious_reasons"]
            )

        })

    return pd.DataFrame(results)


def analyze_single_review(review):

    review = clean_review(review)

    if not review:

        return None

    result = analyze_reviews([review])

    if result.empty:

        return None

    return result.iloc[0].to_dict()
