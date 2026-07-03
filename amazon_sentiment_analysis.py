import os
import re
import sys
import math
from collections import Counter

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from nltk.sentiment import SentimentIntensityAnalyzer
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from wordcloud import WordCloud

DATASET_PATH = "amazonbtw.csv"
OUTPUT_DIR = "outputs"
PLOTS_DIR = "plots"

def ensure_dirs():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)

def download_nltk_resources():
    import nltk
    resources = ["vader_lexicon", "stopwords", "wordnet", "punkt"]
    for res in resources:
        try:
            nltk.data.find(f"tokenizers/{res}" if res == "punkt" else f"corpora/{res}" if res in ["stopwords", "wordnet"] else f"sentiment/{res}")
        except LookupError:
            nltk.download(res, quiet=True)

def get_review_column(df):
    for col in ["reviews.text", "reviewText", "text"]:
        if col in df.columns:
            return col
    for col in df.columns:
        if df[col].dtype == object:
            non_null_ratio = df[col].notna().mean()
            if non_null_ratio > 0.5:
                return col
    return None

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    tokens = text.split()
    stop_words = set(stopwords.words("english"))
    tokens = [t for t in tokens if t not in stop_words and len(t) > 2]
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(t) for t in tokens]
    return " ".join(tokens)

def classify_sentiment(compound):
    if compound >= 0.05:
        return "Positive"
    elif compound <= -0.05:
        return "Negative"
    return "Neutral"

def get_numeric_columns(df):
    return df.select_dtypes(include=["number"]).columns.tolist()

def save_csv(df, filename):
    path = os.path.join(OUTPUT_DIR, filename)
    df.to_csv(path, index=False)
    return path

def plot_sentiment_distribution(labels, title="Sentiment Distribution"):
    plt.figure(figsize=(8, 5))
    sns.countplot(x=labels, hue=labels, palette="viridis", order=["Positive", "Neutral", "Negative"], legend=False)
    plt.title(title)
    plt.xlabel("Sentiment")
    plt.ylabel("Count")
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "sentiment_distribution.png")
    plt.savefig(path, dpi=300)
    plt.close()
    return path

def plot_rating_distribution(ratings):
    plt.figure(figsize=(8, 5))
    sns.countplot(x=ratings, hue=ratings, palette="Blues_d", legend=False)
    plt.title("Rating Distribution")
    plt.xlabel("Rating")
    plt.ylabel("Count")
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "rating_distribution.png")
    plt.savefig(path, dpi=300)
    plt.close()
    return path

def plot_compound_histogram(compounds):
    plt.figure(figsize=(8, 5))
    plt.hist(compounds, bins=30, color="steelblue", edgecolor="black", alpha=0.85)
    plt.axvline(0.05, color="green", linestyle="--", label="Positive threshold (0.05)")
    plt.axvline(-0.05, color="red", linestyle="--", label="Negative threshold (-0.05)")
    plt.title("Compound Score Histogram")
    plt.xlabel("Compound Score")
    plt.ylabel("Frequency")
    plt.legend()
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "compound_histogram.png")
    plt.savefig(path, dpi=300)
    plt.close()
    return path

def plot_correlation_heatmap(df_numeric):
    plt.figure(figsize=(10, 8))
    corr = df_numeric.corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "correlation_heatmap.png")
    plt.savefig(path, dpi=300)
    plt.close()
    return path

def generate_wordcloud(text_series, title, filename):
    text = " ".join(text_series.dropna().astype(str).tolist())
    if not text.strip():
        return None
    wc = WordCloud(width=800, height=400, background_color="white", colormap="viridis").generate(text)
    plt.figure(figsize=(10, 5))
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    plt.title(title)
    plt.tight_layout(pad=0)
    path = os.path.join(PLOTS_DIR, filename)
    plt.savefig(path, dpi=300)
    plt.close()
    return path

def main():
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    ensure_dirs()
    download_nltk_resources()

    df = pd.read_csv(DATASET_PATH)
    print(f"Loaded dataset with shape: {df.shape}")

    review_col = get_review_column(df)
    if review_col is None:
        print("Error: No suitable text column found.")
        sys.exit(1)
    print(f"Using review column: {review_col}")

    df["clean_text"] = df[review_col].apply(clean_text)

    sia = SentimentIntensityAnalyzer()
    df["compound"] = df["clean_text"].apply(lambda x: sia.polarity_scores(x)["compound"])
    df["sentiment"] = df["compound"].apply(classify_sentiment)

    rating_col = None
    for candidate in ["reviews.rating", "rating", "overall", "stars"]:
        if candidate in df.columns:
            rating_col = candidate
            break

    product_col = None
    for candidate in ["name", "product_name", "title", "productName"]:
        if candidate in df.columns:
            product_col = candidate
            break

    output_files = {}
    output_files["sentiment_results.csv"] = save_csv(df, "sentiment_results.csv")

    for sentiment_label in ["Positive", "Negative", "Neutral"]:
        subset = df[df["sentiment"] == sentiment_label]
        output_files[f"{sentiment_label.lower()}_reviews.csv"] = save_csv(
            subset, f"{sentiment_label.lower()}_reviews.csv"
        )

    def top_words(series, n=20):
        all_words = []
        for text in series.dropna().astype(str):
            all_words.extend(text.split())
        freq = Counter(all_words)
        return freq.most_common(n)

    pos_words = top_words(df[df["sentiment"] == "Positive"]["clean_text"])
    neg_words = top_words(df[df["sentiment"] == "Negative"]["clean_text"])

    pos_word_df = pd.DataFrame(pos_words, columns=["word", "frequency"])
    neg_word_df = pd.DataFrame(neg_words, columns=["word", "frequency"])
    output_files["top_positive_words.csv"] = save_csv(pos_word_df, "top_positive_words.csv")
    output_files["top_negative_words.csv"] = save_csv(neg_word_df, "top_negative_words.csv")

    plots = {}
    plots["sentiment_distribution.png"] = plot_sentiment_distribution(df["sentiment"])

    if rating_col is not None:
        df[rating_col] = pd.to_numeric(df[rating_col], errors="coerce")
        plots["rating_distribution.png"] = plot_rating_distribution(df[rating_col].dropna())

    plots["compound_histogram.png"] = plot_compound_histogram(df["compound"])

    numeric_cols = get_numeric_columns(df)
    if len(numeric_cols) >= 2:
        df_numeric = df[numeric_cols].copy()
        corr = df_numeric.corr()
        if not corr.empty and corr.shape[0] >= 2 and corr.shape[1] >= 2:
            plots["correlation_heatmap.png"] = plot_correlation_heatmap(df_numeric)

    pos_text = df[df["sentiment"] == "Positive"]["clean_text"]
    neg_text = df[df["sentiment"] == "Negative"]["clean_text"]
    pos_wc = generate_wordcloud(pos_text, "Positive Reviews Word Cloud", "wordcloud_positive.png")
    neg_wc = generate_wordcloud(neg_text, "Negative Reviews Word Cloud", "wordcloud_negative.png")
    if pos_wc:
        plots["wordcloud_positive.png"] = pos_wc
    if neg_wc:
        plots["wordcloud_negative.png"] = neg_wc

    total_reviews = len(df)
    pos_pct = len(df[df["sentiment"] == "Positive"]) / total_reviews * 100
    neg_pct = len(df[df["sentiment"] == "Negative"]) / total_reviews * 100
    neu_pct = len(df[df["sentiment"] == "Neutral"]) / total_reviews * 100
    avg_compound = df["compound"].mean()

    avg_rating = None
    if rating_col is not None:
        avg_rating = df[rating_col].mean()

    most_positive_product = None
    most_negative_product = None
    if product_col is not None:
        product_sentiment = df.groupby(product_col)["compound"].mean()
        if not product_sentiment.empty:
            most_positive_product = product_sentiment.idxmax()
            most_negative_product = product_sentiment.idxmin()

    most_freq_pos_word = pos_words[0][0] if pos_words else "N/A"
    most_freq_neg_word = neg_words[0][0] if neg_words else "N/A"

    vader_agreement = "N/A"
    if rating_col is not None:
        df_valid = df.dropna(subset=[rating_col, "compound"]).copy()
        df_valid["rating_val"] = df_valid[rating_col]
        df_valid["sentiment_label"] = df_valid["compound"].apply(classify_sentiment)
        df_valid["rating_sentiment"] = df_valid["rating_val"].apply(
            lambda x: "Positive" if x >= 4 else "Negative" if x <= 2 else "Neutral"
        )
        agreement = (df_valid["sentiment_label"] == df_valid["rating_sentiment"]).mean() * 100
        vader_agreement = f"{agreement:.2f}"

    majority = "POSITIVE" if pos_pct > neg_pct and pos_pct > neu_pct else "NEGATIVE" if neg_pct > pos_pct and neg_pct > neu_pct else "NEUTRAL"

    avg_rating_str = f"{avg_rating:.2f} ⭐" if avg_rating is not None and not math.isnan(avg_rating) else "N/A"
    most_pos_str = most_positive_product if most_positive_product is not None else "N/A"
    most_neg_str = most_negative_product if most_negative_product is not None else "N/A"

    dashboard = f"""
==============================================================
             AMAZON SENTIMENT ANALYSIS DASHBOARD
==============================================================
Dataset Size             : {total_reviews} Reviews
Positive Reviews         : {pos_pct:.2f} %
Negative Reviews         : {neg_pct:.2f} %
Neutral Reviews          : {neu_pct:.2f} %
Average Rating           : {avg_rating_str}
Average Compound Score   : {avg_compound:.2f}
Most Positive Product    : {most_pos_str}
Most Negative Product    : {most_neg_str}
Most Frequent Positive Word : {most_freq_pos_word}
Most Frequent Negative Word : {most_freq_neg_word}
VADER Agreement          : {vader_agreement} %
Overall Customer Opinion : {majority}
==============================================================
"""

    print(dashboard)

    print("Saved outputs:")
    for k, v in output_files.items():
        print(f"  - {v}")

    print("Saved plots:")
    for k, v in plots.items():
        print(f"  - {v}")

if __name__ == "__main__":
    main()