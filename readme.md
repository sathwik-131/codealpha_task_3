# 🛒 Amazon Reviews Sentiment Analysis

### NLP-Based Customer Review Analysis using VADER Sentiment Analysis

An NLP-based sentiment analysis project that analyzes Amazon customer reviews to classify text into **positive, negative, and neutral sentiment**, while extracting patterns from review ratings and textual feedback.

This project was completed as **Task 3 of the CodeAlpha Data Analytics Internship**.

---

## 📌 Project Overview

Customer reviews contain valuable information about how users perceive products and services.

Manually analyzing thousands of reviews is difficult, so this project applies **Natural Language Processing (NLP)** techniques to automatically process and classify customer feedback.

The pipeline:

```text
Amazon Reviews
      ↓
Text Preprocessing
      ↓
VADER Sentiment Analysis
      ↓
Sentiment Classification
      ↓
Positive / Neutral / Negative
      ↓
Statistical Analysis
      ↓
Visualizations
      ↓
Business Insights
```

---

# ✨ Features

### 🧹 Text Preprocessing

The project processes raw review text before sentiment analysis.

### 😊 Sentiment Classification

VADER is used to calculate sentiment scores and classify reviews into:

* Positive
* Neutral
* Negative

### 📊 Sentiment Distribution

Visualizes the distribution of customer sentiment across the dataset.

### ⭐ Rating Distribution

Analyzes how customer ratings are distributed.

### ☁️ Word Clouds

Generates separate word clouds to identify frequently occurring words in:

* Positive reviews
* Negative reviews

### 📈 Correlation Analysis

Generates a correlation heatmap to explore relationships between numerical features.

### 📁 Processed Dataset Export

The pipeline exports categorized and processed review data for further analysis.

---

# 🧠 NLP Pipeline

```text
Raw Review
    ↓
Text Cleaning
    ↓
Token / Text Processing
    ↓
VADER Sentiment Scoring
    ↓
Compound Sentiment Score
    ↓
Classification
    ↓
Positive / Neutral / Negative
```

VADER produces sentiment scores that are used to determine the final sentiment category.

---

# 📊 Outputs

The project generates multiple analysis outputs.

### CSV Outputs

```text
sentiment_results.csv
positive_reviews.csv
negative_reviews.csv
neutral_reviews.csv
top_positive_words.csv
top_negative_words.csv
```

### Visualizations

```text
Sentiment Distribution
Rating Distribution
Compound Score Histogram
Correlation Heatmap
Positive Word Cloud
Negative Word Cloud
```

These outputs allow both numerical and visual exploration of customer sentiment.

---

# 🛠️ Tech Stack

| Technology | Purpose                   |
| ---------- | ------------------------- |
| Python     | Core programming          |
| Pandas     | Data processing           |
| Matplotlib | Visualization             |
| Seaborn    | Statistical visualization |
| NLTK       | NLP processing            |
| VADER      | Sentiment analysis        |
| WordCloud  | Text visualization        |

The repository includes a `requirements.txt` file containing the project dependencies.

---

# 📂 Project Structure

```text
codealpha_task_3/
│
├── amazon_sentiment_analysis.py
├── amazonbtw.csv
├── requirements.txt
├── readme.md
│
├── outputs/
│   ├── sentiment_results.csv
│   ├── positive_reviews.csv
│   ├── negative_reviews.csv
│   ├── neutral_reviews.csv
│   ├── top_positive_words.csv
│   └── top_negative_words.csv
│
└── plots/
    ├── Sentiment Distribution
    ├── Rating Distribution
    ├── Compound Score Histogram
    ├── Correlation Heatmap
    ├── Positive Word Cloud
    └── Negative Word Cloud
```

The repository currently contains the analysis script, dataset, output directory, plots directory, requirements file, and README.

---

# 🚀 Getting Started

## 1. Clone the repository

```bash
git clone https://github.com/sathwik-131/codealpha_task_3.git
cd codealpha_task_3
```

## 2. Install dependencies

```bash
pip install -r requirements.txt
```

Or:

```bash
pip install pandas matplotlib seaborn nltk wordcloud
```

## 3. Run the project

```bash
python amazon_sentiment_analysis.py
```

The script processes the review dataset, performs sentiment analysis, generates visualizations, and exports the analysis results.

---

# 📈 Analysis Areas

The project examines:

### Sentiment

How customer reviews are distributed across positive, neutral, and negative categories.

### Ratings

How review ratings relate to customer sentiment.

### Review Language

Which words frequently appear in positive and negative customer feedback.

### Customer Feedback Patterns

Textual patterns that can help identify common themes in customer experiences.

---

# 💼 Potential Business Applications

A sentiment-analysis pipeline like this can be extended for:

* Customer feedback monitoring
* Product review analysis
* Brand perception analysis
* Customer experience analysis
* Complaint identification
* Product quality monitoring
* Automated review summarization
* Customer-support analytics

---

# 🧠 Skills Demonstrated

* Natural Language Processing
* Sentiment Analysis
* Text preprocessing
* VADER sentiment scoring
* Data cleaning
* Feature extraction
* Exploratory data analysis
* Data visualization
* Business insight generation
* Automated output generation

---

# 🔮 Future Improvements

This project can be extended beyond lexicon-based sentiment analysis with modern NLP techniques.

### Machine Learning

Train models such as:

* Logistic Regression
* Naive Bayes
* SVM
* Random Forest

### Transformer Models

Experiment with:

* BERT
* DistilBERT
* RoBERTa

### Aspect-Based Sentiment Analysis

Instead of simply identifying whether a review is positive or negative, identify sentiment toward specific aspects such as:

```text
Product Quality → Positive
Delivery → Negative
Packaging → Neutral
Price → Positive
```

### Generative AI

A future version could use LLMs to:

* Summarize customer feedback
* Extract common complaints
* Generate product insights
* Answer questions about reviews
* Build a RAG-based review assistant

---

# 📌 Internship Context

This project was completed as:

**CodeAlpha Data Analytics Internship — Task 3**

The project demonstrates practical application of Python, NLP, data processing, visualization, and sentiment analysis.

---

# 👨‍💻 Author

**Sathwik B**

B.Tech — Computer Science & Machine Learning

GitHub: [@sathwik-131](https://github.com/sathwik-131)

---

# 📌 Project Status

**Completed — NLP & Sentiment Analysis Project**
