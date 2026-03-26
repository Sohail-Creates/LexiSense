# LexiSense - N-gram Language Model Web Application

**Lab 5 NLP Project - N-gram Language Model**

Run: `streamlit run app.py` or `docker-compose up`

A professional-grade interactive web application demonstrating statistical N-gram language modeling, built with Python and Streamlit. This project showcases advanced NLP concepts including bigram probability calculations, multiple smoothing techniques, and perplexity evaluation metrics.

---

## 📋 Table of Contents

- [Features](#features)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
  - [Option 1: Docker (Recommended)](#option-1-docker-recommended)
  - [Option 2: Local Installation](#option-2-local-installation)
- [Technical Architecture](#technical-architecture)
- [Core Components](#core-components)
- [How to Use](#how-to-use)
- [Lab Concepts Mapping](#lab-concepts-mapping)
- [Smoothing Methods Explained](#smoothing-methods-explained)
- [Performance & Requirements](#performance--requirements)
- [Troubleshooting](#troubleshooting)

---

## ✨ Features

LexiSense provides an intuitive interface for exploring statistical language models:

- **Next Word Prediction**: Real-time word predictions with probability visualization
  - Live perplexity meter that updates as you type
  - Top 5 predictions displayed as interactive bar charts
  - Raw sentence probability calculation

- **Sentence Scorer**: Compare multiple sentences across all smoothing methods
  - Side-by-side perplexity comparison using grouped bar charts
  - Sentence quality scoring with color-coded indicators
  - Log-probability analysis

- **Model Comparison**: In-depth analysis of smoothing effectiveness
  - All four smoothing methods evaluated on a single sentence
  - Bigram probability breakdown table
  - Method-specific performance metrics

- **Corpus Explorer**: Interactive corpus statistics
  - Word frequency distribution charts (top 30 words)
  - Bigram frequency table with probability scores
  - Corpus metadata and vocabulary statistics

- **Interactive Corpus Selection**
  - Pre-loaded sample corpora: News, Cricket Commentary, Technology
  - Upload custom `.txt` files for model training
  - Real-time Add-k smoothing parameter adjustment (slider: 0.01 - 2.0)

- **Dark Mode Support**: Fully optimized for light and dark themes with proper color contrast

---

## 📁 Project Structure

```
lexisense/
├── app.py                  Main Streamlit web interface
├── ngram_model.py          N-gram builder and bigram engine
├── smoothing.py            LaplaceSmoother, AddKSmoother, BackoffModel
├── evaluator.py            Perplexity & model comparison
├── requirements.txt        Python dependencies
├── Dockerfile              Docker image configuration
├── docker-compose.yml      Docker Compose orchestration
├── .dockerignore           Docker build exclusions
├── .gitignore              Git version control exclusions
├── README.md               This file
└── corpora/
    ├── news.txt            Sample news articles corpus
    ├── cricket.txt         Sample cricket commentary corpus
    └── technology.txt      Sample technology articles corpus
```

---

## 🚀 Quick Start

### Option 1: Docker (Recommended)

**Requirements:**
- Docker and Docker Compose installed
- Internet connection

**Steps:**

```bash
# Navigate to project directory
cd lexisense

# Run the application
docker-compose up

# Access at http://localhost:8501
# Stop with: Ctrl+C or docker-compose down
```

**Why Docker?** No Python installation needed, consistent environment, automatic setup.

---

### Option 2: Local Installation

**Requirements:**
- Python 3.11+
- pip package manager

**Steps:**

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate    # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Download NLTK data (run once)
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"

# Run the application
streamlit run app.py
```

The app opens automatically at `http://localhost:8501`

---

## 🏗️ Technical Architecture

### Technology Stack

| Component | Technology | Version |
|-----------|-----------|---------|
| Frontend | Streamlit | 1.32.0+ |
| Visualization | Plotly | 5.18.0+ |
| NLP | NLTK | 3.8.1+ |
| Data | Pandas | 2.0.0+ |
| Container | Docker | Latest |
| Python | Python | 3.11+ |

---

## 🔧 Core Components

### 1. **NgramModel** (`ngram_model.py`)
Statistical language model engine.

**Key Methods:**
- `train(text)` - Build unigrams and bigrams
- `bigram_prob(w1, w2)` - Raw bigram probability
- `sentence_probability(sentence)` - Product of bigram probabilities
- `log_sentence_probability(sentence)` - Numerically stable log probability
- `predict_next_words(context, top_n)` - Top N word suggestions
- `get_stats()` - Corpus statistics

### 2. **Smoothing Methods** (`smoothing.py`)

#### LaplaceSmoother (Add-1)
Formula: P(w₂|w₁) = (count(w₁,w₂) + 1) / (count(w₁) + V)
- Simple, eliminates zero probabilities
- Better for teaching than production

#### AddKSmoother (Add-k)
Formula: P(w₂|w₁) = (count(w₁,w₂) + k) / (count(w₁) + k·V)
- Tunable parameter k ∈ [0.01, 2.0]
- Industry-standard smoothing technique

#### BackoffModel (Katz Backoff)
- Uses bigrams when available
- Falls back to unigrams: P(w₂) = count(w₂) / total_words
- Most linguistically motivated

### 3. **Evaluator** (`evaluator.py`)
Model assessment and comparison.

**Key Functions:**
- `compute_perplexity(sentence, model)` - Perplexity score
- `sentence_log_prob(sentence, model)` - Log probability
- `compare_all_models(sentence, model)` - Compare all methods

---

## 📖 How to Use

### Step 1: Load a Corpus
1. Select corpus from sidebar (News/Cricket/Technology/Upload)
2. Click "Load and Train"
3. Wait for training to complete

### Step 2: Choose Analysis Tab

**Tab 1: Next Word Prediction**
- Type a sentence
- See top 5 predictions with probabilities
- Watch perplexity meter update in real-time

**Tab 2: Sentence Scorer**
- Enter two sentences
- Compare perplexity across all 4 smoothing methods
- See grouped bar chart comparison

**Tab 3: Model Comparison**
- Analyze a sentence with all methods
- View bigram probability breakdown
- Understand method differences

**Tab 4: Corpus Explorer**
- Explore word frequency distribution
- View top bigrams with probabilities
- See corpus statistics

### Step 3: Adjust Parameters
- Use sidebar slider to change k value (0.01 - 2.0)
- Changes apply immediately

---

## 📚 Lab Concepts Mapping

| Step | Concept | Implementation |
|------|---------|-----------------|
| 3 | N-gram Building | Bigram generation |
| 4 | Frequency Counting | Unigram/bigram counts |
| 5 | Bigram Probability | P(w₂\|w₁) calculation |
| 6 | Sentence Probability | Product of bigrams |
| 7 | Log Probability | Sum of log(P) |
| 8 | Perplexity | Evaluation metric |
| 9 | Laplace Smoothing | Add-1 method |
| 10 | Add-k Smoothing | Tunable k |
| 11 | Backoff Model | Unigram fallback |
| 12 | Model Comparison | Side-by-side evaluation |

---

## 📊 Smoothing Methods Explained

**Laplace Smoothing (Add-1)**
- Adds 1 to all counts
- Simple but often over-smooths
- Good for teaching/small data

**Add-k Smoothing**
- Adds k to all counts (tunable parameter)
- Balances between raw MLE and Laplace
- Industry standard

**Backoff Model**
- Falls back to unigrams for unseen bigrams
- Linguistically principled
- Best for real applications

Use the "Sentence Scorer" tab to compare methods empirically.

---

## ⚙️ Performance

| Operation | Time |
|-----------|------|
| Load model | <1s |
| Train (50KB) | 2-5s |
| Predict word | <100ms |
| Calculate perplexity | <500ms |

**Docker image size:** ~300 MB  
**System requirements:** 512 MB RAM minimum

---

## 🐛 Troubleshooting

**Docker not found?**
- Install Docker Desktop from docker.com

**Port 8501 already in use?**
- Edit docker-compose.yml: change "8501:8501" to "8502:8501"

**NLTK data missing?**
- Run: `python -c "import nltk; nltk.download('punkt')"`

**App won't load?**
- Hard refresh browser (Ctrl+Shift+R)
- Clear browser cache
- Try different browser

---

## 👨‍🏫 For Educators

Perfect tool for teaching:
- N-gram probability theory
- Smoothing comparisons
- Perplexity evaluation
- Interactive learning

---

**Last Updated:** March 2026 | **Version:** 1.0 | **Status:** Production Ready ✅