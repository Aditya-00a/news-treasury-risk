# News-Based Treasury Risk Platform

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A comprehensive NLP-powered platform for analyzing financial news to identify and quantify risks relevant to treasury and fixed income portfolios.

![Risk Dashboard](outputs/risk_dashboard.png)

## 🎯 Project Overview

This platform processes financial news from multiple sources to provide:

- **Sentiment Analysis**: Financial-specific NLP sentiment scoring
- **Risk Categorization**: Classification into 6 key risk categories
- **Composite Scoring**: Weighted risk score aggregation
- **Signal Generation**: Automated risk alerts and signals
- **Executive Dashboard**: Visual risk reporting

## 📊 Risk Categories

| Category | Weight | Description |
|----------|--------|-------------|
| Interest Rate | 25% | Fed policy, yield movements, monetary decisions |
| Inflation | 20% | CPI, PCE, price pressures, cost of living |
| Credit Risk | 20% | Defaults, ratings, spreads, credit stress |
| Liquidity | 15% | Funding, money markets, capital flows |
| Geopolitical | 10% | Trade, sanctions, political uncertainty |
| Market Volatility | 10% | VIX, sell-offs, risk-on/off sentiment |

## 🔬 Methodology

### Sentiment Analysis

The platform uses a **financial-specific lexicon** with:
- 50+ positive financial terms (weighted by strength)
- 50+ negative financial terms (weighted by severity)
- Negation handling (e.g., "not improving" → negative)
- Intensifier detection (e.g., "sharply declining")
- Risk phrase extraction

### Risk Scoring

```
Article Risk = (Sentiment Risk × 0.4 + Category Risk × 0.6) × Category Multiplier

Overall Risk = Σ (Category Risk × Category Weight)
```

### Signal Generation

Signals are triggered when:
- 3+ high-risk articles cluster in a category
- Average category risk exceeds threshold
- Significant sentiment shifts detected

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/news-treasury-risk.git
cd news-treasury-risk

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Run the Platform

```bash
python main.py
```

### Expected Output

```
======================================================================
  NEWS-BASED TREASURY RISK PLATFORM
  Run Date: 2024-12-29 10:30:00
======================================================================

----------------------------------------------------------------------
  1. NEWS DATA COLLECTION
----------------------------------------------------------------------

  Total Articles: 300
  Date Range: 2024-11-29 to 2024-12-29

  Articles by Category:
    Interest Rate       :   52
    Inflation           :   48
    Credit Risk         :   51
    Liquidity           :   47
    Geopolitical        :   50
    Market Volatility   :   52

----------------------------------------------------------------------
  3. RISK SCORING & CATEGORIZATION
----------------------------------------------------------------------

  Category Risk Assessment:
  --------------------------------------------------
  Credit Risk          [████████░░░░░░░░░░░░] 0.42 ↑ (51 articles)
  Interest Rate        [███████░░░░░░░░░░░░░] 0.38 → (52 articles)
  Liquidity            [██████░░░░░░░░░░░░░░] 0.35 ↓ (47 articles)
  ...

  Overall Risk Score: 0.38
  Risk Level: Medium
  Trend: Stable
```

## 📁 Project Structure

```
news-treasury-risk/
├── main.py                 # Main entry point
├── news_collector.py       # News data collection
├── sentiment_analysis.py   # NLP sentiment analysis
├── risk_scoring.py         # Risk scoring & dashboard
├── requirements.txt        # Python dependencies
├── README.md              # This file
├── LICENSE                # MIT License
└── outputs/               # Generated reports
    ├── news_articles_raw.csv
    ├── news_articles_analyzed.csv
    ├── risk_report.json
    ├── category_risk_analysis.csv
    ├── risk_signals.csv
    └── risk_dashboard.png
```

## 🔧 Usage Examples

### Analyze Custom News

```python
from news_collector import NewsCollector, NewsArticle
from sentiment_analysis import FinancialSentimentAnalyzer
from risk_scoring import TreasuryRiskScorer

# Create custom article
article = NewsArticle(
    title="Fed Signals Aggressive Rate Hikes Amid Inflation Concerns",
    description="Federal Reserve officials indicated...",
    source="Reuters",
    published_date=datetime.now(),
    url="https://example.com/article"
)

# Analyze sentiment
analyzer = FinancialSentimentAnalyzer()
result = analyzer.analyze_text(article.title + " " + article.description)

print(f"Sentiment: {result.compound_score:.3f}")
print(f"Risk Level: {result.risk_level}")
print(f"Key Phrases: {result.key_phrases}")
```

### Generate Risk Report

```python
from news_collector import NewsCollector
from risk_scoring import generate_risk_report

# Collect news
collector = NewsCollector()
articles = collector.generate_sample_news(n_articles=200)

# Generate report
report, dashboard = generate_risk_report(articles)

print(f"Overall Risk: {dashboard.overall_risk_score:.2f}")
print(f"Risk Level: {dashboard.risk_level}")
print(f"Active Signals: {len(dashboard.signals)}")
```

### Custom Risk Categories

```python
scorer = TreasuryRiskScorer()

# Modify category weights
scorer.category_weights = {
    'interest_rate': 0.30,  # Increased weight
    'inflation': 0.25,
    'credit_risk': 0.20,
    'liquidity': 0.10,
    'geopolitical': 0.10,
    'market_volatility': 0.05
}

# Recalculate risk
overall_risk = scorer.calculate_overall_risk(articles)
```

## 📈 Dashboard Components

### 1. Risk Gauge
Visual indicator of overall portfolio risk (0-1 scale)

### 2. Category Breakdown
Horizontal bar chart showing risk by category

### 3. Risk Signals
Table of active alerts with severity levels

### 4. Sentiment Timeline
Daily sentiment trend over analysis period

### 5. Category Sentiment
Comparison of average sentiment across categories

### 6. Article Volume
Daily news flow visualization

## 🛠️ Integration Options

### News API Integration

```python
# Add to news_collector.py for real data
import requests

def fetch_from_newsapi(api_key: str, query: str):
    url = f"https://newsapi.org/v2/everything"
    params = {
        'q': query,
        'apiKey': api_key,
        'language': 'en',
        'sortBy': 'publishedAt'
    }
    response = requests.get(url, params=params)
    return response.json()['articles']
```

### RSS Feed Integration

```python
import feedparser

def fetch_from_rss(feed_url: str):
    feed = feedparser.parse(feed_url)
    return [
        NewsArticle(
            title=entry.title,
            description=entry.summary,
            source=feed.feed.title,
            published_date=entry.published,
            url=entry.link
        )
        for entry in feed.entries
    ]
```

## 📚 Financial Lexicon

### Positive Terms (Sample)
| Term | Weight | Category |
|------|--------|----------|
| rally | 1.5 | Market |
| upgrade | 1.5 | Credit |
| dovish | 1.0 | Policy |
| recovery | 1.5 | Economy |
| surge | 2.0 | Strong |

### Negative Terms (Sample)
| Term | Weight | Category |
|------|--------|----------|
| crash | 2.0 | Severe |
| default | 2.0 | Credit |
| hawkish | 1.5 | Policy |
| recession | 2.0 | Economy |
| volatility | 1.5 | Market |

### Risk Indicators (Sample)
| Phrase | Severity |
|--------|----------|
| systemic risk | High (3.0) |
| credit crunch | High (3.0) |
| rate hike | Elevated (2.0) |
| spread widening | Elevated (2.0) |
| growth slowdown | Moderate (1.0) |

## 🔮 Future Enhancements

- [ ] Real-time news streaming
- [ ] Advanced NLP with transformers (FinBERT)
- [ ] Named Entity Recognition for companies/people
- [ ] Topic modeling with LDA
- [ ] Integration with Bloomberg/Reuters APIs
- [ ] Web dashboard interface
- [ ] Automated email alerts
- [ ] Historical backtesting

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👤 Author

**Aditya Sakhale**
- GitHub: [@Aditya-00a](https://github.com/Aditya-00a)
- LinkedIn: [Aditya Sakhale](https://www.linkedin.com/in/adityasakhale/)

---

⭐ If you found this project helpful, please consider giving it a star!
