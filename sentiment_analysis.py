"""
Sentiment Analysis Module
=========================
NLP-based sentiment analysis for financial news.

Features:
- Dictionary-based sentiment scoring
- Financial-specific lexicon
- Risk signal extraction
- Trend analysis

Author: Aditya Sakhale
"""

import pandas as pd
import numpy as np
import re
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from collections import Counter
from news_collector import NewsArticle, NewsCollector


@dataclass
class SentimentResult:
    """Sentiment analysis result for a single article."""
    positive_score: float
    negative_score: float
    neutral_score: float
    compound_score: float  # Overall sentiment (-1 to 1)
    risk_level: str  # Low, Medium, High
    key_phrases: List[str]


class FinancialSentimentAnalyzer:
    """
    Sentiment analyzer specialized for financial news.
    Uses dictionary-based approach with financial lexicon.
    """
    
    def __init__(self):
        self.positive_words = self._load_positive_lexicon()
        self.negative_words = self._load_negative_lexicon()
        self.risk_indicators = self._load_risk_indicators()
        self.intensifiers = self._load_intensifiers()
        self.negations = self._load_negations()
    
    def _load_positive_lexicon(self) -> Dict[str, float]:
        """Load positive financial terms with weights."""
        return {
            # Strong positive (weight: 2.0)
            'surge': 2.0, 'soar': 2.0, 'boom': 2.0, 'breakthrough': 2.0,
            'outstanding': 2.0, 'exceptional': 2.0, 'remarkable': 2.0,
            
            # Moderate positive (weight: 1.5)
            'rally': 1.5, 'gain': 1.5, 'growth': 1.5, 'improve': 1.5,
            'recovery': 1.5, 'rebound': 1.5, 'upgrade': 1.5, 'bullish': 1.5,
            'optimistic': 1.5, 'confidence': 1.5, 'strength': 1.5,
            
            # Mild positive (weight: 1.0)
            'positive': 1.0, 'increase': 1.0, 'rise': 1.0, 'up': 1.0,
            'higher': 1.0, 'better': 1.0, 'stable': 1.0, 'steady': 1.0,
            'support': 1.0, 'progress': 1.0, 'advance': 1.0, 'favorable': 1.0,
            'easing': 1.0, 'dovish': 1.0, 'accommodative': 1.0
        }
    
    def _load_negative_lexicon(self) -> Dict[str, float]:
        """Load negative financial terms with weights."""
        return {
            # Strong negative (weight: 2.0)
            'crash': 2.0, 'collapse': 2.0, 'crisis': 2.0, 'catastrophe': 2.0,
            'plunge': 2.0, 'plummet': 2.0, 'default': 2.0, 'bankruptcy': 2.0,
            'recession': 2.0, 'depression': 2.0,
            
            # Moderate negative (weight: 1.5)
            'decline': 1.5, 'drop': 1.5, 'fall': 1.5, 'loss': 1.5,
            'downgrade': 1.5, 'bearish': 1.5, 'pessimistic': 1.5, 'weak': 1.5,
            'volatility': 1.5, 'uncertainty': 1.5, 'risk': 1.5, 'concern': 1.5,
            'warning': 1.5, 'hawkish': 1.5, 'tightening': 1.5,
            
            # Mild negative (weight: 1.0)
            'negative': 1.0, 'decrease': 1.0, 'lower': 1.0, 'down': 1.0,
            'slow': 1.0, 'slowdown': 1.0, 'pressure': 1.0, 'stress': 1.0,
            'fear': 1.0, 'worry': 1.0, 'caution': 1.0, 'careful': 1.0,
            'mixed': 1.0, 'challenging': 1.0, 'difficult': 1.0
        }
    
    def _load_risk_indicators(self) -> Dict[str, float]:
        """Load risk indicator phrases with severity scores."""
        return {
            # High risk (score: 3.0)
            'systemic risk': 3.0, 'financial crisis': 3.0, 'market crash': 3.0,
            'bank failure': 3.0, 'credit crunch': 3.0, 'liquidity crisis': 3.0,
            'sovereign default': 3.0, 'contagion': 3.0,
            
            # Elevated risk (score: 2.0)
            'rate hike': 2.0, 'yield spike': 2.0, 'spread widening': 2.0,
            'inflation surge': 2.0, 'recession risk': 2.0, 'credit stress': 2.0,
            'market volatility': 2.0, 'risk-off': 2.0, 'sell-off': 2.0,
            'capital flight': 2.0, 'margin call': 2.0,
            
            # Moderate risk (score: 1.0)
            'rate uncertainty': 1.0, 'policy shift': 1.0, 'growth slowdown': 1.0,
            'trade tension': 1.0, 'political risk': 1.0, 'currency weakness': 1.0,
            'earnings miss': 1.0, 'guidance cut': 1.0
        }
    
    def _load_intensifiers(self) -> Dict[str, float]:
        """Load intensifier words that modify sentiment strength."""
        return {
            'very': 1.5, 'extremely': 2.0, 'significantly': 1.5,
            'substantially': 1.5, 'sharply': 1.75, 'dramatically': 2.0,
            'strongly': 1.5, 'highly': 1.5, 'deeply': 1.5,
            'slightly': 0.5, 'marginally': 0.5, 'somewhat': 0.75,
            'moderately': 0.75, 'relatively': 0.75
        }
    
    def _load_negations(self) -> List[str]:
        """Load negation words that flip sentiment."""
        return ['not', 'no', 'never', 'neither', 'nobody', 'nothing',
                'nowhere', 'hardly', 'barely', 'scarcely', "n't", "cannot",
                "without", "lack", "lacking", "failed", "fails"]
    
    def _preprocess_text(self, text: str) -> str:
        """Clean and preprocess text."""
        # Lowercase
        text = text.lower()
        # Remove special characters but keep important punctuation
        text = re.sub(r'[^\w\s\'-]', ' ', text)
        # Remove extra whitespace
        text = ' '.join(text.split())
        return text
    
    def _tokenize(self, text: str) -> List[str]:
        """Simple tokenization."""
        return text.split()
    
    def _check_negation(self, tokens: List[str], index: int, window: int = 3) -> bool:
        """Check if word is negated within a window."""
        start = max(0, index - window)
        preceding = tokens[start:index]
        return any(neg in preceding for neg in self.negations)
    
    def analyze_text(self, text: str) -> SentimentResult:
        """
        Analyze sentiment of a text.
        
        Returns:
        --------
        SentimentResult : Detailed sentiment analysis
        """
        processed = self._preprocess_text(text)
        tokens = self._tokenize(processed)
        
        positive_score = 0.0
        negative_score = 0.0
        key_phrases = []
        
        # Check for risk indicator phrases first
        risk_score = 0.0
        for phrase, score in self.risk_indicators.items():
            if phrase in processed:
                risk_score += score
                key_phrases.append(phrase)
        
        # Analyze individual words
        for i, token in enumerate(tokens):
            # Check for intensifier
            intensifier = 1.0
            if i > 0 and tokens[i-1] in self.intensifiers:
                intensifier = self.intensifiers[tokens[i-1]]
            
            # Check for negation
            negated = self._check_negation(tokens, i)
            
            # Score positive words
            if token in self.positive_words:
                score = self.positive_words[token] * intensifier
                if negated:
                    negative_score += score * 0.5  # Negated positive becomes mild negative
                else:
                    positive_score += score
            
            # Score negative words
            if token in self.negative_words:
                score = self.negative_words[token] * intensifier
                if negated:
                    positive_score += score * 0.5  # Negated negative becomes mild positive
                else:
                    negative_score += score
        
        # Normalize scores
        total = positive_score + negative_score + 0.001  # Avoid division by zero
        pos_normalized = positive_score / total
        neg_normalized = negative_score / total
        neutral_normalized = max(0, 1 - pos_normalized - neg_normalized)
        
        # Compound score (-1 to 1)
        compound = (positive_score - negative_score) / (positive_score + negative_score + 1)
        compound = max(-1, min(1, compound))  # Clamp to [-1, 1]
        
        # Determine risk level
        if risk_score >= 4 or compound < -0.5:
            risk_level = 'High'
        elif risk_score >= 2 or compound < -0.2:
            risk_level = 'Medium'
        else:
            risk_level = 'Low'
        
        return SentimentResult(
            positive_score=pos_normalized,
            negative_score=neg_normalized,
            neutral_score=neutral_normalized,
            compound_score=compound,
            risk_level=risk_level,
            key_phrases=key_phrases
        )
    
    def analyze_article(self, article: NewsArticle) -> NewsArticle:
        """
        Analyze sentiment of a news article.
        Updates the article with sentiment scores.
        """
        # Combine title (weighted more) and description
        text = article.title + " " + article.title + " " + article.description
        result = self.analyze_text(text)
        
        article.sentiment_score = result.compound_score
        article.risk_score = 1.0 if result.risk_level == 'High' else (
            0.5 if result.risk_level == 'Medium' else 0.0
        )
        
        return article
    
    def analyze_articles(self, articles: List[NewsArticle]) -> List[NewsArticle]:
        """Analyze sentiment of multiple articles."""
        return [self.analyze_article(article) for article in articles]
    
    def get_sentiment_summary(self, articles: List[NewsArticle]) -> dict:
        """Get summary statistics of sentiment across articles."""
        if not articles:
            return {}
        
        sentiments = [a.sentiment_score for a in articles if a.sentiment_score is not None]
        risks = [a.risk_score for a in articles if a.risk_score is not None]
        
        return {
            'total_articles': len(articles),
            'avg_sentiment': np.mean(sentiments) if sentiments else 0,
            'sentiment_std': np.std(sentiments) if sentiments else 0,
            'positive_articles': sum(1 for s in sentiments if s > 0.1),
            'negative_articles': sum(1 for s in sentiments if s < -0.1),
            'neutral_articles': sum(1 for s in sentiments if -0.1 <= s <= 0.1),
            'high_risk_articles': sum(1 for r in risks if r >= 0.8),
            'avg_risk_score': np.mean(risks) if risks else 0
        }
    
    def get_trending_phrases(self, articles: List[NewsArticle], 
                             top_n: int = 10) -> List[Tuple[str, int]]:
        """Extract trending risk phrases from articles."""
        all_phrases = []
        
        for article in articles:
            text = (article.title + " " + article.description).lower()
            for phrase in self.risk_indicators.keys():
                if phrase in text:
                    all_phrases.append(phrase)
        
        return Counter(all_phrases).most_common(top_n)


class TrendAnalyzer:
    """
    Analyzes sentiment trends over time.
    """
    
    def __init__(self, sentiment_analyzer: FinancialSentimentAnalyzer):
        self.analyzer = sentiment_analyzer
    
    def calculate_rolling_sentiment(self, df: pd.DataFrame, 
                                    window: int = 7) -> pd.DataFrame:
        """Calculate rolling average sentiment."""
        df = df.sort_values('published_date')
        df['rolling_sentiment'] = df['sentiment_score'].rolling(
            window=window, min_periods=1
        ).mean()
        return df
    
    def detect_sentiment_shifts(self, df: pd.DataFrame, 
                                threshold: float = 0.3) -> List[dict]:
        """Detect significant shifts in sentiment."""
        df = df.sort_values('published_date')
        shifts = []
        
        for i in range(1, len(df)):
            prev_sentiment = df.iloc[i-1]['sentiment_score']
            curr_sentiment = df.iloc[i]['sentiment_score']
            change = curr_sentiment - prev_sentiment
            
            if abs(change) >= threshold:
                shifts.append({
                    'date': df.iloc[i]['published_date'],
                    'change': change,
                    'direction': 'positive' if change > 0 else 'negative',
                    'title': df.iloc[i]['title']
                })
        
        return shifts
    
    def get_daily_summary(self, df: pd.DataFrame) -> pd.DataFrame:
        """Aggregate sentiment by day."""
        df['date'] = pd.to_datetime(df['published_date']).dt.date
        
        daily = df.groupby('date').agg({
            'sentiment_score': ['mean', 'std', 'count'],
            'risk_score': 'mean'
        }).reset_index()
        
        daily.columns = ['date', 'avg_sentiment', 'sentiment_volatility', 
                         'article_count', 'avg_risk']
        
        return daily
    
    def get_category_trends(self, df: pd.DataFrame) -> pd.DataFrame:
        """Analyze sentiment by category over time."""
        df['date'] = pd.to_datetime(df['published_date']).dt.date
        
        category_daily = df.groupby(['date', 'category']).agg({
            'sentiment_score': 'mean',
            'risk_score': 'mean'
        }).reset_index()
        
        return category_daily


if __name__ == "__main__":
    print("=" * 60)
    print("SENTIMENT ANALYSIS MODULE DEMO")
    print("=" * 60)
    
    # Create analyzer
    analyzer = FinancialSentimentAnalyzer()
    
    # Test with sample texts
    test_texts = [
        "Federal Reserve signals aggressive rate hikes amid persistent inflation concerns",
        "Markets rally strongly as inflation data shows significant cooling",
        "Credit spreads widen sharply as recession fears intensify",
        "Treasury yields stable as investors await Fed decision",
        "Financial crisis fears ease as bank stress tests show strong results"
    ]
    
    print("\nSentiment Analysis Results:")
    print("-" * 60)
    
    for text in test_texts:
        result = analyzer.analyze_text(text)
        print(f"\nText: {text[:60]}...")
        print(f"  Compound Score: {result.compound_score:>6.3f}")
        print(f"  Risk Level: {result.risk_level}")
        if result.key_phrases:
            print(f"  Key Phrases: {', '.join(result.key_phrases)}")
    
    # Test with news collector
    print("\n" + "=" * 60)
    print("ANALYZING NEWS ARTICLES")
    print("=" * 60)
    
    collector = NewsCollector()
    articles = collector.generate_sample_news(n_articles=100)
    
    # Analyze all articles
    analyzed = analyzer.analyze_articles(articles)
    
    # Get summary
    summary = analyzer.get_sentiment_summary(analyzed)
    print(f"\nSentiment Summary:")
    print(f"  Total Articles: {summary['total_articles']}")
    print(f"  Average Sentiment: {summary['avg_sentiment']:.3f}")
    print(f"  Positive Articles: {summary['positive_articles']}")
    print(f"  Negative Articles: {summary['negative_articles']}")
    print(f"  Neutral Articles: {summary['neutral_articles']}")
    print(f"  High Risk Articles: {summary['high_risk_articles']}")
    
    # Get trending phrases
    trending = analyzer.get_trending_phrases(analyzed, top_n=5)
    print(f"\nTrending Risk Phrases:")
    for phrase, count in trending:
        print(f"  {phrase}: {count} mentions")
