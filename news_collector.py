"""
News Data Collector Module
==========================
Collects financial news from multiple sources for risk analysis.

Sources:
- NewsAPI (requires API key)
- RSS Feeds (free)
- Sample data for demonstration

Author: Aditya Sakhale
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from dataclasses import dataclass
from typing import List, Optional, Dict
import json
import hashlib
import re


@dataclass
class NewsArticle:
    """Represents a single news article."""
    title: str
    description: str
    source: str
    published_date: datetime
    url: str
    category: Optional[str] = None
    sentiment_score: Optional[float] = None
    risk_score: Optional[float] = None
    
    def to_dict(self) -> dict:
        return {
            'title': self.title,
            'description': self.description,
            'source': self.source,
            'published_date': self.published_date.isoformat(),
            'url': self.url,
            'category': self.category,
            'sentiment_score': self.sentiment_score,
            'risk_score': self.risk_score
        }


class NewsCollector:
    """
    Collects and manages financial news from multiple sources.
    """
    
    def __init__(self):
        self.articles: List[NewsArticle] = []
        self.risk_keywords = self._load_risk_keywords()
        
    def _load_risk_keywords(self) -> Dict[str, List[str]]:
        """Load risk-related keywords by category."""
        return {
            'interest_rate': [
                'fed', 'federal reserve', 'interest rate', 'rate hike', 'rate cut',
                'monetary policy', 'fomc', 'powell', 'hawkish', 'dovish', 'tightening',
                'easing', 'basis points', 'yield curve', 'treasury yield'
            ],
            'inflation': [
                'inflation', 'cpi', 'pce', 'consumer price', 'price index',
                'cost of living', 'deflation', 'stagflation', 'hyperinflation',
                'core inflation', 'transitory', 'persistent inflation'
            ],
            'credit_risk': [
                'default', 'bankruptcy', 'credit rating', 'downgrade', 'upgrade',
                'credit spread', 'junk bond', 'high yield', 'investment grade',
                'credit crisis', 'debt ceiling', 'sovereign debt'
            ],
            'liquidity': [
                'liquidity', 'cash crunch', 'funding', 'repo', 'money market',
                'bank run', 'capital flight', 'margin call', 'redemption',
                'fire sale', 'forced selling'
            ],
            'geopolitical': [
                'war', 'conflict', 'sanction', 'tariff', 'trade war', 'embargo',
                'geopolitical', 'political risk', 'election', 'regime change',
                'terrorism', 'cyber attack', 'supply chain'
            ],
            'market_volatility': [
                'volatility', 'vix', 'sell-off', 'crash', 'correction', 'bear market',
                'bull market', 'rally', 'panic', 'fear', 'uncertainty', 'risk-off',
                'risk-on', 'flight to safety', 'safe haven'
            ]
        }
    
    def generate_sample_news(self, n_articles: int = 100, 
                             days_back: int = 30,
                             seed: int = 42) -> List[NewsArticle]:
        """
        Generate realistic sample financial news for demonstration.
        """
        np.random.seed(seed)
        
        # Sample headlines by category
        headlines = {
            'interest_rate': [
                "Federal Reserve Signals Potential Rate Cut in Coming Months",
                "FOMC Minutes Reveal Divided Opinion on Rate Path",
                "Powell: Fed Watching Inflation Data Closely",
                "Treasury Yields Surge After Strong Jobs Report",
                "Markets Price in Higher-for-Longer Rate Scenario",
                "Fed Officials Hint at Pause in Rate Hikes",
                "10-Year Treasury Yield Hits 4.5%, Highest Since 2007",
                "Bond Market Volatility Spikes Amid Rate Uncertainty",
                "Fed's Hawkish Stance Rattles Global Markets",
                "Yield Curve Inversion Deepens, Recession Fears Mount"
            ],
            'inflation': [
                "CPI Data Shows Inflation Cooling Faster Than Expected",
                "Core PCE Remains Sticky Despite Fed Efforts",
                "Economists Warn of Second Wave of Inflation",
                "Consumer Prices Rise 3.2% Year-Over-Year",
                "Services Inflation Proves Stubborn",
                "Food and Energy Prices Drive Monthly CPI Higher",
                "Wage Growth Outpaces Inflation for First Time in 2 Years",
                "Housing Costs Continue to Push Inflation Higher",
                "Fed's Preferred Inflation Gauge Shows Progress",
                "Global Supply Chain Improvements Help Ease Price Pressures"
            ],
            'credit_risk': [
                "Moody's Downgrades Regional Bank Outlook to Negative",
                "Corporate Default Rates Expected to Rise in 2024",
                "High-Yield Spreads Widen Amid Economic Concerns",
                "S&P Warns of Potential Sovereign Downgrades",
                "Credit Markets Flash Warning Signs",
                "Commercial Real Estate Loans Under Scrutiny",
                "Investment Grade Bonds See Record Outflows",
                "Leveraged Loan Market Shows Stress",
                "Bank Credit Tightening Accelerates",
                "Corporate Debt Refinancing Wall Approaches"
            ],
            'liquidity': [
                "Money Market Funds Hit Record $6 Trillion",
                "Bank Deposits Continue Flight to Safety",
                "Repo Market Volatility Returns",
                "Fed Reverse Repo Facility Usage Declines",
                "Liquidity Conditions Tighten in Credit Markets",
                "Treasury Market Liquidity Concerns Resurface",
                "ETF Redemptions Spike During Market Stress",
                "Cash Hoarding Behavior Persists",
                "Interbank Lending Rates Spike",
                "Central Banks Coordinate Liquidity Measures"
            ],
            'geopolitical': [
                "Middle East Tensions Push Oil Prices Higher",
                "US-China Trade Relations Remain Strained",
                "European Energy Crisis Deepens",
                "Sanctions Impact Global Trade Flows",
                "Taiwan Strait Tensions Worry Investors",
                "Election Uncertainty Weighs on Markets",
                "Supply Chain Disruptions Continue",
                "Cyber Attacks Target Financial Infrastructure",
                "Central Banks Diversify Away from Dollar",
                "Global Trade Volume Slows"
            ],
            'market_volatility': [
                "VIX Spikes to Three-Month High",
                "Stock Market Enters Correction Territory",
                "Safe Haven Assets Rally Amid Uncertainty",
                "Volatility Returns to Bond Markets",
                "Risk-Off Sentiment Dominates Trading",
                "Market Breadth Deteriorates Sharply",
                "Options Market Signals Increased Hedging",
                "Flight to Quality Boosts Treasury Demand",
                "Global Markets Sync in Sell-Off",
                "Algorithmic Trading Amplifies Market Moves"
            ]
        }
        
        sources = [
            'Reuters', 'Bloomberg', 'Wall Street Journal', 'Financial Times',
            'CNBC', 'MarketWatch', 'Barron\'s', 'The Economist', 'Fed Wire',
            'Treasury Direct', 'Yahoo Finance', 'Seeking Alpha'
        ]
        
        articles = []
        base_date = datetime.now()
        
        for i in range(n_articles):
            # Random category
            category = np.random.choice(list(headlines.keys()))
            
            # Random headline from category
            title = np.random.choice(headlines[category])
            
            # Generate description
            description = self._generate_description(title, category)
            
            # Random source
            source = np.random.choice(sources)
            
            # Random date within range
            days_ago = np.random.randint(0, days_back)
            hours_ago = np.random.randint(0, 24)
            pub_date = base_date - timedelta(days=days_ago, hours=hours_ago)
            
            # Generate URL
            url = f"https://news.example.com/{hashlib.md5(title.encode()).hexdigest()[:8]}"
            
            article = NewsArticle(
                title=title,
                description=description,
                source=source,
                published_date=pub_date,
                url=url,
                category=category
            )
            articles.append(article)
        
        self.articles = articles
        return articles
    
    def _generate_description(self, title: str, category: str) -> str:
        """Generate a realistic description based on title and category."""
        descriptions = {
            'interest_rate': [
                "Market participants are closely monitoring Federal Reserve communications for signals about the future path of interest rates. {title}",
                "Treasury markets reacted strongly to the latest economic data, with yields moving significantly. {title}",
                "Fixed income investors are repositioning portfolios ahead of the upcoming FOMC meeting. {title}"
            ],
            'inflation': [
                "The latest inflation data presents a mixed picture for policymakers and market participants. {title}",
                "Consumer price pressures continue to be a key concern for the Federal Reserve and investors alike. {title}",
                "Economists are debating whether current inflation trends are temporary or structural in nature. {title}"
            ],
            'credit_risk': [
                "Credit markets are showing signs of stress as economic uncertainty increases. {title}",
                "Rating agencies are taking a more cautious view of corporate and sovereign creditworthiness. {title}",
                "Investors are demanding higher premiums for taking on credit risk in the current environment. {title}"
            ],
            'liquidity': [
                "Market liquidity conditions are becoming a focus for regulators and market participants. {title}",
                "The flow of funds data reveals important shifts in investor behavior and risk appetite. {title}",
                "Financial system plumbing is under scrutiny as market stress events become more frequent. {title}"
            ],
            'geopolitical': [
                "Geopolitical developments are creating new risks and opportunities for global investors. {title}",
                "International relations continue to impact trade flows and financial market sentiment. {title}",
                "Political uncertainty is adding to market volatility across asset classes. {title}"
            ],
            'market_volatility': [
                "Market volatility has increased as investors reassess risk across asset classes. {title}",
                "Trading volumes have surged as market participants react to changing conditions. {title}",
                "Risk management has become a key focus as market swings intensify. {title}"
            ]
        }
        
        template = np.random.choice(descriptions.get(category, descriptions['market_volatility']))
        return template.format(title=title)
    
    def categorize_article(self, article: NewsArticle) -> str:
        """
        Categorize an article based on keyword matching.
        """
        text = (article.title + " " + article.description).lower()
        
        category_scores = {}
        for category, keywords in self.risk_keywords.items():
            score = sum(1 for kw in keywords if kw in text)
            category_scores[category] = score
        
        if max(category_scores.values()) > 0:
            return max(category_scores, key=category_scores.get)
        return 'general'
    
    def to_dataframe(self) -> pd.DataFrame:
        """Convert articles to DataFrame."""
        data = [article.to_dict() for article in self.articles]
        df = pd.DataFrame(data)
        df['published_date'] = pd.to_datetime(df['published_date'])
        return df
    
    def save_to_csv(self, filepath: str):
        """Save articles to CSV."""
        df = self.to_dataframe()
        df.to_csv(filepath, index=False)
        print(f"✓ Saved {len(df)} articles to {filepath}")
    
    def load_from_csv(self, filepath: str):
        """Load articles from CSV."""
        df = pd.read_csv(filepath)
        df['published_date'] = pd.to_datetime(df['published_date'])
        
        self.articles = []
        for _, row in df.iterrows():
            article = NewsArticle(
                title=row['title'],
                description=row['description'],
                source=row['source'],
                published_date=row['published_date'],
                url=row['url'],
                category=row.get('category'),
                sentiment_score=row.get('sentiment_score'),
                risk_score=row.get('risk_score')
            )
            self.articles.append(article)
        
        print(f"✓ Loaded {len(self.articles)} articles from {filepath}")
    
    def get_articles_by_category(self, category: str) -> List[NewsArticle]:
        """Filter articles by category."""
        return [a for a in self.articles if a.category == category]
    
    def get_articles_by_date_range(self, start_date: datetime, 
                                    end_date: datetime) -> List[NewsArticle]:
        """Filter articles by date range."""
        return [a for a in self.articles 
                if start_date <= a.published_date <= end_date]
    
    def get_summary_stats(self) -> dict:
        """Get summary statistics of collected articles."""
        df = self.to_dataframe()
        
        return {
            'total_articles': len(df),
            'date_range': {
                'start': df['published_date'].min(),
                'end': df['published_date'].max()
            },
            'sources': df['source'].value_counts().to_dict(),
            'categories': df['category'].value_counts().to_dict() if 'category' in df.columns else {}
        }


if __name__ == "__main__":
    print("=" * 60)
    print("NEWS DATA COLLECTOR DEMO")
    print("=" * 60)
    
    collector = NewsCollector()
    
    # Generate sample news
    print("\nGenerating sample financial news...")
    articles = collector.generate_sample_news(n_articles=200, days_back=30)
    
    # Get stats
    stats = collector.get_summary_stats()
    print(f"\nCollected {stats['total_articles']} articles")
    print(f"Date range: {stats['date_range']['start'].date()} to {stats['date_range']['end'].date()}")
    
    print("\nArticles by Category:")
    for cat, count in stats['categories'].items():
        print(f"  {cat}: {count}")
    
    print("\nArticles by Source:")
    for source, count in list(stats['sources'].items())[:5]:
        print(f"  {source}: {count}")
    
    # Save to CSV
    collector.save_to_csv('outputs/news_articles.csv')
    
    # Show sample articles
    print("\nSample Articles:")
    print("-" * 60)
    for article in articles[:3]:
        print(f"[{article.category}] {article.title}")
        print(f"  Source: {article.source} | Date: {article.published_date.date()}")
        print()
