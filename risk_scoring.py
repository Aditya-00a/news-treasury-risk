"""
Risk Scoring Module
===================
Composite risk scoring system for treasury and fixed income.

Features:
- Multi-factor risk scoring
- Category-weighted aggregation
- Risk signal generation
- Executive dashboard metrics

Author: Aditya Sakhale
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from news_collector import NewsArticle, NewsCollector
from sentiment_analysis import FinancialSentimentAnalyzer, TrendAnalyzer


@dataclass
class RiskSignal:
    """Represents a risk signal/alert."""
    timestamp: datetime
    category: str
    severity: str  # Low, Medium, High, Critical
    description: str
    score: float
    source_articles: List[str]


@dataclass
class RiskDashboard:
    """Executive risk dashboard metrics."""
    overall_risk_score: float
    risk_level: str
    category_scores: Dict[str, float]
    trend: str  # Improving, Stable, Deteriorating
    key_risks: List[str]
    signals: List[RiskSignal]


class TreasuryRiskScorer:
    """
    Comprehensive risk scoring system for treasury/fixed income.
    """
    
    def __init__(self):
        self.sentiment_analyzer = FinancialSentimentAnalyzer()
        self.trend_analyzer = TrendAnalyzer(self.sentiment_analyzer)
        
        # Category weights for overall risk score
        self.category_weights = {
            'interest_rate': 0.25,
            'inflation': 0.20,
            'credit_risk': 0.20,
            'liquidity': 0.15,
            'geopolitical': 0.10,
            'market_volatility': 0.10
        }
        
        # Severity thresholds
        self.severity_thresholds = {
            'critical': 0.8,
            'high': 0.6,
            'medium': 0.4,
            'low': 0.2
        }
    
    def calculate_article_risk_score(self, article: NewsArticle) -> float:
        """
        Calculate risk score for a single article.
        
        Score ranges from 0 (no risk) to 1 (high risk).
        """
        # Sentiment component (negative sentiment = higher risk)
        sentiment = article.sentiment_score if article.sentiment_score is not None else 0
        sentiment_risk = max(0, -sentiment)  # Convert to 0-1 scale
        
        # Category risk weights
        category_risk_multiplier = {
            'credit_risk': 1.2,
            'liquidity': 1.2,
            'interest_rate': 1.0,
            'inflation': 1.0,
            'market_volatility': 0.9,
            'geopolitical': 0.8,
            'general': 0.5
        }
        
        category = article.category or 'general'
        multiplier = category_risk_multiplier.get(category, 0.5)
        
        # Combine factors
        base_risk = article.risk_score if article.risk_score is not None else 0
        combined_risk = (sentiment_risk * 0.4 + base_risk * 0.6) * multiplier
        
        return min(1.0, combined_risk)
    
    def calculate_category_risk(self, articles: List[NewsArticle], 
                                 category: str) -> Dict:
        """
        Calculate risk metrics for a specific category.
        """
        category_articles = [a for a in articles if a.category == category]
        
        if not category_articles:
            return {
                'score': 0.0,
                'article_count': 0,
                'avg_sentiment': 0.0,
                'trend': 'stable'
            }
        
        # Calculate average risk score
        risk_scores = [self.calculate_article_risk_score(a) for a in category_articles]
        avg_risk = np.mean(risk_scores)
        
        # Calculate sentiment
        sentiments = [a.sentiment_score for a in category_articles 
                     if a.sentiment_score is not None]
        avg_sentiment = np.mean(sentiments) if sentiments else 0
        
        # Determine trend (compare recent vs older)
        sorted_articles = sorted(category_articles, 
                                key=lambda x: x.published_date)
        if len(sorted_articles) >= 4:
            recent = sorted_articles[-len(sorted_articles)//2:]
            older = sorted_articles[:len(sorted_articles)//2]
            
            recent_risk = np.mean([self.calculate_article_risk_score(a) for a in recent])
            older_risk = np.mean([self.calculate_article_risk_score(a) for a in older])
            
            if recent_risk > older_risk + 0.1:
                trend = 'deteriorating'
            elif recent_risk < older_risk - 0.1:
                trend = 'improving'
            else:
                trend = 'stable'
        else:
            trend = 'stable'
        
        return {
            'score': avg_risk,
            'article_count': len(category_articles),
            'avg_sentiment': avg_sentiment,
            'trend': trend
        }
    
    def calculate_overall_risk(self, articles: List[NewsArticle]) -> float:
        """
        Calculate weighted overall risk score.
        """
        category_risks = {}
        for category in self.category_weights.keys():
            result = self.calculate_category_risk(articles, category)
            category_risks[category] = result['score']
        
        # Weighted average
        overall = sum(
            category_risks.get(cat, 0) * weight 
            for cat, weight in self.category_weights.items()
        )
        
        return min(1.0, overall)
    
    def generate_risk_signals(self, articles: List[NewsArticle]) -> List[RiskSignal]:
        """
        Generate risk signals/alerts from analyzed articles.
        """
        signals = []
        
        # Group articles by category and date
        for category in self.category_weights.keys():
            category_articles = [a for a in articles if a.category == category]
            
            if not category_articles:
                continue
            
            # Check for high-risk clusters
            high_risk_articles = [
                a for a in category_articles 
                if self.calculate_article_risk_score(a) > 0.6
            ]
            
            if len(high_risk_articles) >= 3:
                # Significant risk signal
                avg_score = np.mean([
                    self.calculate_article_risk_score(a) 
                    for a in high_risk_articles
                ])
                
                if avg_score >= self.severity_thresholds['critical']:
                    severity = 'Critical'
                elif avg_score >= self.severity_thresholds['high']:
                    severity = 'High'
                else:
                    severity = 'Medium'
                
                signal = RiskSignal(
                    timestamp=max(a.published_date for a in high_risk_articles),
                    category=category,
                    severity=severity,
                    description=f"Elevated {category.replace('_', ' ')} risk detected",
                    score=avg_score,
                    source_articles=[a.title[:50] for a in high_risk_articles[:3]]
                )
                signals.append(signal)
        
        return sorted(signals, key=lambda x: x.score, reverse=True)
    
    def get_risk_level(self, score: float) -> str:
        """Convert numeric score to risk level."""
        if score >= self.severity_thresholds['critical']:
            return 'Critical'
        elif score >= self.severity_thresholds['high']:
            return 'High'
        elif score >= self.severity_thresholds['medium']:
            return 'Medium'
        elif score >= self.severity_thresholds['low']:
            return 'Low'
        else:
            return 'Minimal'
    
    def get_overall_trend(self, articles: List[NewsArticle]) -> str:
        """Determine overall risk trend."""
        if len(articles) < 10:
            return 'Insufficient Data'
        
        sorted_articles = sorted(articles, key=lambda x: x.published_date)
        midpoint = len(sorted_articles) // 2
        
        recent = sorted_articles[midpoint:]
        older = sorted_articles[:midpoint]
        
        recent_risk = np.mean([self.calculate_article_risk_score(a) for a in recent])
        older_risk = np.mean([self.calculate_article_risk_score(a) for a in older])
        
        diff = recent_risk - older_risk
        
        if diff > 0.1:
            return 'Deteriorating'
        elif diff < -0.1:
            return 'Improving'
        else:
            return 'Stable'
    
    def generate_dashboard(self, articles: List[NewsArticle]) -> RiskDashboard:
        """
        Generate executive risk dashboard.
        """
        # Analyze all articles
        analyzed = self.sentiment_analyzer.analyze_articles(articles)
        
        # Calculate scores
        overall_score = self.calculate_overall_risk(analyzed)
        
        category_scores = {}
        for category in self.category_weights.keys():
            result = self.calculate_category_risk(analyzed, category)
            category_scores[category] = result['score']
        
        # Get signals
        signals = self.generate_risk_signals(analyzed)
        
        # Get key risks (top 3 categories)
        sorted_categories = sorted(
            category_scores.items(), 
            key=lambda x: x[1], 
            reverse=True
        )
        key_risks = [
            f"{cat.replace('_', ' ').title()}: {score:.2f}" 
            for cat, score in sorted_categories[:3]
        ]
        
        return RiskDashboard(
            overall_risk_score=overall_score,
            risk_level=self.get_risk_level(overall_score),
            category_scores=category_scores,
            trend=self.get_overall_trend(analyzed),
            key_risks=key_risks,
            signals=signals
        )
    
    def plot_risk_dashboard(self, dashboard: RiskDashboard, 
                           df: pd.DataFrame,
                           output_path: str = 'outputs/risk_dashboard.png'):
        """
        Create visual risk dashboard.
        """
        fig = plt.figure(figsize=(16, 12))
        
        # Overall Risk Gauge (top left)
        ax1 = fig.add_subplot(2, 3, 1)
        self._plot_risk_gauge(ax1, dashboard.overall_risk_score, dashboard.risk_level)
        
        # Category Breakdown (top middle)
        ax2 = fig.add_subplot(2, 3, 2)
        self._plot_category_breakdown(ax2, dashboard.category_scores)
        
        # Risk Signals (top right)
        ax3 = fig.add_subplot(2, 3, 3)
        self._plot_signals_table(ax3, dashboard.signals)
        
        # Sentiment Over Time (bottom left)
        ax4 = fig.add_subplot(2, 3, 4)
        self._plot_sentiment_timeline(ax4, df)
        
        # Category Sentiment Comparison (bottom middle)
        ax5 = fig.add_subplot(2, 3, 5)
        self._plot_category_sentiment(ax5, df)
        
        # Article Volume (bottom right)
        ax6 = fig.add_subplot(2, 3, 6)
        self._plot_article_volume(ax6, df)
        
        plt.suptitle('Treasury Risk Dashboard', fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Dashboard saved to {output_path}")
    
    def _plot_risk_gauge(self, ax, score: float, level: str):
        """Plot a risk gauge visualization."""
        # Create a simple gauge using a horizontal bar
        colors = ['#2ecc71', '#f1c40f', '#e67e22', '#e74c3c', '#8e44ad']
        thresholds = [0.2, 0.4, 0.6, 0.8, 1.0]
        
        # Background bars
        for i, (thresh, color) in enumerate(zip(thresholds, colors)):
            ax.barh(0, 0.2, left=i*0.2, color=color, alpha=0.3, height=0.5)
        
        # Score indicator
        ax.barh(0, score, color='navy', height=0.3)
        ax.axvline(x=score, color='red', linewidth=3, linestyle='--')
        
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.5, 0.5)
        ax.set_yticks([])
        ax.set_xlabel('Risk Score')
        ax.set_title(f'Overall Risk: {level}\n(Score: {score:.2f})', 
                    fontsize=12, fontweight='bold')
        
        # Add threshold labels
        for i, label in enumerate(['Low', 'Med', 'High', 'Crit', '']):
            if i < 4:
                ax.text(i*0.2 + 0.1, -0.4, label, ha='center', fontsize=8)
    
    def _plot_category_breakdown(self, ax, category_scores: Dict[str, float]):
        """Plot category risk breakdown."""
        categories = list(category_scores.keys())
        scores = list(category_scores.values())
        
        # Format category names
        labels = [c.replace('_', ' ').title() for c in categories]
        
        colors = ['#e74c3c' if s > 0.6 else '#f39c12' if s > 0.3 else '#27ae60' 
                 for s in scores]
        
        bars = ax.barh(labels, scores, color=colors, alpha=0.8)
        ax.set_xlim(0, 1)
        ax.set_xlabel('Risk Score')
        ax.set_title('Risk by Category', fontsize=12, fontweight='bold')
        
        # Add value labels
        for bar, score in zip(bars, scores):
            ax.text(score + 0.02, bar.get_y() + bar.get_height()/2,
                   f'{score:.2f}', va='center', fontsize=9)
        
        ax.grid(True, axis='x', alpha=0.3)
    
    def _plot_signals_table(self, ax, signals: List[RiskSignal]):
        """Plot risk signals as a table."""
        ax.axis('off')
        ax.set_title('Active Risk Signals', fontsize=12, fontweight='bold')
        
        if not signals:
            ax.text(0.5, 0.5, 'No active signals', ha='center', va='center',
                   fontsize=12, style='italic')
            return
        
        # Create table data
        table_data = []
        for signal in signals[:5]:  # Top 5 signals
            severity_color = {
                'Critical': '🔴',
                'High': '🟠',
                'Medium': '🟡',
                'Low': '🟢'
            }.get(signal.severity, '⚪')
            
            table_data.append([
                severity_color,
                signal.category.replace('_', ' ').title()[:15],
                signal.severity,
                f'{signal.score:.2f}'
            ])
        
        table = ax.table(
            cellText=table_data,
            colLabels=['', 'Category', 'Severity', 'Score'],
            loc='center',
            cellLoc='center'
        )
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1.2, 1.5)
    
    def _plot_sentiment_timeline(self, ax, df: pd.DataFrame):
        """Plot sentiment over time."""
        if 'published_date' not in df.columns or 'sentiment_score' not in df.columns:
            ax.text(0.5, 0.5, 'No data', ha='center', va='center')
            return
        
        df['date'] = pd.to_datetime(df['published_date']).dt.date
        daily = df.groupby('date')['sentiment_score'].mean().reset_index()
        
        ax.plot(daily['date'], daily['sentiment_score'], 'b-', linewidth=2)
        ax.fill_between(daily['date'], daily['sentiment_score'], 0, 
                       where=(daily['sentiment_score'] >= 0), alpha=0.3, color='green')
        ax.fill_between(daily['date'], daily['sentiment_score'], 0,
                       where=(daily['sentiment_score'] < 0), alpha=0.3, color='red')
        
        ax.axhline(y=0, color='black', linewidth=0.5, linestyle='--')
        ax.set_xlabel('Date')
        ax.set_ylabel('Sentiment')
        ax.set_title('Daily Sentiment Trend', fontsize=12, fontweight='bold')
        ax.tick_params(axis='x', rotation=45)
        ax.grid(True, alpha=0.3)
    
    def _plot_category_sentiment(self, ax, df: pd.DataFrame):
        """Plot sentiment by category."""
        if 'category' not in df.columns or 'sentiment_score' not in df.columns:
            ax.text(0.5, 0.5, 'No data', ha='center', va='center')
            return
        
        category_sentiment = df.groupby('category')['sentiment_score'].mean().sort_values()
        
        colors = ['#e74c3c' if s < -0.1 else '#27ae60' if s > 0.1 else '#95a5a6' 
                 for s in category_sentiment.values]
        
        labels = [c.replace('_', ' ').title() for c in category_sentiment.index]
        ax.barh(labels, category_sentiment.values, color=colors, alpha=0.8)
        
        ax.axvline(x=0, color='black', linewidth=0.5)
        ax.set_xlabel('Avg Sentiment')
        ax.set_title('Sentiment by Category', fontsize=12, fontweight='bold')
        ax.grid(True, axis='x', alpha=0.3)
    
    def _plot_article_volume(self, ax, df: pd.DataFrame):
        """Plot article volume over time."""
        if 'published_date' not in df.columns:
            ax.text(0.5, 0.5, 'No data', ha='center', va='center')
            return
        
        df['date'] = pd.to_datetime(df['published_date']).dt.date
        daily_counts = df.groupby('date').size().reset_index(name='count')
        
        ax.bar(daily_counts['date'], daily_counts['count'], 
               color='steelblue', alpha=0.7)
        ax.set_xlabel('Date')
        ax.set_ylabel('Articles')
        ax.set_title('Daily Article Volume', fontsize=12, fontweight='bold')
        ax.tick_params(axis='x', rotation=45)
        ax.grid(True, axis='y', alpha=0.3)


def generate_risk_report(articles: List[NewsArticle], 
                        output_dir: str = 'outputs') -> dict:
    """
    Generate comprehensive risk report.
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    scorer = TreasuryRiskScorer()
    
    # Analyze articles
    analyzed = scorer.sentiment_analyzer.analyze_articles(articles)
    
    # Generate dashboard
    dashboard = scorer.generate_dashboard(analyzed)
    
    # Convert to DataFrame for visualization
    collector = NewsCollector()
    collector.articles = analyzed
    df = collector.to_dataframe()
    
    # Create visualizations
    scorer.plot_risk_dashboard(dashboard, df, f'{output_dir}/risk_dashboard.png')
    
    # Save detailed report
    report = {
        'generated_at': datetime.now().isoformat(),
        'overall_risk': {
            'score': dashboard.overall_risk_score,
            'level': dashboard.risk_level,
            'trend': dashboard.trend
        },
        'category_breakdown': dashboard.category_scores,
        'key_risks': dashboard.key_risks,
        'signals': [
            {
                'category': s.category,
                'severity': s.severity,
                'score': s.score,
                'description': s.description
            }
            for s in dashboard.signals
        ],
        'article_stats': {
            'total_analyzed': len(analyzed),
            'date_range': {
                'start': df['published_date'].min().isoformat(),
                'end': df['published_date'].max().isoformat()
            }
        }
    }
    
    return report, dashboard


if __name__ == "__main__":
    print("=" * 60)
    print("RISK SCORING MODULE DEMO")
    print("=" * 60)
    
    # Generate sample news
    collector = NewsCollector()
    articles = collector.generate_sample_news(n_articles=200, days_back=30)
    
    # Generate report
    report, dashboard = generate_risk_report(articles)
    
    # Display results
    print("\n" + "=" * 60)
    print("TREASURY RISK REPORT")
    print("=" * 60)
    
    print(f"\nOverall Risk Score: {dashboard.overall_risk_score:.2f}")
    print(f"Risk Level: {dashboard.risk_level}")
    print(f"Trend: {dashboard.trend}")
    
    print("\nCategory Risk Scores:")
    print("-" * 40)
    for category, score in sorted(dashboard.category_scores.items(), 
                                  key=lambda x: x[1], reverse=True):
        bar = '█' * int(score * 20) + '░' * (20 - int(score * 20))
        print(f"  {category.replace('_', ' ').title():<20} [{bar}] {score:.2f}")
    
    print("\nKey Risks:")
    for risk in dashboard.key_risks:
        print(f"  • {risk}")
    
    print("\nActive Signals:")
    print("-" * 40)
    for signal in dashboard.signals[:5]:
        print(f"  [{signal.severity}] {signal.category}: {signal.description}")
    
    print("\n✓ Dashboard saved to outputs/risk_dashboard.png")
