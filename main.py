"""
News-Based Treasury Risk Platform
=================================
Main entry point for the treasury risk analysis system.

This platform analyzes financial news to identify and quantify
risks relevant to treasury and fixed income portfolios.

Features:
- News collection from multiple sources
- NLP-based sentiment analysis
- Risk categorization and scoring
- Executive dashboard generation
- Trend analysis and signals

Author: Aditya Sakhale
Project: Portfolio - News-Based Treasury Risk
"""

import os
import json
import pandas as pd
import numpy as np
from datetime import datetime

from news_collector import NewsCollector
from sentiment_analysis import FinancialSentimentAnalyzer, TrendAnalyzer
from risk_scoring import TreasuryRiskScorer, generate_risk_report


def print_header(text: str):
    """Print formatted header."""
    print("\n" + "=" * 70)
    print(f"  {text}")
    print("=" * 70)


def print_section(text: str):
    """Print formatted section header."""
    print("\n" + "-" * 70)
    print(f"  {text}")
    print("-" * 70)


def main():
    """
    Main execution pipeline for the News-Based Treasury Risk Platform.
    """
    print_header("NEWS-BASED TREASURY RISK PLATFORM")
    print(f"  Run Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)
    
    # Create output directory
    os.makedirs('outputs', exist_ok=True)
    
    # =========================================================================
    # STEP 1: Collect News Data
    # =========================================================================
    print_section("1. NEWS DATA COLLECTION")
    
    collector = NewsCollector()
    
    # Generate sample news (in production, would fetch from APIs)
    print("\nCollecting financial news articles...")
    articles = collector.generate_sample_news(n_articles=300, days_back=30)
    
    stats = collector.get_summary_stats()
    print(f"\n  Total Articles: {stats['total_articles']}")
    print(f"  Date Range: {stats['date_range']['start'].strftime('%Y-%m-%d')} to "
          f"{stats['date_range']['end'].strftime('%Y-%m-%d')}")
    
    print("\n  Articles by Category:")
    for category, count in stats['categories'].items():
        print(f"    {category.replace('_', ' ').title():<20}: {count:>4}")
    
    # Save raw data
    collector.save_to_csv('outputs/news_articles_raw.csv')
    
    # =========================================================================
    # STEP 2: Sentiment Analysis
    # =========================================================================
    print_section("2. SENTIMENT ANALYSIS")
    
    analyzer = FinancialSentimentAnalyzer()
    
    print("\nAnalyzing article sentiment...")
    analyzed_articles = analyzer.analyze_articles(articles)
    
    # Get sentiment summary
    sentiment_summary = analyzer.get_sentiment_summary(analyzed_articles)
    
    print(f"\n  Average Sentiment: {sentiment_summary['avg_sentiment']:>8.3f}")
    print(f"  Sentiment Std Dev: {sentiment_summary['sentiment_std']:>8.3f}")
    print(f"  Positive Articles: {sentiment_summary['positive_articles']:>8}")
    print(f"  Negative Articles: {sentiment_summary['negative_articles']:>8}")
    print(f"  Neutral Articles:  {sentiment_summary['neutral_articles']:>8}")
    print(f"  High Risk Articles:{sentiment_summary['high_risk_articles']:>8}")
    
    # Get trending risk phrases
    trending = analyzer.get_trending_phrases(analyzed_articles, top_n=10)
    print("\n  Trending Risk Phrases:")
    for phrase, count in trending:
        print(f"    • {phrase}: {count} mentions")
    
    # =========================================================================
    # STEP 3: Risk Scoring
    # =========================================================================
    print_section("3. RISK SCORING & CATEGORIZATION")
    
    scorer = TreasuryRiskScorer()
    
    # Calculate category risks
    print("\n  Category Risk Assessment:")
    print("  " + "-" * 50)
    
    category_results = {}
    for category in scorer.category_weights.keys():
        result = scorer.calculate_category_risk(analyzed_articles, category)
        category_results[category] = result
        
        # Visual bar
        bar = '█' * int(result['score'] * 20) + '░' * (20 - int(result['score'] * 20))
        trend_icon = {'improving': '↓', 'deteriorating': '↑', 'stable': '→'}
        
        print(f"  {category.replace('_', ' ').title():<20} "
              f"[{bar}] {result['score']:.2f} "
              f"{trend_icon.get(result['trend'], '→')} "
              f"({result['article_count']} articles)")
    
    # Overall risk
    overall_risk = scorer.calculate_overall_risk(analyzed_articles)
    risk_level = scorer.get_risk_level(overall_risk)
    trend = scorer.get_overall_trend(analyzed_articles)
    
    print(f"\n  Overall Risk Score: {overall_risk:.2f}")
    print(f"  Risk Level: {risk_level}")
    print(f"  Trend: {trend}")
    
    # =========================================================================
    # STEP 4: Generate Risk Signals
    # =========================================================================
    print_section("4. RISK SIGNALS & ALERTS")
    
    signals = scorer.generate_risk_signals(analyzed_articles)
    
    if signals:
        print(f"\n  Active Signals: {len(signals)}")
        print("  " + "-" * 50)
        
        for i, signal in enumerate(signals[:10], 1):
            severity_color = {
                'Critical': '🔴',
                'High': '🟠',
                'Medium': '🟡',
                'Low': '🟢'
            }.get(signal.severity, '⚪')
            
            print(f"\n  {i}. {severity_color} [{signal.severity}] "
                  f"{signal.category.replace('_', ' ').title()}")
            print(f"     Score: {signal.score:.2f}")
            print(f"     {signal.description}")
            if signal.source_articles:
                print(f"     Sources:")
                for source in signal.source_articles[:2]:
                    print(f"       - {source}...")
    else:
        print("\n  No active risk signals detected.")
    
    # =========================================================================
    # STEP 5: Trend Analysis
    # =========================================================================
    print_section("5. TREND ANALYSIS")
    
    trend_analyzer = TrendAnalyzer(analyzer)
    
    # Convert to DataFrame for analysis
    collector.articles = analyzed_articles
    df = collector.to_dataframe()
    
    # Daily summary
    daily_summary = trend_analyzer.get_daily_summary(df)
    
    print("\n  Recent Daily Sentiment:")
    print("  " + "-" * 50)
    print(f"  {'Date':<12} {'Sentiment':>10} {'Volatility':>12} {'Articles':>10}")
    print("  " + "-" * 50)
    
    for _, row in daily_summary.tail(7).iterrows():
        sentiment_bar = '▓' if row['avg_sentiment'] > 0 else '░'
        print(f"  {str(row['date']):<12} "
              f"{row['avg_sentiment']:>10.3f} "
              f"{row['sentiment_volatility']:>12.3f} "
              f"{int(row['article_count']):>10}")
    
    # Detect sentiment shifts
    shifts = trend_analyzer.detect_sentiment_shifts(df, threshold=0.4)
    if shifts:
        print(f"\n  Significant Sentiment Shifts Detected: {len(shifts)}")
        for shift in shifts[:3]:
            direction_icon = '📈' if shift['direction'] == 'positive' else '📉'
            print(f"    {direction_icon} {shift['date'].strftime('%Y-%m-%d')}: "
                  f"{shift['change']:+.2f} - {shift['title'][:40]}...")
    
    # =========================================================================
    # STEP 6: Generate Dashboard & Reports
    # =========================================================================
    print_section("6. GENERATING REPORTS & DASHBOARD")
    
    # Generate comprehensive report
    report, dashboard = generate_risk_report(analyzed_articles)
    
    # Save analyzed data
    df.to_csv('outputs/news_articles_analyzed.csv', index=False)
    print("  ✓ Analyzed articles saved to outputs/news_articles_analyzed.csv")
    
    # Save risk report as JSON
    with open('outputs/risk_report.json', 'w') as f:
        json.dump(report, f, indent=2, default=str)
    print("  ✓ Risk report saved to outputs/risk_report.json")
    
    # Save category analysis
    category_df = pd.DataFrame([
        {
            'category': cat,
            'risk_score': res['score'],
            'article_count': res['article_count'],
            'avg_sentiment': res['avg_sentiment'],
            'trend': res['trend']
        }
        for cat, res in category_results.items()
    ])
    category_df.to_csv('outputs/category_risk_analysis.csv', index=False)
    print("  ✓ Category analysis saved to outputs/category_risk_analysis.csv")
    
    # Save signals
    if signals:
        signals_df = pd.DataFrame([
            {
                'timestamp': s.timestamp,
                'category': s.category,
                'severity': s.severity,
                'score': s.score,
                'description': s.description
            }
            for s in signals
        ])
        signals_df.to_csv('outputs/risk_signals.csv', index=False)
        print("  ✓ Risk signals saved to outputs/risk_signals.csv")
    
    print("  ✓ Dashboard saved to outputs/risk_dashboard.png")
    
    # =========================================================================
    # SUMMARY
    # =========================================================================
    print_header("EXECUTIVE SUMMARY")
    
    print(f"""
    Treasury Risk Assessment
    ========================
    
    Overall Risk Score:     {overall_risk:.2f} / 1.00
    Risk Level:             {risk_level}
    Trend:                  {trend}
    
    Key Risk Areas:
    ---------------""")
    
    # Top 3 risk categories
    sorted_categories = sorted(category_results.items(), 
                              key=lambda x: x[1]['score'], reverse=True)
    for i, (cat, res) in enumerate(sorted_categories[:3], 1):
        print(f"    {i}. {cat.replace('_', ' ').title()}: {res['score']:.2f} ({res['trend']})")
    
    print(f"""
    Active Signals:         {len(signals)}
    High/Critical Signals:  {sum(1 for s in signals if s.severity in ['High', 'Critical'])}
    
    Analysis Period:
    ----------------
    Articles Analyzed:      {len(analyzed_articles)}
    Date Range:            {stats['date_range']['start'].strftime('%Y-%m-%d')} to {stats['date_range']['end'].strftime('%Y-%m-%d')}
    Average Sentiment:     {sentiment_summary['avg_sentiment']:.3f}
    
    Recommendations:
    ----------------""")
    
    if overall_risk >= 0.6:
        print("    ⚠️  Consider reducing duration exposure")
        print("    ⚠️  Review credit quality of holdings")
        print("    ⚠️  Increase cash/liquidity buffer")
    elif overall_risk >= 0.4:
        print("    📊 Monitor key risk categories closely")
        print("    📊 Maintain diversification across sectors")
        print("    📊 Review hedge effectiveness")
    else:
        print("    ✅ Current risk levels are manageable")
        print("    ✅ Continue monitoring for trend changes")
        print("    ✅ Opportunistic positioning may be appropriate")
    
    print("\n" + "=" * 70)
    print("  ANALYSIS COMPLETE")
    print("=" * 70)
    
    print("\nOutput files generated:")
    print("  • outputs/news_articles_raw.csv")
    print("  • outputs/news_articles_analyzed.csv")
    print("  • outputs/risk_report.json")
    print("  • outputs/category_risk_analysis.csv")
    print("  • outputs/risk_signals.csv")
    print("  • outputs/risk_dashboard.png")
    print("\n")
    
    return report, dashboard


if __name__ == "__main__":
    report, dashboard = main()
