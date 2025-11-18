"""
Keyword Trend Analysis for TrendRadar AI
Analyzes trending keywords and their sentiment impact on financial markets
"""

import re
import json
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from ..config import config
from ..utils.logging_utils import get_logger
from ..utils.common_utils import DataCache, normalize_text, save_json, load_json
from .sentiment_analyzer import SentimentAnalyzer, SentimentResult, AggregatedSentiment

logger = get_logger(__name__)

@dataclass
class KeywordTrend:
    """Individual keyword trend data"""
    keyword: str
    frequency: int
    sentiment_score: float
    sentiment_confidence: float
    first_seen: datetime
    last_seen: datetime
    contexts: List[str]
    sources: List[str]

@dataclass
class TrendingTopic:
    """Trending topic with multiple related keywords"""
    topic_name: str
    keywords: List[str]
    total_mentions: int
    average_sentiment: float
    sentiment_confidence: float
    trend_direction: str  # "rising", "falling", "stable"
    market_impact_score: float
    confidence: float
    time_span: Tuple[datetime, datetime]

class KeywordExtractor:
    """Extract and analyze financial keywords from text"""
    
    def __init__(self):
        # Financial and crypto-specific terms
        self.financial_keywords = {
            # Crypto terms
            'bitcoin', 'btc', 'ethereum', 'eth', 'crypto', 'cryptocurrency',
            'defi', 'nft', 'blockchain', 'mining', 'hodl', 'altcoin',
            'pump', 'dump', 'moon', 'rocket', 'dip', 'crash', 'rally',
            
            # Traditional finance
            'stock', 'stocks', 'market', 'trading', 'trader', 'broker',
            'bull', 'bear', 'bullish', 'bearish', 'volatile', 'volatility',
            'volume', 'liquidity', 'resistance', 'support', 'breakout',
            'earnings', 'dividend', 'revenue', 'profit', 'loss',
            
            # Market indicators
            'rsi', 'macd', 'ema', 'sma', 'bollinger', 'fibonacci',
            'dow', 'nasdaq', 'sp500', 'ftse', 'nikkei',
            
            # Economic terms
            'inflation', 'deflation', 'recession', 'gdp', 'fed', 'ecb',
            'interest', 'rate', 'monetary', 'fiscal', 'stimulus',
            
            # Action words
            'buy', 'sell', 'hold', 'short', 'long', 'margin', 'leverage'
        }
        
        # Sentiment-bearing words
        self.positive_words = {
            'bullish', 'positive', 'good', 'great', 'excellent', 'amazing',
            'strong', 'robust', 'solid', 'confident', 'optimistic',
            'profit', 'gain', 'rise', 'increase', 'surge', 'rally',
            'breakout', 'momentum', 'accumulation', 'support'
        }
        
        self.negative_words = {
            'bearish', 'negative', 'bad', 'terrible', 'awful', 'weak',
            'declining', 'falling', 'crash', 'dump', 'selloff', 'panic',
            'correction', 'bear', 'drop', 'decline', 'loss', 'risk',
            'concern', 'fear', 'uncertainty', 'volatility'
        }
        
        # Trending patterns
        self.trending_patterns = [
            r'\b(to|the)\s+(moon|mars)\b',
            r'\b(pump|rocket)\s+(it|now)\b',
            r'\b(dip|buy)\s+(the)\s+(dip|opportunity)\b',
            r'\b(hodl|hold)\s+(through)\s+(it|all)\b',
            r'\b(bull|bear)\s+(market|run)\b',
            r'\b(buying|buying)\s+(pressure|dip)\b',
            r'\b(selling|sell)\s+(pressure|off)\b'
        ]
    
    def extract_keywords(self, text: str, min_length: int = 3) -> List[str]:
        """Extract financial keywords from text"""
        if not text:
            return []
        
        # Clean and normalize text
        text = normalize_text(text)
        
        # Extract words
        words = re.findall(r'\b\w+\b', text.lower())
        
        # Filter keywords
        extracted_keywords = []
        for word in words:
            if len(word) >= min_length and word in self.financial_keywords:
                extracted_keywords.append(word)
        
        return extracted_keywords
    
    def extract_phrases(self, text: str) -> List[str]:
        """Extract multi-word financial phrases"""
        if not text:
            return []
        
        text = normalize_text(text)
        phrases = []
        
        # Check for trending patterns
        for pattern in self.trending_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            phrases.extend([' '.join(match) for match in matches])
        
        # Extract common financial phrases
        financial_phrases = [
            'to the moon', 'buy the dip', 'hodl through', 'bull market',
            'bear market', 'pump it', 'dump it', 'breakout pattern',
            'support level', 'resistance level', 'buy pressure',
            'selling pressure', 'technical analysis'
        ]
        
        for phrase in financial_phrases:
            if phrase in text.lower():
                phrases.append(phrase)
        
        return phrases
    
    def get_sentiment_context(self, text: str) -> str:
        """Determine the sentiment context of text"""
        text = normalize_text(text)
        
        # Count sentiment words
        words = text.split()
        positive_count = sum(1 for word in words if word in self.positive_words)
        negative_count = sum(1 for word in words if word in self.negative_words)
        
        if positive_count > negative_count:
            return "positive"
        elif negative_count > positive_count:
            return "negative"
        else:
            return "neutral"

class KeywordTrendAnalyzer:
    """Analyze keyword trends and their market impact"""
    
    def __init__(self, sentiment_analyzer: SentimentAnalyzer):
        self.sentiment_analyzer = sentiment_analyzer
        self.keyword_extractor = KeywordExtractor()
        self.cache = DataCache()
        self.keyword_history = defaultdict(list)  # Store historical data
        self.trend_window = timedelta(hours=24)  # 24-hour trend window
        
        logger.info("Keyword trend analyzer initialized")
    
    def analyze_keyword_trends(self, texts: List[str], 
                             sources: List[str] = None) -> List[KeywordTrend]:
        """Analyze trends for keywords across multiple texts"""
        if sources is None:
            sources = ["unknown"] * len(texts)
        
        keyword_data = defaultdict(lambda: {
            'frequency': 0,
            'sentiment_scores': [],
            'sentiment_confidences': [],
            'contexts': [],
            'sources': [],
            'timestamps': []
        })
        
        current_time = datetime.now()
        
        # Process each text
        for i, text in enumerate(texts):
            if not text:
                continue
            
            source = sources[i] if i < len(sources) else "unknown"
            
            # Extract keywords
            keywords = self.keyword_extractor.extract_keywords(text)
            phrases = self.keyword_extractor.extract_phrases(text)
            all_terms = keywords + phrases
            
            # Get sentiment
            sentiment_result = self.sentiment_analyzer.analyze_text(text, "ensemble")
            
            # Update keyword data
            for term in all_terms:
                if term:
                    keyword_data[term]['frequency'] += 1
                    keyword_data[term]['sentiment_scores'].append(sentiment_result.sentiment_score)
                    keyword_data[term]['sentiment_confidences'].append(sentiment_result.confidence)
                    keyword_data[term]['contexts'].append(self.keyword_extractor.get_sentiment_context(text))
                    keyword_data[term]['sources'].append(source)
                    keyword_data[term]['timestamps'].append(current_time)
        
        # Convert to KeywordTrend objects
        trends = []
        for keyword, data in keyword_data.items():
            if data['frequency'] > 0:
                avg_sentiment = np.mean(data['sentiment_scores'])
                avg_confidence = np.mean(data['sentiment_confidences'])
                
                trends.append(KeywordTrend(
                    keyword=keyword,
                    frequency=data['frequency'],
                    sentiment_score=avg_sentiment,
                    sentiment_confidence=avg_confidence,
                    first_seen=min(data['timestamps']),
                    last_seen=max(data['timestamps']),
                    contexts=data['contexts'],
                    sources=list(set(data['sources']))
                ))
        
        # Sort by frequency
        trends.sort(key=lambda x: x.frequency, reverse=True)
        
        return trends
    
    def identify_trending_topics(self, keyword_trends: List[KeywordTrend], 
                               min_frequency: int = 3) -> List[TrendingTopic]:
        """Identify trending topics from keyword analysis"""
        if not keyword_trends:
            return []
        
        # Filter by minimum frequency
        significant_trends = [t for t in keyword_trends if t.frequency >= min_frequency]
        
        # Group related keywords into topics
        topics = []
        used_keywords = set()
        
        for trend in significant_trends:
            if trend.keyword in used_keywords:
                continue
            
            # Find related keywords
            related_keywords = [trend.keyword]
            related_trends = [trend]
            
            for other_trend in significant_trends:
                if (other_trend.keyword not in used_keywords and 
                    other_trend.keyword != trend.keyword):
                    
                    # Check if keywords are related
                    if self._are_keywords_related(trend.keyword, other_trend.keyword):
                        related_keywords.append(other_trend.keyword)
                        related_trends.append(other_trend)
                        used_keywords.add(other_trend.keyword)
            
            used_keywords.add(trend.keyword)
            
            # Create trending topic
            if len(related_keywords) > 0:
                total_mentions = sum(t.frequency for t in related_trends)
                avg_sentiment = np.mean([t.sentiment_score for t in related_trends])
                avg_confidence = np.mean([t.sentiment_confidence for t in related_trends])
                
                # Determine trend direction
                trend_direction = self._determine_trend_direction(related_trends)
                
                # Calculate market impact score
                market_impact = self._calculate_market_impact(related_trends)
                
                topic = TrendingTopic(
                    topic_name=trend.keyword.title(),
                    keywords=related_keywords,
                    total_mentions=total_mentions,
                    average_sentiment=avg_sentiment,
                    sentiment_confidence=avg_confidence,
                    trend_direction=trend_direction,
                    market_impact_score=market_impact,
                    confidence=np.mean([t.sentiment_confidence for t in related_trends]),
                    time_span=(
                        min(t.first_seen for t in related_trends),
                        max(t.last_seen for t in related_trends)
                    )
                )
                topics.append(topic)
        
        # Sort by market impact
        topics.sort(key=lambda x: x.market_impact_score, reverse=True)
        
        return topics
    
    def _are_keywords_related(self, keyword1: str, keyword2: str) -> bool:
        """Determine if two keywords are related"""
        # Check for direct relationships
        related_pairs = [
            ('bitcoin', 'btc'), ('ethereum', 'eth'), ('crypto', 'cryptocurrency'),
            ('bull', 'bullish'), ('bear', 'bearish'), ('pump', 'moon'),
            ('dump', 'crash'), ('dip', 'buy'), ('rally', 'surge')
        ]
        
        for pair in related_pairs:
            if ((keyword1 == pair[0] and keyword2 == pair[1]) or
                (keyword1 == pair[1] and keyword2 == pair[0])):
                return True
        
        # Check for substring relationships
        if keyword1 in keyword2 or keyword2 in keyword1:
            return True
        
        # Check for common word patterns
        if len(keyword1) > 3 and len(keyword2) > 3:
            # Check for common substrings
            for i in range(min(len(keyword1), len(keyword2)) - 1):
                substring1 = keyword1[i:i+2]
                substring2 = keyword2[i:i+2]
                if substring1 in keyword2 or substring2 in keyword1:
                    return True
        
        return False
    
    def _determine_trend_direction(self, trends: List[KeywordTrend]) -> str:
        """Determine the direction of a trend"""
        if len(trends) < 2:
            return "stable"
        
        # Sort by timestamp
        sorted_trends = sorted(trends, key=lambda x: x.first_seen)
        
        # Calculate trend based on sentiment progression
        if len(sorted_trends) >= 2:
            early_sentiment = np.mean([t.sentiment_score for t in sorted_trends[:len(sorted_trends)//2]])
            late_sentiment = np.mean([t.sentiment_score for t in sorted_trends[len(sorted_trends)//2:]])
            
            sentiment_change = late_sentiment - early_sentiment
            
            if sentiment_change > 0.1:
                return "rising"
            elif sentiment_change < -0.1:
                return "falling"
            else:
                return "stable"
        
        return "stable"
    
    def _calculate_market_impact(self, trends: List[KeywordTrend]) -> float:
        """Calculate potential market impact score for a trend"""
        if not trends:
            return 0.0
        
        # Factors for market impact calculation
        total_frequency = sum(t.frequency for t in trends)
        avg_sentiment = np.mean([t.sentiment_score for t in trends])
        avg_confidence = np.mean([t.sentiment_confidence for t in trends])
        sentiment_volatility = np.std([t.sentiment_score for t in trends])
        
        # Normalize frequency (scale to 0-1)
        frequency_score = min(total_frequency / 20, 1.0)  # Max at 20 mentions
        
        # Weight by sentiment magnitude
        sentiment_magnitude = abs(avg_sentiment)
        
        # Adjust for confidence
        confidence_factor = avg_confidence
        
        # Adjust for volatility (high volatility might indicate uncertainty)
        volatility_penalty = min(sentiment_volatility * 0.5, 0.3)
        
        # Calculate final score
        impact_score = (
            frequency_score * 0.4 +
            sentiment_magnitude * 0.3 +
            confidence_factor * 0.2 +
            (1 - volatility_penalty) * 0.1
        )
        
        return min(impact_score, 1.0)
    
    def get_top_trending_keywords(self, texts: List[str], top_n: int = 10) -> List[Dict[str, Any]]:
        """Get top trending keywords with analysis"""
        keyword_trends = self.analyze_keyword_trends(texts)
        
        if not keyword_trends:
            return []
        
        # Convert to dict format
        top_trends = []
        for trend in keyword_trends[:top_n]:
            top_trends.append({
                'keyword': trend.keyword,
                'frequency': trend.frequency,
                'sentiment_score': round(trend.sentiment_score, 3),
                'sentiment_confidence': round(trend.sentiment_confidence, 3),
                'sentiment_label': 'positive' if trend.sentiment_score > 0.1 
                                 else 'negative' if trend.sentiment_score < -0.1 
                                 else 'neutral',
                'trend_strength': 'strong' if trend.frequency > 5 else 'moderate' if trend.frequency > 2 else 'weak',
                'market_impact_potential': 'high' if abs(trend.sentiment_score) > 0.5 
                                          else 'medium' if abs(trend.sentiment_score) > 0.2 
                                          else 'low'
            })
        
        return top_trends

# Global keyword trend analyzer instance
keyword_analyzer = None

def get_keyword_analyzer() -> KeywordTrendAnalyzer:
    """Get or create keyword trend analyzer instance"""
    global keyword_analyzer
    if keyword_analyzer is None:
        from .sentiment_analyzer import sentiment_analyzer
        keyword_analyzer = KeywordTrendAnalyzer(sentiment_analyzer)
    return keyword_analyzer

# Test function
async def test_keyword_analysis():
    """Test keyword trend analysis functionality"""
    print("Testing keyword trend analysis...")
    
    # Sample financial texts
    test_texts = [
        "Bitcoin is pumping to the moon! Strong bullish momentum in crypto markets",
        "Ethereum price dip presents buying opportunity, hodl through volatility",
        "Bearish sentiment dominates as crypto crash continues",
        "Bull market rally pushes stocks higher on positive earnings",
        "Federal Reserve concerns cause market selloff and volatility spike",
        "Technical analysis shows Bitcoin breakout pattern with strong volume",
        "DeFi tokens surge on institutional adoption news",
        "Market correction expected as overbought conditions persist"
    ]
    
    analyzer = get_keyword_analyzer()
    
    # Test keyword extraction and trends
    print("1. Testing keyword trend analysis...")
    keyword_trends = analyzer.analyze_keyword_trends(test_texts)
    
    print(f"Found {len(keyword_trends)} trending keywords:")
    for trend in keyword_trends[:5]:
        print(f"  - {trend.keyword}: {trend.frequency} mentions, "
              f"sentiment {trend.sentiment_score:.3f}")
    
    # Test trending topics
    print("\n2. Testing trending topics identification...")
    trending_topics = analyzer.identify_trending_topics(keyword_trends, min_frequency=2)
    
    print(f"Found {len(trending_topics)} trending topics:")
    for topic in trending_topics[:3]:
        print(f"  - {topic.topic_name}: {topic.total_mentions} mentions, "
              f"impact {topic.market_impact_score:.3f}, "
              f"trend {topic.trend_direction}")
    
    # Test top keywords summary
    print("\n3. Testing top trending keywords summary...")
    top_keywords = analyzer.get_top_trending_keywords(test_texts, top_n=5)
    
    print("Top trending keywords:")
    for kw in top_keywords:
        print(f"  - {kw['keyword']}: {kw['sentiment_label']} sentiment, "
              f"{kw['market_impact_potential']} market impact")
    
    print("\nKeyword trend analysis test completed!")

if __name__ == "__main__":
    import asyncio
    asyncio.run(test_keyword_analysis())