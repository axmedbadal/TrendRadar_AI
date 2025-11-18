"""
Data Factory and Testing Utilities for TrendRadar AI
Provides easy access to data collection with caching and testing capabilities
"""

import asyncio
import json
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Union
from pathlib import Path

from .data_collector import (
    DataCollectionManager, BinanceDataCollector, CoingeckoDataCollector, 
    YahooFinanceDataCollector, NewsDataCollector, MarketData, NewsData
)
from .social_collectors import SocialDataAggregator, RedditDataCollector, TwitterDataCollector
from ..config import config
from ..utils.logging_utils import get_logger
from ..utils.common_utils import save_json, load_json, DataCache

logger = get_logger(__name__)

class DataFactory:
    """Factory class for creating and managing data collection instances"""
    
    def __init__(self):
        self.data_manager = DataCollectionManager()
        self.social_aggregator = SocialDataAggregator()
        self.cache = DataCache()
        self.logger = get_logger(__name__)
    
    async def collect_market_data(self, symbols: List[str] = None, 
                                include_news: bool = True) -> Dict[str, Any]:
        """Collect comprehensive market data"""
        if symbols is None:
            symbols = config.data.crypto_symbols + config.data.stock_symbols
        
        self.logger.info(f"Collecting market data for {len(symbols)} symbols")
        
        # Collect all data concurrently
        market_data = await self.data_manager.collect_all_data(symbols)
        
        if include_news:
            try:
                news_data = await self.data_manager.news.get_financial_news(
                    "financial markets cryptocurrency", 20
                )
                market_data["news_data"] = news_data
            except Exception as e:
                self.logger.error(f"News collection failed: {str(e)}")
                market_data["errors"].append(f"News: {str(e)}")
        
        return market_data
    
    async def collect_social_data(self, topics: List[str] = None) -> Dict[str, Any]:
        """Collect social media sentiment data"""
        if topics is None:
            topics = ["bitcoin", "ethereum", "stock market", "crypto"]
        
        return await self.social_aggregator.collect_social_sentiment(topics)
    
    async def collect_comprehensive_data(self) -> Dict[str, Any]:
        """Collect all available data from all sources"""
        self.logger.info("Starting comprehensive data collection")
        
        # Collect market and social data concurrently
        market_task = self.collect_market_data()
        social_task = self.collect_social_data()
        
        market_data, social_data = await asyncio.gather(market_task, social_task)
        
        comprehensive_data = {
            "timestamp": datetime.now(),
            "market_data": market_data,
            "social_data": social_data,
            "metadata": {
                "symbols_tracked": config.data.crypto_symbols + config.data.stock_symbols,
                "data_sources": ["Binance", "Coingecko", "YahooFinance", "News", "Reddit", "Twitter"],
                "collection_version": "1.0.0"
            }
        }
        
        # Save to cache
        cache_key = f"comprehensive_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.cache.set(cache_key, comprehensive_data)
        
        return comprehensive_data
    
    def save_data_to_files(self, data: Dict[str, Any], base_path: str = "data") -> Dict[str, str]:
        """Save collected data to various file formats"""
        base_path = Path(base_path)
        base_path.mkdir(exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        saved_files = {}
        
        try:
            # Save as JSON
            json_path = base_path / f"data_collection_{timestamp}.json"
            if save_json(data, json_path):
                saved_files["json"] = str(json_path)
            
            # Save market data as CSV
            if "market_data" in data:
                market_data = data["market_data"]
                
                # Save crypto data
                if "crypto_data" in market_data and market_data["crypto_data"]:
                    crypto_df = pd.DataFrame([
                        {
                            "symbol": item.symbol,
                            "timestamp": item.timestamp,
                            "open": item.open_price,
                            "high": item.high_price,
                            "low": item.low_price,
                            "close": item.close_price,
                            "volume": item.volume,
                            "source": item.source
                        } for item in market_data["crypto_data"]
                    ])
                    crypto_path = base_path / f"crypto_data_{timestamp}.csv"
                    crypto_df.to_csv(crypto_path, index=False)
                    saved_files["crypto_csv"] = str(crypto_path)
                
                # Save stock data
                if "stock_data" in market_data and market_data["stock_data"]:
                    stock_df = pd.DataFrame([
                        {
                            "symbol": item.symbol,
                            "timestamp": item.timestamp,
                            "open": item.open_price,
                            "high": item.high_price,
                            "low": item.low_price,
                            "close": item.close_price,
                            "volume": item.volume,
                            "source": item.source
                        } for item in market_data["stock_data"]
                    ])
                    stock_path = base_path / f"stock_data_{timestamp}.csv"
                    stock_df.to_csv(stock_path, index=False)
                    saved_files["stock_csv"] = str(stock_path)
                
                # Save news data
                if "news_data" in market_data and market_data["news_data"]:
                    news_df = pd.DataFrame([
                        {
                            "title": item.title,
                            "content": item.content[:200] + "..." if len(item.content) > 200 else item.content,
                            "source": item.source,
                            "published_at": item.published_at,
                            "url": item.url,
                            "sentiment_score": item.sentiment_score
                        } for item in market_data["news_data"]
                    ])
                    news_path = base_path / f"news_data_{timestamp}.csv"
                    news_df.to_csv(news_path, index=False)
                    saved_files["news_csv"] = str(news_path)
            
            # Save social data as JSON (structured data)
            if "social_data" in data:
                social_path = base_path / f"social_data_{timestamp}.json"
                if save_json(data["social_data"], social_path):
                    saved_files["social_json"] = str(social_path)
            
            self.logger.info(f"Data saved to {len(saved_files)} files")
            
        except Exception as e:
            self.logger.error(f"Failed to save data: {str(e)}")
        
        return saved_files
    
    def load_cached_data(self, cache_key: str = None) -> Optional[Dict[str, Any]]:
        """Load data from cache"""
        if cache_key is None:
            # Find the most recent comprehensive data
            cache_files = list(Path("cache").glob("comprehensive_data_*"))
            if not cache_files:
                return None
            
            latest_cache = max(cache_files, key=lambda x: x.stat().st_mtime)
            cache_key = latest_cache.stem
        
        return self.cache.get(cache_key)
    
    def get_data_summary(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Generate a summary of collected data"""
        summary = {
            "collection_time": data.get("timestamp"),
            "data_sources": [],
            "record_counts": {},
            "date_range": {},
            "symbols_tracked": [],
            "errors": data.get("errors", [])
        }
        
        if "market_data" in data:
            market_data = data["market_data"]
            
            # Count records
            if "crypto_data" in market_data:
                crypto_data = market_data["crypto_data"]
                summary["record_counts"]["crypto_ohlcv"] = len(crypto_data)
                summary["data_sources"].append("Binance")
                if crypto_data:
                    summary["symbols_tracked"].extend([item.symbol for item in crypto_data])
                    dates = [item.timestamp for item in crypto_data]
                    summary["date_range"]["crypto"] = {
                        "earliest": min(dates),
                        "latest": max(dates)
                    }
            
            if "stock_data" in market_data:
                stock_data = market_data["stock_data"]
                summary["record_counts"]["stock_ohlcv"] = len(stock_data)
                summary["data_sources"].append("YahooFinance")
                if stock_data:
                    summary["symbols_tracked"].extend([item.symbol for item in stock_data])
                    dates = [item.timestamp for item in stock_data]
                    summary["date_range"]["stock"] = {
                        "earliest": min(dates),
                        "latest": max(dates)
                    }
            
            if "news_data" in market_data:
                news_data = market_data["news_data"]
                summary["record_counts"]["news_articles"] = len(news_data)
                summary["data_sources"].append("NewsAPI")
                if news_data:
                    dates = [item.published_at for item in news_data]
                    summary["date_range"]["news"] = {
                        "earliest": min(dates),
                        "latest": max(dates)
                    }
        
        if "social_data" in data:
            social_data = data["social_data"]
            
            if "reddit_data" in social_data:
                summary["record_counts"]["reddit_posts"] = len(social_data["reddit_data"])
                summary["data_sources"].append("Reddit")
            
            if "twitter_data" in social_data:
                summary["record_counts"]["twitter_tweets"] = len(social_data["twitter_data"])
                summary["data_sources"].append("Twitter")
            
            if "trends_data" in social_data:
                summary["record_counts"]["trending_searches"] = len(social_data["trends_data"])
                summary["data_sources"].append("GoogleTrends")
        
        # Remove duplicates
        summary["data_sources"] = list(set(summary["data_sources"]))
        summary["symbols_tracked"] = list(set(summary["symbols_tracked"]))
        
        return summary

# Testing and demonstration functions
async def run_data_collection_test():
    """Run a comprehensive test of data collection"""
    print("🚀 Starting TrendRadar AI Data Collection Test")
    print("=" * 50)
    
    factory = DataFactory()
    
    # Test individual collectors
    print("\n1. Testing individual data collectors...")
    
    # Test Binance
    try:
        async with BinanceDataCollector() as binance:
            btc_data = await binance.get_ohlcv_data("BTCUSDT", "1d", 5)
            print(f"   ✓ Binance: Collected {len(btc_data)} BTCUSDT records")
    except Exception as e:
        print(f"   ✗ Binance test failed: {e}")
    
    # Test Coingecko
    try:
        async with CoingeckoDataCollector() as coingecko:
            trending = await coingecko.get_trending_coins()
            print(f"   ✓ Coingecko: Found {len(trending)} trending coins")
    except Exception as e:
        print(f"   ✗ Coingecko test failed: {e}")
    
    # Test Yahoo Finance
    try:
        yahoo = YahooFinanceDataCollector()
        aapl_data = yahoo.get_stock_data("AAPL", "1mo", "1d")
        print(f"   ✓ Yahoo Finance: Collected {len(aapl_data)} AAPL records")
    except Exception as e:
        print(f"   ✗ Yahoo Finance test failed: {e}")
    
    # Test news
    try:
        async with NewsDataCollector() as news:
            financial_news = await news.get_financial_news("bitcoin", 3)
            print(f"   ✓ News: Collected {len(financial_news)} financial news articles")
    except Exception as e:
        print(f"   ✗ News test failed: {e}")
    
    # Test full data collection
    print("\n2. Testing full data collection...")
    try:
        market_data = await factory.collect_market_data(["BTCUSDT", "AAPL"], include_news=True)
        print(f"   ✓ Market data: {len(market_data.get('crypto_data', []))} crypto, {len(market_data.get('stock_data', []))} stock, {len(market_data.get('news_data', []))} news records")
    except Exception as e:
        print(f"   ✗ Market data collection failed: {e}")
    
    # Test social data
    print("\n3. Testing social data collection...")
    try:
        social_data = await factory.collect_social_data(["bitcoin", "ethereum"])
        print(f"   ✓ Social data: {len(social_data.get('reddit_data', []))} Reddit, {len(social_data.get('twitter_data', []))} Twitter posts")
    except Exception as e:
        print(f"   ✗ Social data collection failed: {e}")
    
    # Test comprehensive collection and saving
    print("\n4. Testing comprehensive data collection and saving...")
    try:
        comprehensive_data = await factory.collect_comprehensive_data()
        saved_files = factory.save_data_to_files(comprehensive_data)
        summary = factory.get_data_summary(comprehensive_data)
        
        print(f"   ✓ Comprehensive data collected and saved to {len(saved_files)} files:")
        for file_type, file_path in saved_files.items():
            print(f"     - {file_type}: {file_path}")
        
        print(f"\n   Data Summary:")
        print(f"     - Sources: {', '.join(summary['data_sources'])}")
        print(f"     - Symbols: {', '.join(summary['symbols_tracked'][:5])}{'...' if len(summary['symbols_tracked']) > 5 else ''}")
        for data_type, count in summary['record_counts'].items():
            print(f"     - {data_type}: {count} records")
    
    except Exception as e:
        print(f"   ✗ Comprehensive test failed: {e}")
    
    print("\n" + "=" * 50)
    print("✅ Data collection test completed!")
    print("\nNext steps:")
    print("- Install required dependencies: pip install -r requirements.txt")
    print("- Configure API keys in .env file (optional)")
    print("- Run: python -m data_collectors.data_factory")

if __name__ == "__main__":
    asyncio.run(run_data_collection_test())