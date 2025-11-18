"""
Data Collection Module for TrendRadar AI
Handles all market data, news, and social media data collection with async support
"""

import asyncio
import aiohttp
import yfinance as yf
import pandas as pd
import json
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass
import time
from pathlib import Path

from ..config import config
from ..utils.logging_utils import get_logger
from ..utils.common_utils import async_retry, rate_limiter, DataCache, safe_divide

logger = get_logger(__name__)

@dataclass
class MarketData:
    """Standardized market data structure"""
    symbol: str
    timestamp: datetime
    open_price: float
    high_price: float
    low_price: float
    close_price: float
    volume: float
    source: str
    timeframe: str = "1d"

@dataclass
class NewsData:
    """Standardized news data structure"""
    title: str
    content: str
    source: str
    published_at: datetime
    url: str
    sentiment_score: float = 0.0
    keywords: List[str] = None

@dataclass
class SocialData:
    """Standardized social media data structure"""
    platform: str
    content: str
    author: str
    created_at: datetime
    engagement_score: float = 0.0
    sentiment_score: float = 0.0

class BaseDataCollector:
    """Base class for all data collectors"""
    
    def __init__(self, name: str):
        self.name = name
        self.cache = DataCache()
        self.session: Optional[aiohttp.ClientSession] = None
    
    async def __aenter__(self):
        """Async context manager entry"""
        connector = aiohttp.TCPConnector(limit=100)
        timeout = aiohttp.ClientTimeout(total=30)
        self.session = aiohttp.ClientSession(connector=connector, timeout=timeout)
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit"""
        if self.session:
            await self.session.close()
    
    @async_retry(max_retries=3, delay=1.0)
    async def _make_request(self, url: str, params: Dict = None, headers: Dict = None) -> Dict:
        """Make HTTP request with retry logic"""
        if not self.session:
            raise RuntimeError("Session not initialized. Use async context manager.")
        
        start_time = time.time()
        
        try:
            async with self.session.get(url, params=params, headers=headers) as response:
                response_time = time.time() - start_time
                
                # Log API call
                logger.info(f"API Call: {self.name} - {url} - Status: {response.status}")
                
                if response.status == 200:
                    data = await response.json()
                    return data
                else:
                    logger.error(f"API Error: {self.name} - {url} - Status: {response.status}")
                    raise aiohttp.ClientError(f"HTTP {response.status}")
                    
        except Exception as e:
            logger.error(f"Request failed: {self.name} - {url} - Error: {str(e)}")
            raise
    
    def _cache_key(self, endpoint: str, params: Dict = None) -> str:
        """Generate cache key for request"""
        key_data = f"{endpoint}:{json.dumps(params or {}, sort_keys=True)}"
        return f"{self.name}:{hashlib.md5(key_data.encode()).hexdigest()}" if 'hashlib' in globals() else f"{self.name}:{key_data}"

class BinanceDataCollector(BaseDataCollector):
    """Binance API data collector for cryptocurrency data"""
    
    def __init__(self):
        super().__init__("Binance")
    
    async def get_ohlcv_data(self, symbol: str, interval: str = "1d", limit: int = 100) -> List[MarketData]:
        """Get OHLCV data from Binance"""
        cache_key = self._cache_key("ohlcv", {"symbol": symbol, "interval": interval, "limit": limit})
        cached_data = self.cache.get(cache_key)
        if cached_data:
            return cached_data
        
        url = f"{config.api.binance_base_url}/api/v3/klines"
        params = {
            "symbol": symbol,
            "interval": interval,
            "limit": limit
        }
        
        try:
            data = await self._make_request(url, params)
            
            market_data = []
            for kline in data:
                market_data.append(MarketData(
                    symbol=symbol,
                    timestamp=datetime.fromtimestamp(kline[0] / 1000),
                    open_price=float(kline[1]),
                    high_price=float(kline[2]),
                    low_price=float(kline[3]),
                    close_price=float(kline[4]),
                    volume=float(kline[5]),
                    source="Binance",
                    timeframe=interval
                ))
            
            # Cache for 5 minutes
            self.cache.set(cache_key, market_data)
            return market_data
            
        except Exception as e:
            logger.error(f"Failed to get OHLCV data for {symbol}: {str(e)}")
            return []
    
    async def get_24hr_ticker(self, symbol: str = None) -> Dict:
        """Get 24hr ticker price change statistics"""
        if symbol:
            cache_key = f"ticker:{symbol}"
            cached_data = self.cache.get(cache_key)
            if cached_data:
                return cached_data
            
            url = f"{config.api.binance_base_url}/api/v3/ticker/24hr"
            params = {"symbol": symbol}
        else:
            cache_key = "ticker:all"
            cached_data = self.cache.get(cache_key)
            if cached_data:
                return cached_data
            
            url = f"{config.api.binance_base_url}/api/v3/ticker/24hr"
            params = {}
        
        try:
            data = await self._make_request(url, params)
            
            if not symbol:  # Multiple symbols
                # Cache for 1 minute
                self.cache.set(cache_key, data)
            
            return data
            
        except Exception as e:
            logger.error(f"Failed to get 24hr ticker: {str(e)}")
            return {}

class CoingeckoDataCollector(BaseDataCollector):
    """Coingecko API data collector (completely free)"""
    
    def __init__(self):
        super().__init__("Coingecko")
    
    async def get_market_data(self, vs_currency: str = "usd", per_page: int = 100) -> List[Dict]:
        """Get cryptocurrency market data"""
        cache_key = self._cache_key("markets", {"vs_currency": vs_currency, "per_page": per_page})
        cached_data = self.cache.get(cache_key)
        if cached_data:
            return cached_data
        
        url = f"{config.api.coingecko_base_url}/coins/markets"
        params = {
            "vs_currency": vs_currency,
            "order": "market_cap_desc",
            "per_page": per_page,
            "page": 1,
            "sparkline": False
        }
        
        try:
            data = await self._make_request(url, params)
            
            # Cache for 5 minutes
            self.cache.set(cache_key, data)
            return data
            
        except Exception as e:
            logger.error(f"Failed to get market data: {str(e)}")
            return []
    
    async def get_trending_coins(self) -> List[Dict]:
        """Get trending cryptocurrencies"""
        cache_key = "trending"
        cached_data = self.cache.get(cache_key)
        if cached_data:
            return cached_data
        
        url = f"{config.api.coingecko_base_url}/search/trending"
        
        try:
            data = await self._make_request(url)
            trending_coins = data.get("coins", [])
            
            # Cache for 10 minutes
            self.cache.set(cache_key, trending_coins)
            return trending_coins
            
        except Exception as e:
            logger.error(f"Failed to get trending coins: {str(e)}")
            return []

class YahooFinanceDataCollector:
    """Yahoo Finance data collector for stock data"""
    
    def __init__(self):
        self.name = "YahooFinance"
        self.cache = DataCache()
    
    def get_stock_data(self, symbol: str, period: str = "1y", interval: str = "1d") -> pd.DataFrame:
        """Get stock data from Yahoo Finance"""
        cache_key = f"yf_{symbol}_{period}_{interval}"
        cached_data = self.cache.get(cache_key)
        if cached_data is not None:
            return cached_data
        
        try:
            ticker = yf.Ticker(symbol)
            data = ticker.history(period=period, interval=interval)
            
            if not data.empty:
                # Cache for 1 hour
                self.cache.set(cache_key, data)
                return data
            
        except Exception as e:
            logger.error(f"Failed to get stock data for {symbol}: {str(e)}")
        
        return pd.DataFrame()
    
    def get_stock_info(self, symbol: str) -> Dict:
        """Get stock information"""
        cache_key = f"yf_info_{symbol}"
        cached_data = self.cache.get(cache_key)
        if cached_data:
            return cached_data
        
        try:
            ticker = yf.Ticker(symbol)
            info = ticker.info
            
            # Cache for 1 hour
            self.cache.set(cache_key, info)
            return info
            
        except Exception as e:
            logger.error(f"Failed to get stock info for {symbol}: {str(e)}")
            return {}

class NewsDataCollector(BaseDataCollector):
    """News data collector supporting multiple sources"""
    
    def __init__(self):
        super().__init__("News")
        self.sources = {
            "newsapi": self._get_newsapi_data,
            "fallback": self._get_fallback_news
        }
    
    async def get_financial_news(self, query: str = "financial markets", limit: int = 20) -> List[NewsData]:
        """Get financial news from multiple sources"""
        all_news = []
        
        # Try NewsAPI first if key is available
        if config.api.newsapi_key:
            try:
                newsapi_news = await self.sources["newsapi"](query, limit)
                all_news.extend(newsapi_news)
            except Exception as e:
                logger.warning(f"NewsAPI failed: {str(e)}")
        
        # Always try fallback sources
        try:
            fallback_news = await self.sources["fallback"](query, limit)
            all_news.extend(fallback_news)
        except Exception as e:
            logger.warning(f"Fallback news sources failed: {str(e)}")
        
        # Remove duplicates based on title
        unique_news = []
        seen_titles = set()
        
        for news in all_news:
            title_normalized = news.title.lower().strip()
            if title_normalized not in seen_titles:
                seen_titles.add(title_normalized)
                unique_news.append(news)
        
        return unique_news[:limit]
    
    async def _get_newsapi_data(self, query: str, limit: int) -> List[NewsData]:
        """Get news from NewsAPI"""
        if not config.api.newsapi_key:
            raise ValueError("NewsAPI key not configured")
        
        url = f"{config.api.newsapi_base_url}/everything"
        params = {
            "q": query,
            "sortBy": "publishedAt",
            "language": "en",
            "pageSize": min(limit, 100),
            "apiKey": config.api.newsapi_key
        }
        
        data = await self._make_request(url, params)
        articles = data.get("articles", [])
        
        news_data = []
        for article in articles:
            try:
                news_data.append(NewsData(
                    title=article.get("title", ""),
                    content=article.get("description", "") or article.get("content", ""),
                    source=article.get("source", {}).get("name", "Unknown"),
                    published_at=datetime.fromisoformat(
                        article.get("publishedAt", "").replace("Z", "+00:00")
                    ),
                    url=article.get("url", "")
                ))
            except Exception as e:
                logger.warning(f"Failed to parse article: {str(e)}")
        
        return news_data
    
    async def _get_fallback_news(self, query: str, limit: int) -> List[NewsData]:
        """Get news from fallback sources (free alternatives)"""
        # This is a simplified implementation
        # In a real system, you'd integrate with other free news sources
        fallback_news = []
        
        # Mock data for demonstration
        # In practice, you might use RSS feeds or other free APIs
        mock_articles = [
            {
                "title": "Market Analysis: Bitcoin Shows Strong Recovery",
                "description": "Cryptocurrency markets demonstrate resilience amid economic uncertainty",
                "source": "CryptoNews",
                "published_at": datetime.now() - timedelta(hours=2),
                "url": "https://example.com/news1"
            },
            {
                "title": "Tech Stocks Rally on AI Developments", 
                "description": "Major technology companies see gains on artificial intelligence optimism",
                "source": "TechDaily",
                "published_at": datetime.now() - timedelta(hours=1),
                "url": "https://example.com/news2"
            }
        ]
        
        for article in mock_articles:
            fallback_news.append(NewsData(**article))
        
        return fallback_news

class DataCollectionManager:
    """Main data collection orchestrator"""
    
    def __init__(self):
        self.binance = BinanceDataCollector()
        self.coingecko = CoingeckoDataCollector()
        self.yahoo = YahooFinanceDataCollector()
        self.news = NewsDataCollector()
        self.logger = get_logger(__name__)
    
    async def collect_all_data(self, symbols: List[str] = None) -> Dict[str, Any]:
        """Collect all data sources concurrently"""
        if symbols is None:
            symbols = config.data.crypto_symbols + config.data.stock_symbols
        
        self.logger.info(f"Starting data collection for {len(symbols)} symbols")
        
        async with self.binance, self.coingecko, self.news:
            # Create tasks for concurrent execution
            tasks = []
            
            # Crypto data collection
            for symbol in symbols:
                if symbol.endswith('USDT') or symbol.endswith('USD'):
                    tasks.append(self._collect_crypto_data(symbol))
            
            # Stock data collection
            for symbol in symbols:
                if not (symbol.endswith('USDT') or symbol.endswith('USD')):
                    tasks.append(self._collect_stock_data(symbol))
            
            # News collection
            tasks.append(self._collect_news_data())
            
            # Execute all tasks concurrently
            results = await asyncio.gather(*tasks, return_exceptions=True)
            
            # Process results
            collected_data = {
                "timestamp": datetime.now(),
                "crypto_data": [],
                "stock_data": [],
                "news_data": [],
                "errors": []
            }
            
            for i, result in enumerate(results):
                if isinstance(result, Exception):
                    self.logger.error(f"Task {i} failed: {str(result)}")
                    collected_data["errors"].append(str(result))
                elif isinstance(result, list):
                    # Determine which task this was
                    task_index = i
                    if task_index < len(symbols):
                        if symbols[task_index].endswith('USDT') or symbols[task_index].endswith('USD'):
                            collected_data["crypto_data"].extend(result)
                        else:
                            collected_data["stock_data"].extend(result)
                    else:
                        collected_data["news_data"].extend(result)
        
        self.logger.info(f"Data collection completed. "
                        f"Crypto: {len(collected_data['crypto_data'])}, "
                        f"Stock: {len(collected_data['stock_data'])}, "
                        f"News: {len(collected_data['news_data'])}")
        
        return collected_data
    
    async def _collect_crypto_data(self, symbol: str) -> List[MarketData]:
        """Collect cryptocurrency data"""
        try:
            # Get OHLCV data
            ohlcv_data = await self.binance.get_ohlcv_data(symbol, "1d", 30)
            
            # Get market data
            market_data = await self.coingecko.get_market_data()
            
            return ohlcv_data
            
        except Exception as e:
            self.logger.error(f"Failed to collect crypto data for {symbol}: {str(e)}")
            return []
    
    def _collect_stock_data(self, symbol: str) -> List[MarketData]:
        """Collect stock data"""
        try:
            # Get stock OHLCV data
            df = self.yahoo.get_stock_data(symbol, "1mo", "1d")
            
            if df.empty:
                return []
            
            market_data = []
            for index, row in df.iterrows():
                market_data.append(MarketData(
                    symbol=symbol,
                    timestamp=index.to_pydatetime(),
                    open_price=float(row['Open']),
                    high_price=float(row['High']),
                    low_price=float(row['Low']),
                    close_price=float(row['Close']),
                    volume=float(row['Volume']),
                    source="YahooFinance"
                ))
            
            return market_data
            
        except Exception as e:
            self.logger.error(f"Failed to collect stock data for {symbol}: {str(e)}")
            return []
    
    async def _collect_news_data(self) -> List[NewsData]:
        """Collect news data"""
        try:
            news_data = await self.news.get_financial_news("financial markets cryptocurrency", 20)
            return news_data
        except Exception as e:
            self.logger.error(f"Failed to collect news data: {str(e)}")
            return []

# Initialize data collection manager
data_manager = DataCollectionManager()

async def test_data_collection():
    """Test data collection functionality"""
    manager = DataCollectionManager()
    
    print("Testing data collection...")
    
    # Test crypto data
    async with manager.binance:
        crypto_data = await manager.binance.get_ohlcv_data("BTCUSDT", "1d", 10)
        print(f"Crypto data: {len(crypto_data)} records for BTCUSDT")
    
    # Test stock data
    stock_data = manager.yahoo.get_stock_data("AAPL", "1mo", "1d")
    print(f"Stock data: {len(stock_data)} records for AAPL")
    
    # Test news data
    async with manager.news:
        news_data = await manager.news.get_financial_news("bitcoin", 5)
        print(f"News data: {len(news_data)} articles")
    
    print("Data collection test completed!")

if __name__ == "__main__":
    asyncio.run(test_data_collection())