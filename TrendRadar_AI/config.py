"""
TrendRadar AI Configuration Settings
Centralized configuration for all API endpoints, model parameters, and system settings
"""

import os
from dataclasses import dataclass
from typing import Dict, List, Optional

@dataclass
class APIConfig:
    """API configuration settings"""
    # Binance API (Free tier)
    binance_api_key: str = ""
    binance_secret_key: str = ""
    binance_base_url: str = "https://api.binance.com"
    binance_testnet_url: str = "https://testnet.binance.vision"
    
    # NewsAPI (Free tier - 1000 requests/month)
    newsapi_key: str = ""
    newsapi_base_url: str = "https://newsapi.org/v2"
    
    # Alpha Vantage (Free tier - 5 requests/minute, 500 requests/day)
    alpha_vantage_key: str = ""
    alpha_vantage_base_url: str = "https://www.alphavantage.co/query"
    
    # Coingecko API (Completely free)
    coingecko_base_url: str = "https://api.coingecko.com/api/v3"
    
    # Reddit API (Free with registration)
    reddit_client_id: str = ""
    reddit_client_secret: str = ""
    reddit_user_agent: str = "TrendRadar-AI/1.0"
    reddit_base_url: str = "https://www.reddit.com"
    
    # Twitter API v2 (Free tier available)
    twitter_bearer_token: str = ""
    twitter_base_url: str = "https://api.twitter.com/2"
    
    # Google Trends (Free, no API key needed)
    google_trends_base_url: str = "https://trends.google.com/trends/api"

@dataclass
class ModelConfig:
    """Machine learning model configuration"""
    # LSTM Model Parameters
    lstm_sequence_length: int = 60  # Use last 60 days to predict next day
    lstm_features: int = 10  # Number of input features
    lstm_hidden_units: int = 50
    lstm_epochs: int = 50
    lstm_batch_size: int = 32
    lstm_learning_rate: float = 0.001
    
    # Model Paths
    model_save_path: str = "models"
    model_name: str = "trend_lstm_model.h5"
    
    # Sentiment Model
    sentiment_model_path: str = "models/sentiment_model.pkl"
    sentiment_vocab_size: int = 10000

@dataclass
class DataConfig:
    """Data collection and processing configuration"""
    # Data Collection Settings
    data_collection_interval: int = 300  # 5 minutes in seconds
    max_retries: int = 3
    retry_delay: int = 5  # seconds
    
    # Symbols to track
    crypto_symbols: List[str] = None
    stock_symbols: List[str] = None
    
    # Technical Indicators
    rsi_period: int = 14
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    ema_periods: List[int] = None
    
    # Sentiment Analysis
    news_sources: List[str] = None
    reddit_subreddits: List[str] = None
    
    def __post_init__(self):
        if self.crypto_symbols is None:
            self.crypto_symbols = ["BTCUSDT", "ETHUSDT", "ADAUSDT", "DOTUSDT", "LINKUSDT"]
        
        if self.stock_symbols is None:
            self.stock_symbols = ["AAPL", "GOOGL", "MSFT", "AMZN", "TSLA"]
        
        if self.ema_periods is None:
            self.ema_periods = [9, 21, 50, 200]
        
        if self.news_sources is None:
            self.news_sources = ["reuters.com", "bloomberg.com", "cnbc.com", "marketwatch.com"]
        
        if self.reddit_subreddits is None:
            self.reddit_subreddits = ["CryptoCurrency", "investing", "StockMarket", "worldnews"]

@dataclass
class SignalConfig:
    """Trading signal generation configuration"""
    # Signal Thresholds
    buy_threshold: float = 0.7
    sell_threshold: float = 0.3
    hold_threshold_range: tuple = (0.3, 0.7)
    
    # Confidence Levels
    high_confidence: float = 0.8
    medium_confidence: float = 0.6
    low_confidence: float = 0.4
    
    # Signal Weighting
    technical_weight: float = 0.4
    sentiment_weight: float = 0.3
    trend_weight: float = 0.3

@dataclass
class SystemConfig:
    """System-wide configuration"""
    # Logging
    log_level: str = "INFO"
    log_format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    log_file: str = "logs/trendradar.log"
    
    # Output Settings
    output_dir: str = "cache/exports"
    csv_output: bool = True
    json_output: bool = True
    console_output: bool = True
    
    # Performance
    max_workers: int = 4
    request_timeout: int = 30
    cache_expiry: int = 3600  # 1 hour

class Config:
    """Main configuration class"""
    
    def __init__(self):
        # Load environment variables
        self.api = APIConfig()
        self.model = ModelConfig()
        self.data = DataConfig()
        self.signal = SignalConfig()
        self.system = SystemConfig()
        
        # Load API keys from environment variables if available
        self._load_env_variables()
    
    def _load_env_variables(self):
        """Load configuration from environment variables"""
        # Binance
        if os.getenv("BINANCE_API_KEY"):
            self.api.binance_api_key = os.getenv("BINANCE_API_KEY")
        if os.getenv("BINANCE_SECRET_KEY"):
            self.api.binance_secret_key = os.getenv("BINANCE_SECRET_KEY")
        
        # NewsAPI
        if os.getenv("NEWSAPI_KEY"):
            self.api.newsapi_key = os.getenv("NEWSAPI_KEY")
        
        # Alpha Vantage
        if os.getenv("ALPHA_VANTAGE_KEY"):
            self.api.alpha_vantage_key = os.getenv("ALPHA_VANTAGE_KEY")
        
        # Reddit
        if os.getenv("REDDIT_CLIENT_ID"):
            self.api.reddit_client_id = os.getenv("REDDIT_CLIENT_ID")
        if os.getenv("REDDIT_CLIENT_SECRET"):
            self.api.reddit_client_secret = os.getenv("REDDIT_CLIENT_SECRET")
        
        # Twitter
        if os.getenv("TWITTER_BEARER_TOKEN"):
            self.api.twitter_bearer_token = os.getenv("TWITTER_BEARER_TOKEN")
    
    def validate_config(self) -> bool:
        """Validate configuration settings"""
        try:
            # Check if required directories exist
            os.makedirs(self.model.model_save_path, exist_ok=True)
            os.makedirs("logs", exist_ok=True)
            os.makedirs(self.system.output_dir, exist_ok=True)
            
            # Validate API keys for services that require them
            required_apis = []
            if not self.api.binance_api_key:
                required_apis.append("Binance (optional for public data)")
            if not self.api.newsapi_key:
                required_apis.append("NewsAPI (optional, will use free alternatives)")
            
            if required_apis:
                print(f"Optional API keys not set: {', '.join(required_apis)}")
                print("System will work with free alternatives where possible.")
            
            return True
        except Exception as e:
            print(f"Configuration validation failed: {e}")
            return False
    
    def get_api_endpoints(self) -> Dict[str, str]:
        """Get all API endpoint URLs"""
        return {
            "binance": {
                "klines": f"{self.api.binance_base_url}/api/v3/klines",
                "ticker": f"{self.api.binance_base_url}/api/v3/ticker/24hr",
                "info": f"{self.api.binance_base_url}/api/v3/exchangeInfo"
            },
            "newsapi": {
                "everything": f"{self.api.newsapi_base_url}/everything",
                "top_headlines": f"{self.api.newsapi_base_url}/top-headlines",
                "sources": f"{self.api.newsapi_base_url}/sources"
            },
            "coingecko": {
                "coins": f"{self.api.coingecko_base_url}/coins",
                "markets": f"{self.api.coingecko_base_url}/coins/markets",
                "trending": f"{self.api.coingecko_base_url}/search/trending"
            },
            "reddit": {
                "oauth": f"{self.api.reddit_base_url}/api/v1/access_token",
                "subreddit": f"{self.api.reddit_base_url}/r/{{subreddit}}",
                "search": f"{self.api.reddit_base_url}/search"
            }
        }

# Global configuration instance
config = Config()