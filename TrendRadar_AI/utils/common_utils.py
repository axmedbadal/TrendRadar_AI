"""
General utility functions for TrendRadar AI
"""

import asyncio
import hashlib
import json
import pickle
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Union, Tuple
import requests
from functools import wraps

# Data validation and cleaning utilities
def validate_symbol(symbol: str, symbol_type: str = "crypto") -> bool:
    """Validate trading symbol format"""
    if not symbol or not isinstance(symbol, str):
        return False
    
    symbol = symbol.upper().strip()
    
    if symbol_type == "crypto":
        # Crypto symbols typically end with USDT, USD, BTC, etc.
        valid_suffixes = ["USDT", "USD", "BTC", "ETH", "EUR", "GBP"]
        return any(symbol.endswith(suffix) for suffix in valid_suffixes)
    elif symbol_type == "stock":
        # Stock symbols are typically 1-5 letters
        return len(symbol) <= 5 and symbol.isalpha()
    
    return True

def clean_price_data(price: Union[str, float, int]) -> float:
    """Clean and validate price data"""
    if price is None:
        return 0.0
    
    try:
        if isinstance(price, str):
            # Remove common currency symbols and formatting
            price = price.replace('$', '').replace(',', '').replace(' ', '')
        return float(price)
    except (ValueError, TypeError):
        return 0.0

def normalize_text(text: str) -> str:
    """Normalize text for processing"""
    if not text:
        return ""
    
    # Basic text normalization
    text = text.lower().strip()
    # Remove extra whitespace
    text = ' '.join(text.split())
    return text

# Time and date utilities
def parse_timestamp(timestamp: Union[str, int, float, datetime]) -> datetime:
    """Parse various timestamp formats"""
    if isinstance(timestamp, datetime):
        return timestamp
    elif isinstance(timestamp, (int, float)):
        return datetime.fromtimestamp(timestamp)
    elif isinstance(timestamp, str):
        # Try multiple date formats
        formats = [
            "%Y-%m-%d %H:%M:%S",
            "%Y-%m-%d",
            "%Y/%m/%d %H:%M:%S",
            "%Y/%m/%d",
            "%d/%m/%Y",
            "%m/%d/%Y",
            "%Y-%m-%dT%H:%M:%SZ",
            "%Y-%m-%dT%H:%M:%S.%fZ"
        ]
        
        for fmt in formats:
            try:
                return datetime.strptime(timestamp, fmt)
            except ValueError:
                continue
        
        # If no format works, try to parse as timestamp
        try:
            return datetime.fromtimestamp(float(timestamp))
        except ValueError:
            pass
    
    raise ValueError(f"Unable to parse timestamp: {timestamp}")

def get_timeframe_hours(timeframe: str) -> int:
    """Convert timeframe string to hours"""
    timeframe_map = {
        "1m": 0.017,    # 1 minute
        "5m": 0.083,    # 5 minutes
        "15m": 0.25,    # 15 minutes
        "30m": 0.5,     # 30 minutes
        "1h": 1,        # 1 hour
        "4h": 4,        # 4 hours
        "1d": 24,       # 1 day
        "1w": 168,      # 1 week
        "1M": 720       # 1 month (30 days)
    }
    return timeframe_map.get(timeframe, 24)  # Default to 1 day

# Caching utilities
class DataCache:
    """Simple file-based cache for data storage"""
    
    def __init__(self, cache_dir: str = "cache", expiry_seconds: int = 3600):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
        self.expiry_seconds = expiry_seconds
    
    def _get_cache_path(self, key: str) -> Path:
        """Get cache file path for a key"""
        # Create hash of key to avoid filesystem issues
        key_hash = hashlib.md5(key.encode()).hexdigest()
        return self.cache_dir / f"{key_hash}.cache"
    
    def get(self, key: str) -> Optional[Any]:
        """Get data from cache"""
        cache_path = self._get_cache_path(key)
        
        if not cache_path.exists():
            return None
        
        try:
            # Check if cache is expired
            file_age = time.time() - cache_path.stat().st_mtime
            if file_age > self.expiry_seconds:
                cache_path.unlink()
                return None
            
            # Load cached data
            with open(cache_path, 'rb') as f:
                return pickle.load(f)
        except Exception:
            return None
    
    def set(self, key: str, data: Any) -> None:
        """Store data in cache"""
        cache_path = self._get_cache_path(key)
        
        try:
            with open(cache_path, 'wb') as f:
                pickle.dump(data, f)
        except Exception as e:
            print(f"Cache write error: {e}")
    
    def clear(self, pattern: str = "*") -> None:
        """Clear cache files matching pattern"""
        import glob
        pattern_path = self.cache_dir / pattern
        for cache_file in glob.glob(str(pattern_path)):
            try:
                Path(cache_file).unlink()
            except Exception:
                pass
    
    def cleanup_expired(self) -> int:
        """Remove expired cache files"""
        cleaned = 0
        current_time = time.time()
        
        for cache_file in self.cache_dir.glob("*.cache"):
            try:
                file_age = current_time - cache_file.stat().st_mtime
                if file_age > self.expiry_seconds:
                    cache_file.unlink()
                    cleaned += 1
            except Exception:
                pass
        
        return cleaned

# Async utilities
def async_retry(max_retries: int = 3, delay: float = 1.0, backoff: float = 2.0):
    """Decorator for async function retries"""
    def decorator(func):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            last_exception = None
            current_delay = delay
            
            for attempt in range(max_retries + 1):
                try:
                    return await func(*args, **kwargs)
                except Exception as e:
                    last_exception = e
                    if attempt < max_retries:
                        await asyncio.sleep(current_delay)
                        current_delay *= backoff
                    else:
                        break
            
            raise last_exception
        return wrapper
    return decorator

def rate_limiter(calls_per_second: float = 1.0):
    """Decorator to limit rate of function calls"""
    min_interval = 1.0 / calls_per_second
    last_called = [0.0]
    
    def decorator(func):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            elapsed = time.time() - last_called[0]
            if elapsed < min_interval:
                await asyncio.sleep(min_interval - elapsed)
            
            last_called[0] = time.time()
            return await func(*args, **kwargs)
        return wrapper
    return decorator

# Data processing utilities
def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Safely divide two numbers"""
    try:
        if denominator == 0:
            return default
        return numerator / denominator
    except (TypeError, ValueError):
        return default

def calculate_percentage_change(old_value: float, new_value: float) -> float:
    """Calculate percentage change between two values"""
    if old_value == 0:
        return 0.0
    return ((new_value - old_value) / old_value) * 100

def moving_average(data: List[float], window: int) -> List[float]:
    """Calculate simple moving average"""
    if len(data) < window:
        return []
    
    result = []
    for i in range(window - 1, len(data)):
        avg = sum(data[i - window + 1:i + 1]) / window
        result.append(avg)
    
    return result

def calculate_rsi(prices: List[float], period: int = 14) -> List[float]:
    """Calculate Relative Strength Index"""
    if len(prices) < period + 1:
        return []
    
    deltas = [prices[i] - prices[i-1] for i in range(1, len(prices))]
    gains = [d if d > 0 else 0 for d in deltas]
    losses = [-d if d < 0 else 0 for d in deltas]
    
    # Calculate initial averages
    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period
    
    rsi_values = []
    
    for i in range(period, len(gains)):
        # Use Wilder's smoothing
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period
        
        if avg_loss == 0:
            rsi = 100
        else:
            rs = avg_gain / avg_loss
            rsi = 100 - (100 / (1 + rs))
        
        rsi_values.append(rsi)
    
    return rsi_values

# File and data utilities
def save_json(data: Any, file_path: Union[str, Path], indent: int = 2) -> bool:
    """Save data to JSON file"""
    try:
        file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(file_path, 'w') as f:
            json.dump(data, f, indent=indent, default=str)
        return True
    except Exception:
        return False

def load_json(file_path: Union[str, Path]) -> Optional[Any]:
    """Load data from JSON file"""
    try:
        file_path = Path(file_path)
        with open(file_path, 'r') as f:
            return json.load(f)
    except Exception:
        return None

def create_directory_structure(base_path: str, subdirs: List[str]) -> None:
    """Create directory structure"""
    base_path = Path(base_path)
    base_path.mkdir(exist_ok=True)
    
    for subdir in subdirs:
        (base_path / subdir).mkdir(exist_ok=True)

# API utilities
def check_api_health(url: str, timeout: int = 10) -> Tuple[bool, float]:
    """Check API endpoint health and response time"""
    try:
        start_time = time.time()
        response = requests.get(url, timeout=timeout)
        response_time = time.time() - start_time
        
        is_healthy = response.status_code < 400
        return is_healthy, response_time
    except Exception:
        return False, 0.0

# Mathematical utilities
def normalize_value(value: float, min_val: float, max_val: float) -> float:
    """Normalize value to 0-1 range"""
    if max_val == min_val:
        return 0.0
    return (value - min_val) / (max_val - min_val)

def sigmoid(x: float) -> float:
    """Calculate sigmoid function"""
    import math
    return 1 / (1 + math.exp(-x))

def softmax(x: List[float]) -> List[float]:
    """Calculate softmax function"""
    import math
    max_x = max(x)
    exp_x = [math.exp(i - max_x) for i in x]
    sum_exp_x = sum(exp_x)
    return [i / sum_exp_x for i in exp_x]

# Configuration utilities
def merge_configs(*configs: Dict) -> Dict:
    """Merge multiple configuration dictionaries"""
    result = {}
    for config in configs:
        if isinstance(config, dict):
            result.update(config)
    return result

def get_nested_value(data: Dict, key_path: str, default: Any = None) -> Any:
    """Get value from nested dictionary using dot notation"""
    keys = key_path.split('.')
    current = data
    
    try:
        for key in keys:
            current = current[key]
        return current
    except (KeyError, TypeError):
        return default

# Global cache instance
cache = DataCache()

# Initialize common directories
def initialize_directories():
    """Create necessary directories for the application"""
    directories = [
        "logs",
        "cache", 
        "data",
        "models",
        "output",
        "tests"
    ]
    
    for directory in directories:
        Path(directory).mkdir(exist_ok=True)

if __name__ == "__main__":
    # Test utilities
    print("Testing utility functions...")
    
    # Test timestamp parsing
    test_time = parse_timestamp("2023-12-01 12:00:00")
    print(f"Parsed timestamp: {test_time}")
    
    # Test price cleaning
    dirty_price = "$1,234.56"
    clean_price = clean_price_data(dirty_price)
    print(f"Cleaned price: {clean_price}")
    
    # Test symbol validation
    print(f"BTCUSDT valid: {validate_symbol('BTCUSDT', 'crypto')}")
    print(f"AAPL valid: {validate_symbol('AAPL', 'stock')}")
    
    # Test cache
    cache.set("test_key", {"data": "test_value"})
    cached_data = cache.get("test_key")
    print(f"Cached data: {cached_data}")
    
    print("Utility functions ready!")