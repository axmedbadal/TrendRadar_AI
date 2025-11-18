"""
Feature Engineering Module for TrendRadar AI
Creates technical indicators, price action features, and combined datasets for ML training
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple, Union
from dataclasses import dataclass
from pathlib import Path

# Import logger first to avoid circular dependency
from ..utils.logging_utils import get_logger
logger = get_logger(__name__)

# Technical analysis libraries
try:
    import talib
    TALIB_AVAILABLE = True
except ImportError:
    logger.warning("TA-Lib not available, using pandas-ta fallback")
    talib = None
    TALIB_AVAILABLE = False
import pandas_ta as ta

from ..config import config
from ..utils.common_utils import DataCache, save_json, load_json
from ..data_collectors.data_collector import MarketData, NewsData
from ..sentiment_analysis.sentiment_analyzer import AggregatedSentiment
from ..sentiment_analysis.keyword_analyzer import TrendingTopic

@dataclass
class TechnicalIndicators:
    """Technical analysis indicators"""
    rsi: float
    macd: float
    macd_signal: float
    macd_histogram: float
    ema_9: float
    ema_21: float
    ema_50: float
    ema_200: float
    sma_20: float
    bollinger_upper: float
    bollinger_middle: float
    bollinger_lower: float
    stochastic_k: float
    stochastic_d: float
    williams_r: float
    atr: float
    adx: float

@dataclass
class PriceActionFeatures:
    """Price action and pattern features"""
    open: float
    high: float
    low: float
    close: float
    volume: float
    price_change: float
    price_change_pct: float
    high_low_range: float
    close_to_high_pct: float
    close_to_low_pct: float
    volume_sma_ratio: float
    price_momentum: float
    volatility_14: float

@dataclass
class SentimentFeatures:
    """Sentiment-derived features"""
    overall_sentiment: float
    sentiment_confidence: float
    positive_ratio: float
    negative_ratio: float
    neutral_ratio: float
    keyword_density: float
    trending_score: float
    news_sentiment: float
    social_sentiment: float
    sentiment_momentum: float

@dataclass
class MarketFeatures:
    """Market-wide features"""
    market_dominance: float
    fear_greed_index: float
    total_volume: float
    active_symbols: int
    market_stress: float
    correlation_btc: float
    correlation_btc_24h: float

@dataclass
class MLFeatures:
    """Complete feature set for machine learning"""
    symbol: str
    timestamp: datetime
    technical: TechnicalIndicators
    price_action: PriceActionFeatures
    sentiment: SentimentFeatures
    market: MarketFeatures
    target: float = 0.0  # Target variable for supervised learning

class TechnicalIndicatorCalculator:
    """Calculate technical indicators for financial data"""
    
    def __init__(self):
        self.cache = DataCache()
        logger.info("Technical indicator calculator initialized")
    
    def calculate_all_indicators(self, data: pd.DataFrame) -> TechnicalIndicators:
        """Calculate all technical indicators for a given OHLCV data"""
        if data.empty or len(data) < 20:
            return self._get_default_indicators()
        
        try:
            # Ensure required columns exist
            required_cols = ['open', 'high', 'low', 'close', 'volume']
            if not all(col in data.columns for col in required_cols):
                logger.warning("Missing required OHLCV columns")
                return self._get_default_indicators()
            
            # Calculate indicators using pandas_ta (works in all environments)
            df = data.copy()
            
            # RSI
            rsi = ta.rsi(df['close'], length=14).iloc[-1] if len(df) >= 14 else 50.0
            if pd.isna(rsi):
                rsi = 50.0
            
            # MACD
            macd_data = ta.macd(df['close'])
            macd_val = macd_data['MACD_12_26_9'].iloc[-1] if not macd_data['MACD_12_26_9'].iloc[-1] is pd.NA else 0.0
            macd_signal_val = macd_data['MACDs_12_26_9'].iloc[-1] if not macd_data['MACDs_12_26_9'].iloc[-1] is pd.NA else 0.0
            macd_histogram_val = macd_data['MACDh_12_26_9'].iloc[-1] if not macd_data['MACDh_12_26_9'].iloc[-1] is pd.NA else 0.0
            
            # EMAs
            ema_9 = ta.ema(df['close'], length=9).iloc[-1] if len(df) >= 9 else df['close'].iloc[-1]
            ema_21 = ta.ema(df['close'], length=21).iloc[-1] if len(df) >= 21 else df['close'].iloc[-1]
            ema_50 = ta.ema(df['close'], length=50).iloc[-1] if len(df) >= 50 else df['close'].iloc[-1]
            ema_200 = ta.ema(df['close'], length=200).iloc[-1] if len(df) >= 200 else df['close'].iloc[-1]
            
            # Simple Moving Average
            sma_20 = ta.sma(df['close'], length=20).iloc[-1] if len(df) >= 20 else df['close'].iloc[-1]
            
            # Bollinger Bands
            bb_data = ta.bbands(df['close'], length=20, std=2)
            bb_upper = bb_data['BBU_20_2.0'].iloc[-1] if not bb_data['BBU_20_2.0'].iloc[-1] is pd.NA else df['close'].iloc[-1]
            bb_middle = bb_data['BBM_20_2.0'].iloc[-1] if not bb_data['BBM_20_2.0'].iloc[-1] is pd.NA else df['close'].iloc[-1]
            bb_lower = bb_data['BBL_20_2.0'].iloc[-1] if not bb_data['BBL_20_2.0'].iloc[-1] is pd.NA else df['close'].iloc[-1]
            
            # Stochastic
            stoch_data = ta.stoch(df['high'], df['low'], df['close'])
            stoch_k = stoch_data['STOCHk_14_3_3'].iloc[-1] if not stoch_data['STOCHk_14_3_3'].iloc[-1] is pd.NA else 50.0
            stoch_d = stoch_data['STOCHd_14_3_3'].iloc[-1] if not stoch_data['STOCHd_14_3_3'].iloc[-1] is pd.NA else 50.0
            
            # Williams %R
            williams_r = ta.willr(df['high'], df['low'], df['close'], length=14).iloc[-1] if len(df) >= 14 else -50.0
            if pd.isna(williams_r):
                williams_r = -50.0
            
            # Average True Range
            atr = ta.atr(df['high'], df['low'], df['close'], length=14).iloc[-1] if len(df) >= 14 else 0.0
            if pd.isna(atr):
                atr = 0.0
            
            # ADX
            adx = ta.adx(df['high'], df['low'], df['close'], length=14).iloc[-1] if len(df) >= 14 else 25.0
            if pd.isna(adx):
                adx = 25.0
            
            return TechnicalIndicators(
                rsi=float(rsi),
                macd=float(macd_val),
                macd_signal=float(macd_signal_val),
                macd_histogram=float(macd_histogram_val),
                ema_9=float(ema_9),
                ema_21=float(ema_21),
                ema_50=float(ema_50),
                ema_200=float(ema_200),
                sma_20=float(sma_20),
                bollinger_upper=float(bb_upper),
                bollinger_middle=float(bb_middle),
                bollinger_lower=float(bb_lower),
                stochastic_k=float(stoch_k),
                stochastic_d=float(stoch_d),
                williams_r=float(williams_r),
                atr=float(atr),
                adx=float(adx)
            )
            
        except Exception as e:
            logger.error(f"Failed to calculate technical indicators: {e}")
            return self._get_default_indicators()
    
    def _get_default_indicators(self) -> TechnicalIndicators:
        """Return default technical indicators when calculation fails"""
        return TechnicalIndicators(
            rsi=50.0, macd=0.0, macd_signal=0.0, macd_histogram=0.0,
            ema_9=0.0, ema_21=0.0, ema_50=0.0, ema_200=0.0, sma_20=0.0,
            bollinger_upper=0.0, bollinger_middle=0.0, bollinger_lower=0.0,
            stochastic_k=50.0, stochastic_d=50.0, williams_r=-50.0,
            atr=0.0, adx=25.0
        )

class PriceActionAnalyzer:
    """Analyze price action patterns and behavior"""
    
    def __init__(self):
        self.cache = DataCache()
        logger.info("Price action analyzer initialized")
    
    def calculate_price_action_features(self, current: MarketData, 
                                      historical: pd.DataFrame) -> PriceActionFeatures:
        """Calculate price action features"""
        if historical.empty or len(historical) < 2:
            return self._get_default_price_features(current)
        
        try:
            # Current OHLCV
            open_price = current.open_price
            high_price = current.high_price
            low_price = current.low_price
            close_price = current.close_price
            volume = current.volume
            
            # Price changes
            prev_close = historical['close'].iloc[-1]
            price_change = close_price - prev_close
            price_change_pct = (price_change / prev_close) * 100 if prev_close != 0 else 0.0
            
            # Price ranges
            high_low_range = high_price - low_price
            close_to_high_pct = ((high_price - close_price) / high_price) * 100 if high_price != 0 else 0.0
            close_to_low_pct = ((close_price - low_price) / low_price) * 100 if low_price != 0 else 0.0
            
            # Volume analysis
            volume_sma = historical['volume'].rolling(20).mean().iloc[-1] if len(historical) >= 20 else volume
            volume_sma_ratio = volume / volume_sma if volume_sma != 0 else 1.0
            
            # Price momentum (3-period)
            if len(historical) >= 3:
                momentum_3 = close_price - historical['close'].iloc[-3]
            else:
                momentum_3 = 0.0
            
            # Volatility (14-period)
            returns = historical['close'].pct_change().dropna()
            volatility_14 = returns.rolling(14).std().iloc[-1] * np.sqrt(252) if len(returns) >= 14 else 0.0
            
            return PriceActionFeatures(
                open=open_price,
                high=high_price,
                low=low_price,
                close=close_price,
                volume=volume,
                price_change=price_change,
                price_change_pct=price_change_pct,
                high_low_range=high_low_range,
                close_to_high_pct=close_to_high_pct,
                close_to_low_pct=close_to_low_pct,
                volume_sma_ratio=volume_sma_ratio,
                price_momentum=momentum_3,
                volatility_14=volatility_14
            )
            
        except Exception as e:
            logger.error(f"Failed to calculate price action features: {e}")
            return self._get_default_price_features(current)
    
    def _get_default_price_features(self, current: MarketData) -> PriceActionFeatures:
        """Return default price action features"""
        return PriceActionFeatures(
            open=current.open_price,
            high=current.high_price,
            low=current.low_price,
            close=current.close_price,
            volume=current.volume,
            price_change=0.0,
            price_change_pct=0.0,
            high_low_range=0.0,
            close_to_high_pct=0.0,
            close_to_low_pct=0.0,
            volume_sma_ratio=1.0,
            price_momentum=0.0,
            volatility_14=0.0
        )

class SentimentFeatureExtractor:
    """Extract features from sentiment analysis data"""
    
    def __init__(self):
        self.cache = DataCache()
        logger.info("Sentiment feature extractor initialized")
    
    def extract_sentiment_features(self, sentiment_data: AggregatedSentiment,
                                 keyword_data: List[TrendingTopic] = None) -> SentimentFeatures:
        """Extract features from sentiment analysis"""
        try:
            # Basic sentiment features
            overall_sentiment = sentiment_data.overall_score
            sentiment_confidence = sentiment_data.confidence
            positive_ratio = sentiment_data.positive_ratio
            negative_ratio = sentiment_data.negative_ratio
            neutral_ratio = sentiment_data.neutral_ratio
            
            # Keyword density (number of sentiment-laden keywords per text)
            keyword_density = len(sentiment_data.dominant_keywords) / max(sentiment_data.analysis_count, 1)
            
            # Trending score (based on trending topics)
            trending_score = 0.0
            if keyword_data:
                trending_score = np.mean([topic.market_impact_score for topic in keyword_data])
            
            # News vs social sentiment (would need to be split in real implementation)
            news_sentiment = overall_sentiment  # Placeholder
            social_sentiment = overall_sentiment  # Placeholder
            
            # Sentiment momentum (change over time)
            sentiment_momentum = self._calculate_sentiment_momentum(sentiment_data)
            
            return SentimentFeatures(
                overall_sentiment=overall_sentiment,
                sentiment_confidence=sentiment_confidence,
                positive_ratio=positive_ratio,
                negative_ratio=negative_ratio,
                neutral_ratio=neutral_ratio,
                keyword_density=keyword_density,
                trending_score=trending_score,
                news_sentiment=news_sentiment,
                social_sentiment=social_sentiment,
                sentiment_momentum=sentiment_momentum
            )
            
        except Exception as e:
            logger.error(f"Failed to extract sentiment features: {e}")
            return self._get_default_sentiment_features()
    
    def _calculate_sentiment_momentum(self, sentiment_data: AggregatedSentiment) -> float:
        """Calculate sentiment momentum over time"""
        # This is a simplified version
        # In practice, you'd track sentiment changes over time windows
        if sentiment_data.positive_ratio > sentiment_data.negative_ratio:
            return min(sentiment_data.positive_ratio - sentiment_data.negative_ratio, 1.0)
        elif sentiment_data.negative_ratio > sentiment_data.positive_ratio:
            return max(sentiment_data.negative_ratio - sentiment_data.positive_ratio, -1.0)
        else:
            return 0.0
    
    def _get_default_sentiment_features(self) -> SentimentFeatures:
        """Return default sentiment features"""
        return SentimentFeatures(
            overall_sentiment=0.0,
            sentiment_confidence=0.0,
            positive_ratio=0.33,
            negative_ratio=0.33,
            neutral_ratio=0.34,
            keyword_density=0.0,
            trending_score=0.0,
            news_sentiment=0.0,
            social_sentiment=0.0,
            sentiment_momentum=0.0
        )

class MarketFeatureExtractor:
    """Extract market-wide features"""
    
    def __init__(self):
        self.cache = DataCache()
        logger.info("Market feature extractor initialized")
    
    def extract_market_features(self, market_data: Dict[str, Any]) -> MarketFeatures:
        """Extract market-wide features from collected data"""
        try:
            # Market dominance (BTC dominance in crypto)
            market_dominance = self._calculate_btc_dominance(market_data)
            
            # Fear and greed index (simplified calculation)
            fear_greed_index = self._calculate_fear_greed_index(market_data)
            
            # Total volume across tracked assets
            total_volume = self._calculate_total_volume(market_data)
            
            # Active symbols count
            active_symbols = self._count_active_symbols(market_data)
            
            # Market stress indicator
            market_stress = self._calculate_market_stress(market_data)
            
            # Correlation with Bitcoin
            correlation_btc, correlation_btc_24h = self._calculate_btc_correlations(market_data)
            
            return MarketFeatures(
                market_dominance=market_dominance,
                fear_greed_index=fear_greed_index,
                total_volume=total_volume,
                active_symbols=active_symbols,
                market_stress=market_stress,
                correlation_btc=correlation_btc,
                correlation_btc_24h=correlation_btc_24h
            )
            
        except Exception as e:
            logger.error(f"Failed to extract market features: {e}")
            return self._get_default_market_features()
    
    def _calculate_btc_dominance(self, market_data: Dict[str, Any]) -> float:
        """Calculate Bitcoin market dominance"""
        try:
            crypto_data = market_data.get('crypto_data', [])
            if not crypto_data:
                return 50.0  # Default BTC dominance
            
            # Calculate total market cap and BTC market cap
            total_market_cap = 0.0
            btc_market_cap = 0.0
            
            # This is simplified - in practice, you'd get market cap data
            for data in crypto_data:
                if hasattr(data, 'volume'):  # Using volume as proxy for market cap
                    total_market_cap += data.volume
                    if data.symbol == 'BTCUSDT':
                        btc_market_cap = data.volume
            
            if total_market_cap > 0:
                return (btc_market_cap / total_market_cap) * 100
            else:
                return 50.0
                
        except Exception:
            return 50.0
    
    def _calculate_fear_greed_index(self, market_data: Dict[str, Any]) -> float:
        """Calculate simplified Fear & Greed Index"""
        try:
            # Simplified calculation based on volatility and volume
            crypto_data = market_data.get('crypto_data', [])
            if not crypto_data:
                return 50.0
            
            # Calculate average volatility
            volatilities = []
            for data in crypto_data:
                if hasattr(data, 'volume') and data.volume > 0:
                    # Use volume as volatility proxy (higher volume = more activity/fear)
                    volatilities.append(min(data.volume / 1000000, 100))  # Normalize
            
            if volatilities:
                avg_volatility = np.mean(volatilities)
                # Convert to Fear & Greed scale (0-100)
                return min(avg_volatility, 100)
            else:
                return 50.0
                
        except Exception:
            return 50.0
    
    def _calculate_total_volume(self, market_data: Dict[str, Any]) -> float:
        """Calculate total trading volume"""
        try:
            total_volume = 0.0
            
            # Sum crypto volumes
            crypto_data = market_data.get('crypto_data', [])
            for data in crypto_data:
                if hasattr(data, 'volume'):
                    total_volume += data.volume
            
            # Add stock volumes
            stock_data = market_data.get('stock_data', [])
            for data in stock_data:
                if hasattr(data, 'volume'):
                    total_volume += data.volume
            
            return total_volume
        except Exception:
            return 0.0
    
    def _count_active_symbols(self, market_data: Dict[str, Any]) -> int:
        """Count number of active trading symbols"""
        try:
            count = 0
            
            crypto_data = market_data.get('crypto_data', [])
            stock_data = market_data.get('stock_data', [])
            
            # Count symbols with recent activity (volume > 0)
            for data in crypto_data + stock_data:
                if hasattr(data, 'volume') and data.volume > 0:
                    count += 1
            
            return count
        except Exception:
            return 0
    
    def _calculate_market_stress(self, market_data: Dict[str, Any]) -> float:
        """Calculate market stress indicator"""
        try:
            # Simplified stress calculation based on price volatility
            stress_score = 0.0
            
            # Check price changes across all assets
            all_data = market_data.get('crypto_data', []) + market_data.get('stock_data', [])
            
            for data in all_data:
                if hasattr(data, 'close_price') and hasattr(data, 'open_price'):
                    if data.open_price > 0:
                        price_change_pct = abs((data.close_price - data.open_price) / data.open_price) * 100
                        stress_score += price_change_pct
            
            # Normalize stress score
            if all_data:
                return min(stress_score / len(all_data), 100)
            else:
                return 0.0
                
        except Exception:
            return 0.0
    
    def _calculate_btc_correlations(self, market_data: Dict[str, Any]) -> Tuple[float, float]:
        """Calculate correlation with Bitcoin (placeholder implementation)"""
        # In a real implementation, you would calculate actual correlations
        # For now, return placeholder values
        return 1.0, 1.0  # Perfect correlation with itself
    
    def _get_default_market_features(self) -> MarketFeatures:
        """Return default market features"""
        return MarketFeatures(
            market_dominance=50.0,
            fear_greed_index=50.0,
            total_volume=0.0,
            active_symbols=0,
            market_stress=0.0,
            correlation_btc=1.0,
            correlation_btc_24h=1.0
        )

class FeatureEngineer:
    """Main feature engineering orchestrator"""
    
    def __init__(self):
        self.technical_calculator = TechnicalIndicatorCalculator()
        self.price_action_analyzer = PriceActionAnalyzer()
        self.sentiment_extractor = SentimentFeatureExtractor()
        self.market_extractor = MarketFeatureExtractor()
        self.cache = DataCache()
        
        logger.info("Feature engineer initialized")
    
    def create_ml_features(self, symbol: str, current_data: MarketData,
                         historical_data: pd.DataFrame,
                         sentiment_data: AggregatedSentiment,
                         market_data: Dict[str, Any],
                         keyword_data: List[TrendingTopic] = None) -> MLFeatures:
        """Create complete ML feature set"""
        try:
            # Calculate all feature categories
            technical = self.technical_calculator.calculate_all_indicators(historical_data)
            price_action = self.price_action_analyzer.calculate_price_action_features(
                current_data, historical_data)
            sentiment = self.sentiment_extractor.extract_sentiment_features(
                sentiment_data, keyword_data)
            market = self.market_extractor.extract_market_features(market_data)
            
            # Create ML features object
            ml_features = MLFeatures(
                symbol=symbol,
                timestamp=current_data.timestamp,
                technical=technical,
                price_action=price_action,
                sentiment=sentiment,
                market=market
            )
            
            logger.info(f"Created ML features for {symbol}: {len(ml_features.__dict__)} total features")
            return ml_features
            
        except Exception as e:
            logger.error(f"Failed to create ML features for {symbol}: {e}")
            # Return default features
            return self._create_default_features(symbol, current_data.timestamp)
    
    def create_feature_vector(self, ml_features: MLFeatures) -> np.ndarray:
        """Convert MLFeatures to numerical feature vector for ML models"""
        try:
            # Flatten all features into a single vector
            features = []
            
            # Technical indicators
            technical_attrs = ['rsi', 'macd', 'macd_signal', 'macd_histogram',
                             'ema_9', 'ema_21', 'ema_50', 'ema_200', 'sma_20',
                             'bollinger_upper', 'bollinger_middle', 'bollinger_lower',
                             'stochastic_k', 'stochastic_d', 'williams_r', 'atr', 'adx']
            
            for attr in technical_attrs:
                features.append(getattr(ml_features.technical, attr, 0.0))
            
            # Price action features
            price_action_attrs = ['price_change', 'price_change_pct', 'high_low_range',
                                'close_to_high_pct', 'close_to_low_pct', 'volume_sma_ratio',
                                'price_momentum', 'volatility_14']
            
            for attr in price_action_attrs:
                features.append(getattr(ml_features.price_action, attr, 0.0))
            
            # Sentiment features
            sentiment_attrs = ['overall_sentiment', 'sentiment_confidence', 'positive_ratio',
                             'negative_ratio', 'neutral_ratio', 'keyword_density',
                             'trending_score', 'news_sentiment', 'social_sentiment',
                             'sentiment_momentum']
            
            for attr in sentiment_attrs:
                features.append(getattr(ml_features.sentiment, attr, 0.0))
            
            # Market features
            market_attrs = ['market_dominance', 'fear_greed_index', 'total_volume',
                          'active_symbols', 'market_stress', 'correlation_btc',
                          'correlation_btc_24h']
            
            for attr in market_attrs:
                features.append(getattr(ml_features.market, attr, 0.0))
            
            return np.array(features, dtype=np.float32)
            
        except Exception as e:
            logger.error(f"Failed to create feature vector: {e}")
            return np.zeros(35, dtype=np.float32)  # Default size
    
    def create_dataset(self, ml_features_list: List[MLFeatures]) -> Tuple[np.ndarray, np.ndarray]:
        """Create training dataset from ML features"""
        try:
            if not ml_features_list:
                return np.array([]), np.array([])
            
            # Create feature matrix
            features_matrix = []
            targets = []
            
            for ml_features in ml_features_list:
                feature_vector = self.create_feature_vector(ml_features)
                features_matrix.append(feature_vector)
                targets.append(ml_features.target)
            
            X = np.array(features_matrix)
            y = np.array(targets)
            
            logger.info(f"Created dataset: {X.shape[0]} samples, {X.shape[1]} features")
            return X, y
            
        except Exception as e:
            logger.error(f"Failed to create dataset: {e}")
            return np.array([]), np.array([])
    
    def save_features(self, ml_features: MLFeatures, filename: str = None) -> str:
        """Save ML features to file"""
        if filename is None:
            filename = f"features_{ml_features.symbol}_{ml_features.timestamp.strftime('%Y%m%d_%H%M%S')}.json"
        
        try:
            # Convert to dictionary for JSON serialization
            features_dict = {
                'symbol': ml_features.symbol,
                'timestamp': ml_features.timestamp.isoformat(),
                'technical': ml_features.technical.__dict__,
                'price_action': ml_features.price_action.__dict__,
                'sentiment': ml_features.sentiment.__dict__,
                'market': ml_features.market.__dict__,
                'target': ml_features.target
            }
            
            filepath = Path("data") / "features" / filename
            filepath.parent.mkdir(exist_ok=True)
            
            if save_json(features_dict, filepath):
                logger.info(f"Features saved to {filepath}")
                return str(filepath)
            else:
                logger.error(f"Failed to save features to {filepath}")
                return ""
                
        except Exception as e:
            logger.error(f"Failed to save features: {e}")
            return ""
    
    def _create_default_features(self, symbol: str, timestamp: datetime) -> MLFeatures:
        """Create default features when calculation fails"""
        return MLFeatures(
            symbol=symbol,
            timestamp=timestamp,
            technical=self.technical_calculator._get_default_indicators(),
            price_action=self.price_action_analyzer._get_default_price_features(
                MarketData(symbol, timestamp, 0, 0, 0, 0, 0, "", "")),
            sentiment=self.sentiment_extractor._get_default_sentiment_features(),
            market=self.market_extractor._get_default_market_features()
        )

# Global feature engineer instance
feature_engineer = FeatureEngineer()

# Test function
def test_feature_engineering():
    """Test feature engineering functionality"""
    print("Testing feature engineering...")
    
    # Create sample data
    from ..data_collectors.data_collector import MarketData
    from ..sentiment_analysis.sentiment_analyzer import AggregatedSentiment
    from datetime import datetime
    
    # Sample market data
    current_data = MarketData(
        symbol="BTCUSDT",
        timestamp=datetime.now(),
        open_price=50000.0,
        high_price=51000.0,
        low_price=49000.0,
        close_price=50500.0,
        volume=1000000.0,
        source="test"
    )
    
    # Create sample historical data
    dates = pd.date_range(start=datetime.now() - timedelta(days=30), periods=30, freq='D')
    np.random.seed(42)  # For reproducible results
    base_price = 50000
    
    historical_data = pd.DataFrame({
        'open': [base_price + np.random.normal(0, 1000) for _ in range(30)],
        'high': [base_price + abs(np.random.normal(0, 1000)) for _ in range(30)],
        'low': [base_price - abs(np.random.normal(0, 1000)) for _ in range(30)],
        'close': [base_price + np.random.normal(0, 1000) for _ in range(30)],
        'volume': [np.random.uniform(500000, 1500000) for _ in range(30)]
    }, index=dates)
    
    # Ensure high >= max(open, close) and low <= min(open, close)
    for i in range(30):
        high_val = max(historical_data.iloc[i]['open'], historical_data.iloc[i]['close'])
        low_val = min(historical_data.iloc[i]['open'], historical_data.iloc[i]['close'])
        historical_data.iloc[i, historical_data.columns.get_loc('high')] = max(high_val, historical_data.iloc[i]['high'])
        historical_data.iloc[i, historical_data.columns.get_loc('low')] = min(low_val, historical_data.iloc[i]['low'])
    
    # Sample sentiment data
    sentiment_data = AggregatedSentiment(
        overall_score=0.2,
        confidence=0.7,
        positive_ratio=0.6,
        negative_ratio=0.2,
        neutral_ratio=0.2,
        dominant_keywords=['bitcoin', 'bullish'],
        sentiment_trend="improving",
        analysis_count=100,
        time_period=(datetime.now() - timedelta(hours=1), datetime.now())
    )
    
    # Sample market data
    market_data = {'crypto_data': [current_data], 'stock_data': []}
    
    # Test feature engineering
    print("1. Testing feature creation...")
    ml_features = feature_engineer.create_ml_features(
        "BTCUSDT", current_data, historical_data, sentiment_data, market_data
    )
    
    print(f"Created ML features for {ml_features.symbol}")
    print(f"Technical RSI: {ml_features.technical.rsi:.2f}")
    print(f"Price change: {ml_features.price_action.price_change_pct:.2f}%")
    print(f"Sentiment score: {ml_features.sentiment.overall_sentiment:.3f}")
    
    # Test feature vector creation
    print("\n2. Testing feature vector creation...")
    feature_vector = feature_engineer.create_feature_vector(ml_features)
    print(f"Feature vector shape: {feature_vector.shape}")
    print(f"Feature vector sample: {feature_vector[:5]}")
    
    # Test dataset creation
    print("\n3. Testing dataset creation...")
    ml_features.target = 1.0  # Set target
    X, y = feature_engineer.create_dataset([ml_features])
    print(f"Dataset shape: X={X.shape}, y={y.shape}")
    
    # Test feature saving
    print("\n4. Testing feature saving...")
    saved_path = feature_engineer.save_features(ml_features)
    if saved_path:
        print(f"Features saved to: {saved_path}")
    
    print("\nFeature engineering test completed!")

if __name__ == "__main__":
    test_feature_engineering()