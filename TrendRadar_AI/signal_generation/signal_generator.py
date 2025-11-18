"""
Signal Generation Engine for TrendRadar AI
Generates trading signals based on trend predictions, confidence levels, and market conditions
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple, Union
from dataclasses import dataclass, asdict
from pathlib import Path
import json

from ..config import config
from ..utils.logging_utils import get_logger
from ..utils.common_utils import DataCache, save_json, load_json
from ..ml_models.trend_predictor import PredictionResult, get_prediction_system

logger = get_logger(__name__)

@dataclass
class TradingSignal:
    """Trading signal with all relevant information"""
    symbol: str
    signal_type: str  # "BUY", "SELL", "HOLD"
    timestamp: datetime
    trend_score: float  # 0-1 scale
    confidence: float  # 0-1 scale
    entry_price: float
    target_price: float = 0.0
    stop_loss: float = 0.0
    risk_reward_ratio: float = 0.0
    time_horizon: str = "1d"
    reasoning: str = ""
    risk_level: str = "MEDIUM"  # LOW, MEDIUM, HIGH
    position_size: str = "STANDARD"  # SMALL, STANDARD, LARGE
    technical_confluence: List[str] = None
    sentiment_factors: List[str] = None
    market_conditions: str = "NORMAL"
    valid_until: datetime = None
    signal_id: str = ""

@dataclass
class SignalPerformance:
    """Signal performance tracking"""
    signal_id: str
    symbol: str
    entry_time: datetime
    entry_price: float
    exit_time: Optional[datetime] = None
    exit_price: Optional[float] = None
    signal_type: str = ""
    outcome: Optional[str] = None  # "WIN", "LOSS", "PENDING"
    profit_loss: Optional[float] = None
    profit_loss_pct: Optional[float] = None
    hold_duration: Optional[timedelta] = None
    max_profit: Optional[float] = None
    max_loss: Optional[float] = None

class SignalValidator:
    """Validates trading signals before generation"""
    
    def __init__(self):
        self.min_confidence = config.signal.low_confidence
        self.max_daily_signals = 10  # Per symbol per day
        self.min_trend_score_change = 0.1  # Minimum change to generate new signal
        self.cooldown_period = timedelta(hours=4)  # Minimum time between signals
        
        logger.info("Signal validator initialized")
    
    def validate_signal(self, prediction: PredictionResult, 
                       current_price: float,
                       recent_signals: List[TradingSignal] = None) -> Tuple[bool, str]:
        """Validate if signal should be generated"""
        try:
            # Check confidence threshold
            if prediction.confidence < self.min_confidence:
                return False, f"Confidence too low: {prediction.confidence:.3f} < {self.min_confidence}"
            
            # Check trend score change (if recent signal exists)
            if recent_signals:
                latest_signal = max(recent_signals, key=lambda x: x.timestamp)
                trend_change = abs(prediction.trend_score - latest_signal.trend_score)
                if trend_change < self.min_trend_score_change:
                    return False, f"Trend score change too small: {trend_change:.3f}"
            
            # Check cooldown period
            if recent_signals:
                latest_signal = max(recent_signals, key=lambda x: x.timestamp)
                time_since_last = datetime.now() - latest_signal.timestamp
                if time_since_last < self.cooldown_period:
                    return False, f"Cooldown period active: {time_since_last} < {self.cooldown_period}"
            
            # Check daily signal limit
            if recent_signals:
                today_signals = [
                    s for s in recent_signals 
                    if s.symbol == prediction.symbol and 
                       s.timestamp.date() == datetime.now().date()
                ]
                if len(today_signals) >= self.max_daily_signals:
                    return False, f"Daily signal limit reached: {len(today_signals)}/{self.max_daily_signals}"
            
            return True, "Signal validation passed"
            
        except Exception as e:
            logger.error(f"Signal validation failed: {e}")
            return False, f"Validation error: {str(e)}"
    
    def validate_price_data(self, current_price: float, 
                          historical_prices: List[float] = None) -> bool:
        """Validate price data quality"""
        try:
            # Check for valid price
            if current_price <= 0:
                return False
            
            # Check for extreme price changes
            if historical_prices and len(historical_prices) > 0:
                recent_price = historical_prices[-1]
                if recent_price > 0:
                    price_change_pct = abs((current_price - recent_price) / recent_price) * 100
                    if price_change_pct > 50:  # More than 50% change
                        logger.warning(f"Extreme price change detected: {price_change_pct:.1f}%")
                        return False
            
            return True
            
        except Exception as e:
            logger.error(f"Price validation failed: {e}")
            return False

class RiskManager:
    """Manages risk and position sizing for trading signals"""
    
    def __init__(self):
        self.risk_limits = {
            'LOW': {'max_position_pct': 5, 'stop_loss_pct': 2, 'target_return_pct': 6},
            'MEDIUM': {'max_position_pct': 10, 'stop_loss_pct': 3, 'target_return_pct': 9},
            'HIGH': {'max_position_pct': 20, 'stop_loss_pct': 5, 'target_return_pct': 15}
        }
        
        self.max_portfolio_risk = 15  # Maximum percentage of portfolio at risk
        
        logger.info("Risk manager initialized")
    
    def calculate_position_size(self, signal: TradingSignal, 
                              account_balance: float = 10000,
                              existing_positions: List[TradingSignal] = None) -> Dict[str, float]:
        """Calculate position size and risk parameters"""
        try:
            # Get risk parameters for signal risk level
            risk_params = self.risk_limits[signal.risk_level]
            
            # Calculate position size based on confidence
            base_position_pct = risk_params['max_position_pct']
            confidence_multiplier = signal.confidence
            
            # Adjust position size based on confidence
            adjusted_position_pct = base_position_pct * confidence_multiplier
            
            # Calculate position size in currency
            position_size = (account_balance * adjusted_position_pct) / 100
            
            # Calculate target and stop loss prices
            if signal.signal_type == "BUY":
                target_price = signal.entry_price * (1 + risk_params['target_return_pct'] / 100)
                stop_loss = signal.entry_price * (1 - risk_params['stop_loss_pct'] / 100)
            elif signal.signal_type == "SELL":
                target_price = signal.entry_price * (1 - risk_params['target_return_pct'] / 100)
                stop_loss = signal.entry_price * (1 + risk_params['stop_loss_pct'] / 100)
            else:  # HOLD
                target_price = signal.entry_price
                stop_loss = signal.entry_price
            
            # Calculate risk-reward ratio
            if signal.signal_type in ["BUY", "SELL"]:
                if signal.signal_type == "BUY":
                    risk_amount = signal.entry_price - stop_loss
                    reward_amount = target_price - signal.entry_price
                else:  # SELL
                    risk_amount = stop_loss - signal.entry_price
                    reward_amount = signal.entry_price - target_price
                
                risk_reward_ratio = reward_amount / risk_amount if risk_amount > 0 else 0
            else:
                risk_reward_ratio = 0
            
            # Check portfolio risk
            if existing_positions:
                total_risk = sum(
                    pos.position_size * pos.confidence 
                    for pos in existing_positions 
                    if pos.signal_type in ["BUY", "SELL"]
                )
                total_risk_pct = (total_risk / account_balance) * 100
                
                if total_risk_pct > self.max_portfolio_risk:
                    # Reduce position size
                    reduction_factor = self.max_portfolio_risk / total_risk_pct
                    position_size *= reduction_factor
                    adjusted_position_pct *= reduction_factor
            
            return {
                'position_size_currency': position_size,
                'position_size_pct': adjusted_position_pct,
                'target_price': target_price,
                'stop_loss': stop_loss,
                'risk_reward_ratio': risk_reward_ratio,
                'risk_amount': abs(signal.entry_price - stop_loss),
                'reward_amount': abs(target_price - signal.entry_price)
            }
            
        except Exception as e:
            logger.error(f"Position sizing calculation failed: {e}")
            return {
                'position_size_currency': 0,
                'position_size_pct': 0,
                'target_price': signal.entry_price,
                'stop_loss': signal.entry_price,
                'risk_reward_ratio': 0,
                'risk_amount': 0,
                'reward_amount': 0
            }
    
    def assess_risk_level(self, prediction: PredictionResult, 
                         market_conditions: Dict[str, float] = None) -> str:
        """Assess risk level for signal"""
        try:
            risk_score = 0
            
            # Confidence-based risk
            if prediction.confidence < 0.4:
                risk_score += 3
            elif prediction.confidence < 0.6:
                risk_score += 2
            elif prediction.confidence < 0.8:
                risk_score += 1
            
            # Trend score extremity
            trend_extremity = abs(prediction.trend_score - 0.5) * 2
            if trend_extremity > 0.8:
                risk_score += 1
            
            # Market condition adjustments
            if market_conditions:
                volatility = market_conditions.get('volatility', 0.5)
                if volatility > 0.8:
                    risk_score += 2
                elif volatility > 0.6:
                    risk_score += 1
                
                market_stress = market_conditions.get('stress', 0.5)
                if market_stress > 0.7:
                    risk_score += 1
            
            # Determine risk level
            if risk_score >= 4:
                return "HIGH"
            elif risk_score >= 2:
                return "MEDIUM"
            else:
                return "LOW"
                
        except Exception as e:
            logger.error(f"Risk assessment failed: {e}")
            return "MEDIUM"

class SignalGenerator:
    """Main signal generation engine"""
    
    def __init__(self):
        self.validator = SignalValidator()
        self.risk_manager = RiskManager()
        self.prediction_system = get_prediction_system()
        self.signal_cache = DataCache()
        self.signal_history = []
        
        # Signal thresholds
        self.buy_threshold = config.signal.buy_threshold
        self.sell_threshold = config.signal.sell_threshold
        self.hold_range = config.signal.hold_threshold_range
        
        logger.info("Signal generator initialized")
    
    def generate_signal(self, prediction: PredictionResult, 
                       current_price: float,
                       symbol: str,
                       market_conditions: Dict[str, float] = None) -> Optional[TradingSignal]:
        """Generate trading signal from prediction"""
        try:
            logger.info(f"Generating signal for {symbol}")
            
            # Validate prediction data
            is_valid, validation_msg = self.validator.validate_signal(
                prediction, current_price, self.signal_history)
            
            if not is_valid:
                logger.info(f"Signal validation failed for {symbol}: {validation_msg}")
                return None
            
            # Validate price data
            if not self.validator.validate_price_data(current_price):
                logger.warning(f"Invalid price data for {symbol}: {current_price}")
                return None
            
            # Determine signal type based on trend score
            trend_score = prediction.trend_score
            
            if trend_score >= self.buy_threshold:
                signal_type = "BUY"
            elif trend_score <= self.sell_threshold:
                signal_type = "SELL"
            else:
                signal_type = "HOLD"
            
            # Assess risk level
            risk_level = self.risk_manager.assess_risk_level(prediction, market_conditions)
            
            # Calculate position sizing
            position_data = self.risk_manager.calculate_position_size(
                TradingSignal(
                    symbol=symbol,
                    signal_type=signal_type,
                    timestamp=datetime.now(),
                    trend_score=trend_score,
                    confidence=prediction.confidence,
                    entry_price=current_price,
                    risk_level=risk_level
                )
            )
            
            # Generate signal reasoning
            reasoning = self._generate_reasoning(prediction, signal_type, trend_score)
            
            # Create signal
            signal = TradingSignal(
                symbol=symbol,
                signal_type=signal_type,
                timestamp=datetime.now(),
                trend_score=trend_score,
                confidence=prediction.confidence,
                entry_price=current_price,
                target_price=position_data['target_price'],
                stop_loss=position_data['stop_loss'],
                risk_reward_ratio=position_data['risk_reward_ratio'],
                time_horizon=prediction.time_horizon,
                reasoning=reasoning,
                risk_level=risk_level,
                position_size=self._determine_position_size_level(position_data['position_size_pct']),
                technical_confluence=self._identify_technical_confluence(prediction),
                sentiment_factors=self._identify_sentiment_factors(prediction),
                market_conditions=self._assess_market_conditions(market_conditions),
                valid_until=datetime.now() + timedelta(hours=24),
                signal_id=f"{symbol}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            )
            
            # Add to history
            self.signal_history.append(signal)
            
            # Cache signal
            cache_key = f"signal_{symbol}_{signal.signal_id}"
            self.signal_cache.set(cache_key, signal)
            
            logger.info(f"Signal generated for {symbol}: {signal_type} "
                       f"(Score: {trend_score:.3f}, Confidence: {prediction.confidence:.3f})")
            
            return signal
            
        except Exception as e:
            logger.error(f"Signal generation failed for {symbol}: {e}")
            return None
    
    def generate_multiple_signals(self, predictions: List[PredictionResult],
                                current_prices: Dict[str, float],
                                market_conditions: Dict[str, float] = None) -> List[TradingSignal]:
        """Generate signals for multiple symbols"""
        signals = []
        
        for prediction in predictions:
            try:
                symbol = prediction.symbol
                if symbol not in current_prices:
                    logger.warning(f"No price data for {symbol}")
                    continue
                
                current_price = current_prices[symbol]
                
                signal = self.generate_signal(
                    prediction, current_price, symbol, market_conditions)
                
                if signal:
                    signals.append(signal)
                
            except Exception as e:
                logger.error(f"Failed to generate signal for {prediction.symbol}: {e}")
                continue
        
        # Sort signals by confidence and risk-reward ratio
        signals.sort(key=lambda s: (s.confidence, s.risk_reward_ratio), reverse=True)
        
        logger.info(f"Generated {len(signals)} signals from {len(predictions)} predictions")
        return signals
    
    def _generate_reasoning(self, prediction: PredictionResult, 
                          signal_type: str, trend_score: float) -> str:
        """Generate human-readable reasoning for signal"""
        try:
            factors = []
            
            # Technical factors
            if prediction.contributing_factors:
                top_factors = sorted(
                    prediction.contributing_factors.items(),
                    key=lambda x: abs(x[1]), reverse=True
                )[:3]
                
                for factor, value in top_factors:
                    factors.append(f"{factor}: {value:.3f}")
            
            # Sentiment factors
            if hasattr(prediction, 'sentiment_score'):
                sentiment_desc = "bullish" if prediction.sentiment_score > 0.1 else \
                               "bearish" if prediction.sentiment_score < -0.1 else "neutral"
                factors.append(f"sentiment: {sentiment_desc}")
            
            # Market conditions
            if signal_type == "BUY":
                reasoning = f"Bullish signal based on {trend_score:.3f} trend score. "
                reasoning += f"Confidence: {prediction.confidence:.3f}. "
            elif signal_type == "SELL":
                reasoning = f"Bearish signal based on {trend_score:.3f} trend score. "
                reasoning += f"Confidence: {prediction.confidence:.3f}. "
            else:
                reasoning = f"Neutral/holding signal based on {trend_score:.3f} trend score. "
                reasoning += f"Confidence: {prediction.confidence:.3f}. "
            
            if factors:
                reasoning += f"Key factors: {', '.join(factors[:3])}"
            
            return reasoning
            
        except Exception as e:
            logger.error(f"Reasoning generation failed: {e}")
            return f"Signal generated with {trend_score:.3f} trend score and {prediction.confidence:.3f} confidence"
    
    def _identify_technical_confluence(self, prediction: PredictionResult) -> List[str]:
        """Identify technical factors contributing to signal"""
        confluence = []
        
        try:
            if prediction.contributing_factors:
                # Check for common technical indicators
                if any('rsi' in factor.lower() for factor in prediction.contributing_factors.keys()):
                    confluence.append("RSI levels")
                
                if any('macd' in factor.lower() for factor in prediction.contributing_factors.keys()):
                    confluence.append("MACD signal")
                
                if any('ema' in factor.lower() for factor in prediction.contributing_factors.keys()):
                    confluence.append("EMA trend")
                
                if any('bollinger' in factor.lower() for factor in prediction.contributing_factors.keys()):
                    confluence.append("Bollinger Bands")
                
                if any('volume' in factor.lower() for factor in prediction.contributing_factors.keys()):
                    confluence.append("Volume analysis")
            
            # Add trend score-based confluence
            if prediction.trend_score > 0.8:
                confluence.append("Strong trend")
            elif prediction.trend_score < 0.2:
                confluence.append("Weak trend")
            
        except Exception as e:
            logger.error(f"Technical confluence identification failed: {e}")
        
        return confluence[:3]  # Return top 3 factors
    
    def _identify_sentiment_factors(self, prediction: PredictionResult) -> List[str]:
        """Identify sentiment factors contributing to signal"""
        factors = []
        
        try:
            if prediction.contributing_factors:
                sentiment_related = [
                    factor for factor in prediction.contributing_factors.keys()
                    if any(word in factor.lower() for word in ['sentiment', 'news', 'social', 'fear', 'greed'])
                ]
                
                factors.extend(sentiment_related[:2])
            
            # Add general sentiment indicators
            if hasattr(prediction, 'sentiment_score'):
                if prediction.sentiment_score > 0.3:
                    factors.append("Positive market sentiment")
                elif prediction.sentiment_score < -0.3:
                    factors.append("Negative market sentiment")
                else:
                    factors.append("Neutral market sentiment")
            
        except Exception as e:
            logger.error(f"Sentiment factors identification failed: {e}")
        
        return factors[:3]  # Return top 3 factors
    
    def _assess_market_conditions(self, market_conditions: Dict[str, float] = None) -> str:
        """Assess overall market conditions"""
        if not market_conditions:
            return "NORMAL"
        
        try:
            volatility = market_conditions.get('volatility', 0.5)
            stress = market_conditions.get('stress', 0.5)
            fear_greed = market_conditions.get('fear_greed_index', 50)
            
            if volatility > 0.8 or stress > 0.8:
                return "HIGH_VOLATILITY"
            elif fear_greed < 25:
                return "EXTREME_FEAR"
            elif fear_greed > 75:
                return "EXTREME_GREED"
            elif volatility > 0.6:
                return "ELEVATED_VOLATILITY"
            else:
                return "NORMAL"
                
        except Exception as e:
            logger.error(f"Market conditions assessment failed: {e}")
            return "NORMAL"
    
    def _determine_position_size_level(self, position_pct: float) -> str:
        """Determine position size level from percentage"""
        if position_pct < 3:
            return "SMALL"
        elif position_pct < 8:
            return "STANDARD"
        else:
            return "LARGE"
    
    def save_signal(self, signal: TradingSignal, filename: str = None) -> str:
        """Save signal to file"""
        try:
            if filename is None:
                filename = f"signal_{signal.signal_id}.json"
            
            filepath = Path("output") / "signals" / filename
            filepath.parent.mkdir(parents=True, exist_ok=True)
            
            # Convert to dictionary
            signal_dict = asdict(signal)
            signal_dict['timestamp'] = signal.timestamp.isoformat()
            if signal.valid_until:
                signal_dict['valid_until'] = signal.valid_until.isoformat()
            
            if save_json(signal_dict, filepath):
                logger.info(f"Signal saved to {filepath}")
                return str(filepath)
            else:
                logger.error(f"Failed to save signal to {filepath}")
                return ""
                
        except Exception as e:
            logger.error(f"Signal save failed: {e}")
            return ""
    
    def load_signal_history(self, symbol: str = None) -> List[TradingSignal]:
        """Load signal history"""
        try:
            if symbol:
                # Load signals for specific symbol
                cache_key = f"signal_{symbol}_*"
                # This would need to be implemented with proper file loading
                pass
            else:
                # Load all signals from cache/history
                return self.signal_history
                
        except Exception as e:
            logger.error(f"Failed to load signal history: {e}")
            return []
    
    def get_signal_summary(self) -> Dict[str, Any]:
        """Get summary of all generated signals"""
        try:
            if not self.signal_history:
                return {"total_signals": 0}
            
            # Calculate statistics
            total_signals = len(self.signal_history)
            signal_types = {}
            confidence_stats = []
            risk_levels = {}
            
            for signal in self.signal_history:
                # Count signal types
                signal_types[signal.signal_type] = signal_types.get(signal.signal_type, 0) + 1
                
                # Collect confidence scores
                confidence_stats.append(signal.confidence)
                
                # Count risk levels
                risk_levels[signal.risk_level] = risk_levels.get(signal.risk_level, 0) + 1
            
            return {
                "total_signals": total_signals,
                "signal_types": signal_types,
                "average_confidence": np.mean(confidence_stats) if confidence_stats else 0,
                "risk_levels": risk_levels,
                "latest_signal": self.signal_history[-1].signal_id if self.signal_history else None,
                "date_range": {
                    "earliest": min(s.timestamp for s in self.signal_history).isoformat(),
                    "latest": max(s.timestamp for s in self.signal_history).isoformat()
                } if self.signal_history else None
            }
            
        except Exception as e:
            logger.error(f"Signal summary generation failed: {e}")
            return {"error": str(e)}

# Global signal generator instance
signal_generator = None

def get_signal_generator() -> SignalGenerator:
    """Get or create signal generator instance"""
    global signal_generator
    if signal_generator is None:
        signal_generator = SignalGenerator()
    return signal_generator

# Test function
def test_signal_generation():
    """Test signal generation functionality"""
    print("Testing signal generation...")
    
    # Create sample prediction
    from ..ml_models.trend_predictor import PredictionResult
    from datetime import datetime
    
    prediction = PredictionResult(
        symbol="BTCUSDT",
        timestamp=datetime.now(),
        trend_score=0.75,  # Strong bullish
        prediction=0.8,
        confidence=0.85,
        prediction_direction="bullish",
        time_horizon="1d",
        model_used="ensemble",
        features_used=35,
        contributing_factors={"technical_score": 0.8, "sentiment_score": 0.7}
    )
    
    # Test signal generation
    generator = get_signal_generator()
    
    print("1. Testing individual signal generation...")
    signal = generator.generate_signal(
        prediction=prediction,
        current_price=50000.0,
        symbol="BTCUSDT"
    )
    
    if signal:
        print(f"Signal generated: {signal.signal_type}")
        print(f"  Entry Price: ${signal.entry_price:,.2f}")
        print(f"  Target Price: ${signal.target_price:,.2f}")
        print(f"  Stop Loss: ${signal.stop_loss:,.2f}")
        print(f"  Risk/Reward: {signal.risk_reward_ratio:.2f}")
        print(f"  Risk Level: {signal.risk_level}")
        print(f"  Reasoning: {signal.reasoning}")
    else:
        print("No signal generated")
    
    # Test multiple signal generation
    print("\n2. Testing multiple signal generation...")
    predictions = [
        PredictionResult(
            symbol="ETHUSDT",
            timestamp=datetime.now(),
            trend_score=0.25,  # Bearish
            prediction=0.3,
            confidence=0.8,
            prediction_direction="bearish",
            time_horizon="1d",
            model_used="ensemble",
            features_used=35,
            contributing_factors={"technical_score": 0.2, "sentiment_score": 0.3}
        ),
        PredictionResult(
            symbol="ADAUSDT",
            timestamp=datetime.now(),
            trend_score=0.55,  # Neutral
            prediction=0.5,
            confidence=0.6,
            prediction_direction="neutral",
            time_horizon="1d",
            model_used="ensemble",
            features_used=35,
            contributing_factors={"technical_score": 0.5, "sentiment_score": 0.6}
        )
    ]
    
    current_prices = {"ETHUSDT": 3000.0, "ADAUSDT": 1.5}
    
    signals = generator.generate_multiple_signals(predictions, current_prices)
    print(f"Generated {len(signals)} signals from {len(predictions)} predictions")
    
    for signal in signals:
        print(f"  {signal.symbol}: {signal.signal_type} (Confidence: {signal.confidence:.3f})")
    
    # Test signal summary
    print("\n3. Testing signal summary...")
    summary = generator.get_signal_summary()
    print(f"Signal Summary: {summary}")
    
    print("\nSignal generation test completed!")

if __name__ == "__main__":
    test_signal_generation()