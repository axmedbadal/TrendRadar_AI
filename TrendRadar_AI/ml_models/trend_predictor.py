"""
Machine Learning Prediction System for TrendRadar AI
LSTM-based trend prediction with multi-timeframe analysis and model validation
"""

import numpy as np
import pandas as pd
import pickle
import joblib
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple, Union
from dataclasses import dataclass
from pathlib import Path
import warnings

# Machine learning libraries
try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential, Model, load_model
    from tensorflow.keras.layers import LSTM, Dense, Dropout, Input, Concatenate, BatchNormalization
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
    from tensorflow.keras.regularizers import l2
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    tf = None
    # Create a dummy Model class for type hints
    class Model:
        pass
    Sequential = Model
    load_model = lambda x: None
    print("TensorFlow not available, will use scikit-learn fallback")

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from ..config import config
from ..utils.logging_utils import get_logger
from ..utils.common_utils import DataCache, save_json, load_json
from ..feature_engineering.feature_engineer import MLFeatures, feature_engineer

logger = get_logger(__name__)

@dataclass
class PredictionResult:
    """Prediction result with confidence metrics"""
    symbol: str
    timestamp: datetime
    trend_score: float  # 0-1 scale
    prediction: float  # Raw prediction value
    confidence: float  # 0-1 scale
    prediction_direction: str  # "bullish", "bearish", "neutral"
    time_horizon: str  # "1h", "4h", "1d", "1w"
    model_used: str
    features_used: int
    contributing_factors: Dict[str, float]

@dataclass
class ModelPerformance:
    """Model performance metrics"""
    model_name: str
    mse: float
    mae: float
    r2_score: float
    accuracy: float  # For directional prediction
    precision: float
    recall: float
    f1_score: float
    validation_samples: int
    training_time: float
    model_size: float  # MB

class TrendScoringAlgorithm:
    """Algorithm to convert raw predictions to trend scores (0-1 scale)"""
    
    def __init__(self):
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.thresholds = {
            'strong_bullish': 0.8,
            'bullish': 0.6,
            'neutral_high': 0.55,
            'neutral_low': 0.45,
            'bearish': 0.4,
            'strong_bearish': 0.2
        }
    
    def normalize_prediction(self, raw_prediction: float, 
                           historical_predictions: List[float] = None) -> float:
        """Normalize raw prediction to 0-1 scale"""
        try:
            if historical_predictions is None:
                # Use default normalization
                # Assume predictions are typically in range of -1 to 1 or 0 to 1
                if -1 <= raw_prediction <= 1:
                    # Convert -1,1 range to 0,1
                    normalized = (raw_prediction + 1) / 2
                elif 0 <= raw_prediction <= 1:
                    normalized = raw_prediction
                else:
                    # Use sigmoid for unbounded predictions
                    normalized = 1 / (1 + np.exp(-raw_prediction))
                
                return max(0.0, min(1.0, normalized))
            
            else:
                # Use historical data for normalization
                all_values = historical_predictions + [raw_prediction]
                normalized_values = self.scaler.fit_transform(np.array(all_values).reshape(-1, 1))
                return normalized_values[-1, 0]
                
        except Exception as e:
            logger.warning(f"Failed to normalize prediction: {e}")
            # Fallback sigmoid
            return 1 / (1 + np.exp(-raw_prediction))
    
    def calculate_confidence(self, prediction: float, 
                           feature_variance: float = 0.0,
                           recent_volatility: float = 0.0) -> float:
        """Calculate prediction confidence based on various factors"""
        try:
            # Base confidence from prediction extremity
            extremity = abs(prediction - 0.5) * 2  # 0 to 1
            
            # Adjust for feature variance (higher variance = lower confidence)
            variance_penalty = min(feature_variance * 0.1, 0.3)
            
            # Adjust for recent volatility (higher volatility = lower confidence)
            volatility_penalty = min(recent_volatility * 0.2, 0.2)
            
            # Calculate final confidence
            confidence = extremity - variance_penalty - volatility_penalty
            
            return max(0.1, min(1.0, confidence))
            
        except Exception as e:
            logger.warning(f"Failed to calculate confidence: {e}")
            return 0.5
    
    def determine_direction(self, trend_score: float) -> str:
        """Determine prediction direction from trend score"""
        if trend_score >= self.thresholds['strong_bullish']:
            return "strong_bullish"
        elif trend_score >= self.thresholds['bullish']:
            return "bullish"
        elif trend_score >= self.thresholds['neutral_high']:
            return "neutral"
        elif trend_score >= self.thresholds['bearish']:
            return "bearish"
        else:
            return "strong_bearish"

class LSTMTrendPredictor:
    """LSTM-based trend prediction model"""
    
    def __init__(self, sequence_length: int = 60, features_count: int = 35):
        self.sequence_length = sequence_length
        self.features_count = features_count
        self.model = None
        self.scaler = MinMaxScaler()
        self.scoring_algorithm = TrendScoringAlgorithm()
        self.model_dir = Path(config.model.model_save_path)
        self.model_dir.mkdir(exist_ok=True)
        
        self.logger = get_logger(__name__)
        self.logger.info(f"LSTM predictor initialized: sequence_length={sequence_length}, features={features_count}")
    
    def build_lstm_model(self) -> Model:
        """Build LSTM architecture"""
        if not TENSORFLOW_AVAILABLE:
            raise RuntimeError("TensorFlow not available")
        
        try:
            model = Sequential([
                # Input layer
                Input(shape=(self.sequence_length, self.features_count)),
                
                # First LSTM layer
                LSTM(64, return_sequences=True, kernel_regularizer=l2(0.001)),
                BatchNormalization(),
                Dropout(0.2),
                
                # Second LSTM layer
                LSTM(32, return_sequences=False, kernel_regularizer=l2(0.001)),
                BatchNormalization(),
                Dropout(0.2),
                
                # Dense layers
                Dense(16, activation='relu', kernel_regularizer=l2(0.001)),
                Dropout(0.1),
                Dense(8, activation='relu'),
                Dropout(0.1),
                
                # Output layer
                Dense(1, activation='linear')
            ])
            
            # Compile model
            model.compile(
                optimizer=Adam(learning_rate=config.model.lstm_learning_rate),
                loss='mse',
                metrics=['mae']
            )
            
            self.logger.info("LSTM model built successfully")
            return model
            
        except Exception as e:
            self.logger.error(f"Failed to build LSTM model: {e}")
            raise
    
    def prepare_sequences(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare sequences for LSTM training"""
        try:
            sequences, targets = [], []
            
            for i in range(self.sequence_length, len(X)):
                # Sequence of features
                sequences.append(X[i-self.sequence_length:i])
                # Target (next period trend)
                targets.append(y[i])
            
            return np.array(sequences), np.array(targets)
            
        except Exception as e:
            self.logger.error(f"Failed to prepare sequences: {e}")
            return np.array([]), np.array([])
    
    def train(self, X: np.ndarray, y: np.ndarray, 
             validation_split: float = 0.2) -> Dict[str, Any]:
        """Train LSTM model"""
        if not TENSORFLOW_AVAILABLE:
            raise RuntimeError("TensorFlow not available")
        
        try:
            self.logger.info(f"Training LSTM model with {len(X)} samples")
            start_time = datetime.now()
            
            # Build model
            self.model = self.build_lstm_model()
            
            # Prepare sequences
            X_seq, y_seq = self.prepare_sequences(X, y)
            
            if len(X_seq) == 0:
                raise ValueError("No valid sequences created")
            
            # Split data
            split_idx = int(len(X_seq) * (1 - validation_split))
            X_train, X_val = X_seq[:split_idx], X_seq[split_idx:]
            y_train, y_val = y_seq[:split_idx], y_seq[split_idx:]
            
            # Callbacks
            callbacks = [
                EarlyStopping(
                    monitor='val_loss',
                    patience=10,
                    restore_best_weights=True
                ),
                ReduceLROnPlateau(
                    monitor='val_loss',
                    factor=0.5,
                    patience=5,
                    min_lr=1e-6
                ),
                ModelCheckpoint(
                    str(self.model_dir / "lstm_best_model.h5"),
                    monitor='val_loss',
                    save_best_only=True
                )
            ]
            
            # Train model
            history = self.model.fit(
                X_train, y_train,
                validation_data=(X_val, y_val),
                epochs=config.model.lstm_epochs,
                batch_size=config.model.lstm_batch_size,
                callbacks=callbacks,
                verbose=1
            )
            
            training_time = (datetime.now() - start_time).total_seconds()
            
            # Evaluate model
            val_loss, val_mae = self.model.evaluate(X_val, y_val, verbose=0)
            y_pred = self.model.predict(X_val)
            
            # Calculate metrics
            mse = mean_squared_error(y_val, y_pred)
            mae = mean_absolute_error(y_val, y_pred)
            r2 = r2_score(y_val, y_pred)
            
            # Directional accuracy
            y_val_direction = np.where(y_val > 0.5, 1, 0)
            y_pred_direction = np.where(y_pred > 0.5, 1, 0)
            accuracy = np.mean(y_val_direction == y_pred_direction)
            
            performance = ModelPerformance(
                model_name="LSTM",
                mse=float(mse),
                mae=float(mae),
                r2_score=float(r2),
                accuracy=float(accuracy),
                precision=0.0,  # Would need to be calculated separately
                recall=0.0,
                f1_score=0.0,
                validation_samples=len(X_val),
                training_time=training_time,
                model_size=0.0  # Would calculate model size
            )
            
            self.logger.info(f"LSTM training completed in {training_time:.2f}s")
            self.logger.info(f"Validation MSE: {mse:.4f}, MAE: {mae:.4f}, R2: {r2:.4f}, Accuracy: {accuracy:.4f}")
            
            return {
                'history': history.history,
                'performance': performance,
                'model_path': str(self.model_dir / "lstm_best_model.h5")
            }
            
        except Exception as e:
            self.logger.error(f"LSTM training failed: {e}")
            raise
    
    def predict(self, X: np.ndarray, feature_variance: float = 0.0) -> PredictionResult:
        """Make prediction using trained model"""
        if self.model is None:
            raise RuntimeError("Model not trained")
        
        try:
            # Prepare sequence
            if len(X) < self.sequence_length:
                # Pad with zeros if insufficient data
                padding = np.zeros((self.sequence_length - len(X), X.shape[1]))
                X_padded = np.vstack([padding, X])
            else:
                X_padded = X[-self.sequence_length:]
            
            # Reshape for prediction
            X_input = X_padded.reshape(1, self.sequence_length, self.features_count)
            
            # Make prediction
            raw_prediction = self.model.predict(X_input, verbose=0)[0, 0]
            
            # Convert to trend score
            trend_score = self.scoring_algorithm.normalize_prediction(raw_prediction)
            
            # Calculate confidence
            confidence = self.scoring_algorithm.calculate_confidence(
                trend_score, feature_variance)
            
            # Determine direction
            direction = self.scoring_algorithm.determine_direction(trend_score)
            
            # Contributing factors (simplified)
            factors = {
                'technical_strength': trend_score,
                'sentiment_influence': 0.0,  # Would be calculated from input features
                'market_conditions': 0.0
            }
            
            return PredictionResult(
                symbol="",  # Will be set by caller
                timestamp=datetime.now(),
                trend_score=trend_score,
                prediction=raw_prediction,
                confidence=confidence,
                prediction_direction=direction,
                time_horizon="1d",  # Default
                model_used="LSTM",
                features_used=self.features_count,
                contributing_factors=factors
            )
            
        except Exception as e:
            self.logger.error(f"Prediction failed: {e}")
            return self._get_default_prediction()
    
    def save_model(self, filename: str = "lstm_trend_model.pkl") -> str:
        """Save trained model"""
        if self.model is None:
            raise RuntimeError("No model to save")
        
        try:
            model_path = self.model_dir / filename
            model_data = {
                'model': self.model,
                'scaler': self.scaler,
                'sequence_length': self.sequence_length,
                'features_count': self.features_count,
                'scoring_algorithm': self.scoring_algorithm
            }
            
            with open(model_path, 'wb') as f:
                pickle.dump(model_data, f)
            
            self.logger.info(f"Model saved to {model_path}")
            return str(model_path)
            
        except Exception as e:
            self.logger.error(f"Failed to save model: {e}")
            raise
    
    def load_model(self, filename: str = "lstm_trend_model.pkl") -> bool:
        """Load trained model"""
        try:
            model_path = self.model_dir / filename
            if not model_path.exists():
                self.logger.warning(f"Model file not found: {model_path}")
                return False
            
            with open(model_path, 'rb') as f:
                model_data = pickle.load(f)
            
            self.model = model_data['model']
            self.scaler = model_data['scaler']
            self.sequence_length = model_data['sequence_length']
            self.features_count = model_data['features_count']
            self.scoring_algorithm = model_data['scoring_algorithm']
            
            self.logger.info(f"Model loaded from {model_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to load model: {e}")
            return False
    
    def _get_default_prediction(self) -> PredictionResult:
        """Return default prediction when calculation fails"""
        return PredictionResult(
            symbol="",
            timestamp=datetime.now(),
            trend_score=0.5,
            prediction=0.0,
            confidence=0.0,
            prediction_direction="neutral",
            time_horizon="1d",
            model_used="LSTM",
            features_used=0,
            contributing_factors={}
        )

class MLTrendPredictor:
    """Traditional machine learning trend predictor (fallback)"""
    
    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.model_dir = Path(config.model.model_save_path)
        self.scoring_algorithm = TrendScoringAlgorithm()
        
        # Initialize models
        self.models['random_forest'] = RandomForestRegressor(
            n_estimators=100, random_state=42, max_depth=10)
        self.models['gradient_boosting'] = GradientBoostingRegressor(
            n_estimators=100, random_state=42, max_depth=6)
        self.models['linear_regression'] = LinearRegression()
        self.models['ridge'] = Ridge(alpha=1.0)
        
        self.logger = get_logger(__name__)
        self.logger.info("ML predictor initialized with scikit-learn models")
    
    def train(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        """Train ML models"""
        try:
            self.logger.info(f"Training ML models with {len(X)} samples")
            start_time = datetime.now()
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42)
            
            # Train models
            training_results = {}
            
            for name, model in self.models.items():
                try:
                    self.logger.info(f"Training {name}...")
                    
                    # Fit model
                    model.fit(X_train, y_train)
                    
                    # Make predictions
                    y_pred = model.predict(X_test)
                    
                    # Calculate metrics
                    mse = mean_squared_error(y_test, y_pred)
                    mae = mean_absolute_error(y_test, y_pred)
                    r2 = r2_score(y_test, y_pred)
                    
                    # Directional accuracy
                    y_test_direction = np.where(y_test > 0.5, 1, 0)
                    y_pred_direction = np.where(y_pred > 0.5, 1, 0)
                    accuracy = np.mean(y_test_direction == y_pred_direction)
                    
                    performance = ModelPerformance(
                        model_name=name,
                        mse=mse,
                        mae=mae,
                        r2_score=r2,
                        accuracy=accuracy,
                        precision=0.0,
                        recall=0.0,
                        f1_score=0.0,
                        validation_samples=len(X_test),
                        training_time=0.0,
                        model_size=0.0
                    )
                    
                    training_results[name] = {
                        'model': model,
                        'performance': performance,
                        'predictions': y_pred
                    }
                    
                    self.logger.info(f"{name} - MSE: {mse:.4f}, MAE: {mae:.4f}, R2: {r2:.4f}, Accuracy: {accuracy:.4f}")
                    
                except Exception as e:
                    self.logger.error(f"Failed to train {name}: {e}")
                    continue
            
            # Save models
            for name, result in training_results.items():
                model_path = self.model_dir / f"{name}_trend_model.pkl"
                with open(model_path, 'wb') as f:
                    pickle.dump(result, f)
            
            training_time = (datetime.now() - start_time).total_seconds()
            self.logger.info(f"ML training completed in {training_time:.2f}s")
            
            return training_results
            
        except Exception as e:
            self.logger.error(f"ML training failed: {e}")
            raise
    
    def predict(self, X: np.ndarray, model_name: str = "random_forest") -> PredictionResult:
        """Make prediction using specified model"""
        try:
            if model_name not in self.models:
                model_name = "random_forest"  # Default fallback
            
            model = self.models[model_name]
            
            # Make prediction
            raw_prediction = model.predict(X.reshape(1, -1))[0]
            
            # Convert to trend score
            trend_score = self.scoring_algorithm.normalize_prediction(raw_prediction)
            
            # Calculate confidence (simplified)
            confidence = 0.7  # Default confidence for ML models
            
            # Determine direction
            direction = self.scoring_algorithm.determine_direction(trend_score)
            
            # Contributing factors
            if hasattr(model, 'feature_importances_'):
                top_features = np.argsort(model.feature_importances_)[-3:][::-1]
                factors = {f"feature_{i}": model.feature_importances_[i] for i in top_features}
            else:
                factors = {'model_prediction': trend_score}
            
            return PredictionResult(
                symbol="",
                timestamp=datetime.now(),
                trend_score=trend_score,
                prediction=raw_prediction,
                confidence=confidence,
                prediction_direction=direction,
                time_horizon="1d",
                model_used=model_name,
                features_used=X.shape[0] if hasattr(X, 'shape') else 1,
                contributing_factors=factors
            )
            
        except Exception as e:
            self.logger.error(f"ML prediction failed: {e}")
            return self.scoring_algorithm._get_default_prediction() if hasattr(self.scoring_algorithm, '_get_default_prediction') else PredictionResult(
                symbol="", timestamp=datetime.now(), trend_score=0.5, prediction=0.0,
                confidence=0.0, prediction_direction="neutral", time_horizon="1d",
                model_used=model_name, features_used=0, contributing_factors={}
            )
    
    def save_models(self) -> List[str]:
        """Save all trained models"""
        saved_files = []
        try:
            for name, model in self.models.items():
                model_path = self.model_dir / f"{name}_trend_model.pkl"
                with open(model_path, 'wb') as f:
                    pickle.dump(model, f)
                saved_files.append(str(model_path))
            
            self.logger.info(f"Saved {len(saved_files)} models")
            return saved_files
            
        except Exception as e:
            self.logger.error(f"Failed to save models: {e}")
            return []

class TrendPredictionSystem:
    """Main trend prediction system with model selection and ensemble"""
    
    def __init__(self):
        self.lstm_predictor = LSTMTrendPredictor() if TENSORFLOW_AVAILABLE else None
        self.ml_predictor = MLTrendPredictor()
        self.ensemble_weights = {'lstm': 0.6, 'ml': 0.4}  # Default weights
        
        self.logger = get_logger(__name__)
        self.logger.info("Trend prediction system initialized")
    
    def predict(self, X: np.ndarray, symbol: str = "", 
               use_ensemble: bool = True) -> PredictionResult:
        """Make trend prediction with optional ensemble"""
        try:
            predictions = {}
            confidences = {}
            
            # Get LSTM prediction if available
            if self.lstm_predictor and self.lstm_predictor.model is not None:
                try:
                    lstm_result = self.lstm_predictor.predict(X)
                    lstm_result.symbol = symbol
                    predictions['lstm'] = lstm_result
                    confidences['lstm'] = lstm_result.confidence
                except Exception as e:
                    self.logger.warning(f"LSTM prediction failed: {e}")
            
            # Get ML prediction
            try:
                ml_result = self.ml_predictor.predict(X, "random_forest")
                ml_result.symbol = symbol
                predictions['ml'] = ml_result
                confidences['ml'] = ml_result.confidence
            except Exception as e:
                self.logger.warning(f"ML prediction failed: {e}")
            
            if not predictions:
                raise RuntimeError("No models available for prediction")
            
            if use_ensemble and len(predictions) > 1:
                # Ensemble prediction
                return self._create_ensemble_prediction(predictions, symbol)
            else:
                # Return best individual prediction
                best_model = max(confidences, key=confidences.get)
                return predictions[best_model]
                
        except Exception as e:
            self.logger.error(f"Prediction failed: {e}")
            return PredictionResult(
                symbol=symbol,
                timestamp=datetime.now(),
                trend_score=0.5,
                prediction=0.0,
                confidence=0.0,
                prediction_direction="neutral",
                time_horizon="1d",
                model_used="ensemble",
                features_used=0,
                contributing_factors={}
            )
    
    def _create_ensemble_prediction(self, predictions: Dict[str, PredictionResult], 
                                  symbol: str) -> PredictionResult:
        """Create ensemble prediction from multiple models"""
        try:
            # Calculate weighted average
            total_weight = 0.0
            weighted_score = 0.0
            weighted_prediction = 0.0
            weighted_confidence = 0.0
            
            factors = {}
            
            for model_name, result in predictions.items():
                weight = self.ensemble_weights.get(model_name, 0.5) * result.confidence
                total_weight += weight
                
                weighted_score += result.trend_score * weight
                weighted_prediction += result.prediction * weight
                weighted_confidence += result.confidence * weight
                
                # Collect contributing factors
                for factor, value in result.contributing_factors.items():
                    factors[f"{model_name}_{factor}"] = value
            
            if total_weight > 0:
                ensemble_score = weighted_score / total_weight
                ensemble_prediction = weighted_prediction / total_weight
                ensemble_confidence = weighted_confidence / total_weight
            else:
                ensemble_score = 0.5
                ensemble_prediction = 0.0
                ensemble_confidence = 0.5
            
            # Determine direction
            scoring_alg = TrendScoringAlgorithm()
            direction = scoring_alg.determine_direction(ensemble_score)
            
            return PredictionResult(
                symbol=symbol,
                timestamp=datetime.now(),
                trend_score=ensemble_score,
                prediction=ensemble_prediction,
                confidence=ensemble_confidence,
                prediction_direction=direction,
                time_horizon="1d",
                model_used="ensemble",
                features_used=0,
                contributing_factors=factors
            )
            
        except Exception as e:
            self.logger.error(f"Ensemble prediction failed: {e}")
            return list(predictions.values())[0]  # Return first prediction as fallback
    
    def train_all_models(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        """Train all available models"""
        results = {}
        
        # Train LSTM if available
        if self.lstm_predictor and TENSORFLOW_AVAILABLE:
            try:
                results['lstm'] = self.lstm_predictor.train(X, y)
                self.logger.info("LSTM model trained successfully")
            except Exception as e:
                self.logger.error(f"LSTM training failed: {e}")
        
        # Train ML models
        try:
            results['ml'] = self.ml_predictor.train(X, y)
            self.logger.info("ML models trained successfully")
        except Exception as e:
            self.logger.error(f"ML training failed: {e}")
        
        return results

# Global prediction system instance
prediction_system = None

def get_prediction_system() -> TrendPredictionSystem:
    """Get or create prediction system instance"""
    global prediction_system
    if prediction_system is None:
        prediction_system = TrendPredictionSystem()
    return prediction_system

# Test function
def test_prediction_system():
    """Test trend prediction system"""
    print("Testing trend prediction system...")
    
    # Create sample data
    n_samples = 1000
    n_features = 35
    
    # Generate synthetic feature data
    np.random.seed(42)
    X = np.random.randn(n_samples, n_features)
    
    # Generate synthetic target (trend scores)
    # Use linear combination of features + noise
    true_weights = np.random.randn(n_features)
    y = np.dot(X, true_weights) + np.random.randn(n_samples) * 0.1
    y = (y - y.min()) / (y.max() - y.min())  # Normalize to 0-1
    
    # Initialize prediction system
    predictor = get_prediction_system()
    
    # Test training
    print("1. Testing model training...")
    try:
        results = predictor.train_all_models(X, y)
        print(f"Training completed. Models trained: {list(results.keys())}")
    except Exception as e:
        print(f"Training failed: {e}")
        return
    
    # Test prediction
    print("2. Testing prediction...")
    try:
        X_test = X[-1:]  # Use last sample
        prediction = predictor.predict(X_test, symbol="BTCUSDT")
        
        print(f"Prediction for BTCUSDT:")
        print(f"  Trend Score: {prediction.trend_score:.3f}")
        print(f"  Direction: {prediction.prediction_direction}")
        print(f"  Confidence: {prediction.confidence:.3f}")
        print(f"  Model Used: {prediction.model_used}")
        
    except Exception as e:
        print(f"Prediction failed: {e}")
    
    print("Prediction system test completed!")

if __name__ == "__main__":
    test_prediction_system()