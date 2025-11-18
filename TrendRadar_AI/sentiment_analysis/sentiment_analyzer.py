"""
Sentiment Analysis Module for TrendRadar AI
Deep learning-based sentiment analysis for financial news and social media
"""

import re
import string
import pickle
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple, Union
from dataclasses import dataclass
from pathlib import Path
import asyncio

# NLP and ML libraries
import nltk
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

# Deep learning imports
try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense, LSTM, Embedding, Dropout
    from tensorflow.keras.preprocessing.text import Tokenizer
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    from tensorflow.keras.optimizers import Adam
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False

from ..config import config
from ..utils.logging_utils import get_logger
from ..utils.common_utils import DataCache, normalize_text, save_json, load_json

logger = get_logger(__name__)

@dataclass
class SentimentResult:
    """Sentiment analysis result"""
    text: str
    sentiment_score: float  # -1 to 1 (negative to positive)
    confidence: float  # 0 to 1
    sentiment_label: str  # "positive", "negative", "neutral"
    method: str  # method used for analysis
    keywords: List[str] = None
    sentiment_distribution: Dict[str, float] = None

@dataclass
class AggregatedSentiment:
    """Aggregated sentiment across multiple texts"""
    overall_score: float
    confidence: float
    positive_ratio: float
    negative_ratio: float
    neutral_ratio: float
    dominant_keywords: List[str]
    sentiment_trend: str  # "improving", "declining", "stable"
    analysis_count: int
    time_period: Tuple[datetime, datetime]

class TextPreprocessor:
    """Text preprocessing for sentiment analysis"""
    
    def __init__(self):
        self.stopwords = set(nltk.corpus.stopwords.words('english'))
        self.financial_terms = {
            'bull', 'bear', 'pump', 'dump', 'moon', 'crash', 'rally', 'dip',
            'buy', 'sell', 'hold', 'hodl', 'bullish', 'bearish', 'volatile',
            'volume', 'market', 'trading', 'profit', 'loss', 'gain'
        }
    
    def clean_text(self, text: str) -> str:
        """Clean and normalize text"""
        if not text:
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove user mentions and hashtags
        text = re.sub(r'@\w+|#\w+', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Remove punctuation but keep emoticons
        text = re.sub(r'[^\w\s:;)(]', ' ', text)
        
        return text
    
    def extract_financial_keywords(self, text: str) -> List[str]:
        """Extract financial and trading-related keywords"""
        text = self.clean_text(text)
        words = text.split()
        
        # Filter for financial terms
        financial_words = []
        for word in words:
            if word in self.financial_terms or any(term in word for term in ['crypto', 'bitcoin', 'ethereum', 'stock']):
                financial_words.append(word)
        
        return financial_words
    
    def preprocess_for_ml(self, text: str) -> str:
        """Preprocess text for machine learning models"""
        text = self.clean_text(text)
        
        # Remove stopwords for ML models
        words = [word for word in text.split() if word not in self.stopwords]
        
        return ' '.join(words)

class SentimentAnalyzer:
    """Main sentiment analysis class using multiple approaches"""
    
    def __init__(self):
        self.preprocessor = TextPreprocessor()
        self.cache = DataCache()
        self.models = {}
        self.vectorizers = {}
        
        # Initialize sentiment analyzers
        self.vader_analyzer = SentimentIntensityAnalyzer()
        
        # Model paths
        self.model_dir = Path(config.model.model_save_path)
        self.model_dir.mkdir(exist_ok=True)
        
        # Load pre-trained models if available
        self._load_models()
        
        logger.info("Sentiment analyzer initialized")
    
    def _load_models(self):
        """Load pre-trained models from disk"""
        try:
            # Load TF-IDF vectorizer
            vectorizer_path = self.model_dir / "tfidf_vectorizer.pkl"
            if vectorizer_path.exists():
                with open(vectorizer_path, 'rb') as f:
                    self.vectorizers['tfidf'] = pickle.load(f)
                logger.info("TF-IDF vectorizer loaded")
            
            # Load machine learning models
            model_files = {
                'random_forest': 'sentiment_rf_model.pkl',
                'logistic_regression': 'sentiment_lr_model.pkl'
            }
            
            for model_name, filename in model_files.items():
                model_path = self.model_dir / filename
                if model_path.exists():
                    with open(model_path, 'rb') as f:
                        self.models[model_name] = pickle.load(f)
                    logger.info(f"{model_name} model loaded")
            
            # Load deep learning model if available
            if TENSORFLOW_AVAILABLE:
                dl_model_path = self.model_dir / "sentiment_dl_model.h5"
                if dl_model_path.exists():
                    self.models['deep_learning'] = tf.keras.models.load_model(str(dl_model_path))
                    logger.info("Deep learning model loaded")
            
        except Exception as e:
            logger.warning(f"Failed to load some models: {e}")
    
    def analyze_text(self, text: str, method: str = "ensemble") -> SentimentResult:
        """Analyze sentiment of a single text"""
        if not text or not text.strip():
            return SentimentResult(
                text="",
                sentiment_score=0.0,
                confidence=0.0,
                sentiment_label="neutral",
                method=method
            )
        
        cleaned_text = self.preprocessor.clean_text(text)
        keywords = self.preprocessor.extract_financial_keywords(text)
        
        if method == "ensemble":
            return self._analyze_ensemble(cleaned_text, keywords)
        elif method == "vader":
            return self._analyze_vader(cleaned_text, keywords)
        elif method == "textblob":
            return self._analyze_textblob(cleaned_text, keywords)
        elif method == "ml_random_forest":
            return self._analyze_ml(cleaned_text, keywords, "random_forest")
        elif method == "ml_logistic":
            return self._analyze_ml(cleaned_text, keywords, "logistic_regression")
        elif method == "deep_learning" and TENSORFLOW_AVAILABLE:
            return self._analyze_deep_learning(cleaned_text, keywords)
        else:
            return self._analyze_ensemble(cleaned_text, keywords)
    
    def _analyze_ensemble(self, text: str, keywords: List[str]) -> SentimentResult:
        """Ensemble method combining multiple sentiment analyzers"""
        results = []
        
        # VADER sentiment
        vader_result = self._analyze_vader(text, keywords)
        results.append(vader_result)
        
        # TextBlob sentiment
        textblob_result = self._analyze_textblob(text, keywords)
        results.append(textblob_result)
        
        # ML model if available
        if 'random_forest' in self.models:
            ml_result = self._analyze_ml(text, keywords, "random_forest")
            results.append(ml_result)
        
        # Combine results with weights
        scores = [r.sentiment_score for r in results]
        confidences = [r.confidence for r in results]
        
        if scores:
            # Weighted average based on confidence
            weights = np.array(confidences)
            if weights.sum() > 0:
                ensemble_score = np.average(scores, weights=weights)
            else:
                ensemble_score = np.mean(scores)
            
            # Calculate overall confidence
            overall_confidence = np.mean(confidences)
            
            # Determine label
            if ensemble_score > 0.1:
                label = "positive"
            elif ensemble_score < -0.1:
                label = "negative"
            else:
                label = "neutral"
            
            return SentimentResult(
                text=text,
                sentiment_score=ensemble_score,
                confidence=overall_confidence,
                sentiment_label=label,
                method="ensemble",
                keywords=keywords,
                sentiment_distribution={
                    "positive": sum(1 for s in scores if s > 0.1) / len(scores),
                    "negative": sum(1 for s in scores if s < -0.1) / len(scores),
                    "neutral": sum(1 for s in scores if -0.1 <= s <= 0.1) / len(scores)
                }
            )
        else:
            return SentimentResult(text, 0.0, 0.0, "neutral", "ensemble", keywords)
    
    def _analyze_vader(self, text: str, keywords: List[str]) -> SentimentResult:
        """VADER sentiment analysis"""
        scores = self.vader_analyzer.polarity_scores(text)
        compound_score = scores['compound']
        
        # Calculate confidence based on score magnitude
        confidence = abs(compound_score)
        
        # Determine label
        if compound_score > 0.05:
            label = "positive"
        elif compound_score < -0.05:
            label = "negative"
        else:
            label = "neutral"
        
        return SentimentResult(
            text=text,
            sentiment_score=compound_score,
            confidence=confidence,
            sentiment_label=label,
            method="vader",
            keywords=keywords
        )
    
    def _analyze_textblob(self, text: str, keywords: List[str]) -> SentimentResult:
        """TextBlob sentiment analysis"""
        try:
            blob = TextBlob(text)
            polarity = blob.sentiment.polarity
            subjectivity = blob.sentiment.subjectivity
            
            # TextBlob gives polarity between -1 and 1
            confidence = abs(polarity)
            
            if polarity > 0:
                label = "positive"
            elif polarity < 0:
                label = "negative"
            else:
                label = "neutral"
            
            return SentimentResult(
                text=text,
                sentiment_score=polarity,
                confidence=confidence,
                sentiment_label=label,
                method="textblob",
                keywords=keywords
            )
        except Exception as e:
            logger.warning(f"TextBlob analysis failed: {e}")
            return SentimentResult(text, 0.0, 0.0, "neutral", "textblob", keywords)
    
    def _analyze_ml(self, text: str, keywords: List[str], model_name: str) -> SentimentResult:
        """Machine learning-based sentiment analysis"""
        if model_name not in self.models or 'tfidf' not in self.vectorizers:
            return SentimentResult(text, 0.0, 0.0, "neutral", model_name, keywords)
        
        try:
            model = self.models[model_name]
            vectorizer = self.vectorizers['tfidf']
            
            # Preprocess and vectorize text
            processed_text = self.preprocessor.preprocess_for_ml(text)
            text_vector = vectorizer.transform([processed_text])
            
            # Predict
            prediction = model.predict(text_vector)[0]
            if hasattr(model, 'predict_proba'):
                probabilities = model.predict_proba(text_vector)[0]
                confidence = max(probabilities)
            else:
                confidence = 0.7  # Default confidence for models without probabilities
            
            # Convert prediction to sentiment score
            if model_name == "random_forest":
                # Assuming 0: negative, 1: neutral, 2: positive
                if prediction == 0:
                    score = -0.6
                    label = "negative"
                elif prediction == 1:
                    score = 0.0
                    label = "neutral"
                else:
                    score = 0.6
                    label = "positive"
            else:
                # Logistic regression returns probability of positive class
                score = prediction * 2 - 1  # Convert 0-1 to -1 to 1
                label = "positive" if score > 0 else "negative" if score < 0 else "neutral"
            
            return SentimentResult(
                text=text,
                sentiment_score=score,
                confidence=confidence,
                sentiment_label=label,
                method=model_name,
                keywords=keywords
            )
            
        except Exception as e:
            logger.warning(f"ML sentiment analysis failed: {e}")
            return SentimentResult(text, 0.0, 0.0, "neutral", model_name, keywords)
    
    def _analyze_deep_learning(self, text: str, keywords: List[str]) -> SentimentResult:
        """Deep learning-based sentiment analysis"""
        if not TENSORFLOW_AVAILABLE or 'deep_learning' not in self.models:
            return SentimentResult(text, 0.0, 0.0, "neutral", "deep_learning", keywords)
        
        try:
            model = self.models['deep_learning']
            
            # Preprocess text for deep learning
            processed_text = self.preprocessor.preprocess_for_ml(text)
            
            # Tokenize and pad (assuming same preprocessing as training)
            # This would need to match the training preprocessing
            # For now, return a placeholder
            return SentimentResult(
                text=text,
                sentiment_score=0.0,
                confidence=0.0,
                sentiment_label="neutral",
                method="deep_learning",
                keywords=keywords
            )
            
        except Exception as e:
            logger.warning(f"Deep learning sentiment analysis failed: {e}")
            return SentimentResult(text, 0.0, 0.0, "neutral", "deep_learning", keywords)
    
    def analyze_batch(self, texts: List[str], method: str = "ensemble") -> List[SentimentResult]:
        """Analyze sentiment for multiple texts"""
        results = []
        
        for text in texts:
            result = self.analyze_text(text, method)
            results.append(result)
        
        return results
    
    def aggregate_sentiment(self, results: List[SentimentResult], 
                          time_window: timedelta = timedelta(hours=1)) -> AggregatedSentiment:
        """Aggregate sentiment results with time consideration"""
        if not results:
            return AggregatedSentiment(
                overall_score=0.0,
                confidence=0.0,
                positive_ratio=0.0,
                negative_ratio=0.0,
                neutral_ratio=1.0,
                dominant_keywords=[],
                sentiment_trend="stable",
                analysis_count=0,
                time_period=(datetime.now(), datetime.now())
            )
        
        # Calculate overall statistics
        scores = [r.sentiment_score for r in results]
        confidences = [r.confidence for r in results]
        
        overall_score = np.mean(scores)
        confidence = np.mean(confidences)
        
        # Count sentiment labels
        labels = [r.sentiment_label for r in results]
        positive_count = sum(1 for label in labels if label == "positive")
        negative_count = sum(1 for label in labels if label == "negative")
        neutral_count = sum(1 for label in labels if label == "neutral")
        total_count = len(labels)
        
        positive_ratio = positive_count / total_count
        negative_ratio = negative_count / total_count
        neutral_ratio = neutral_count / total_count
        
        # Extract dominant keywords
        all_keywords = []
        for result in results:
            if result.keywords:
                all_keywords.extend(result.keywords)
        
        from collections import Counter
        keyword_counts = Counter(all_keywords)
        dominant_keywords = [keyword for keyword, count in keyword_counts.most_common(10)]
        
        # Determine sentiment trend (simplified)
        if positive_ratio > 0.5:
            trend = "improving"
        elif negative_ratio > 0.5:
            trend = "declining"
        else:
            trend = "stable"
        
        return AggregatedSentiment(
            overall_score=overall_score,
            confidence=confidence,
            positive_ratio=positive_ratio,
            negative_ratio=negative_ratio,
            neutral_ratio=neutral_ratio,
            dominant_keywords=dominant_keywords,
            sentiment_trend=trend,
            analysis_count=total_count,
            time_period=(datetime.now() - time_window, datetime.now())
        )

class SentimentModelTrainer:
    """Train and save sentiment analysis models"""
    
    def __init__(self, sentiment_analyzer: SentimentAnalyzer):
        self.analyzer = sentiment_analyzer
        self.preprocessor = TextPreprocessor()
    
    def create_sample_data(self) -> Tuple[List[str], List[int]]:
        """Create sample financial sentiment data for training"""
        # Sample financial texts and their sentiment labels
        # In practice, you'd use a real financial sentiment dataset
        sample_data = [
            # Positive financial sentiment
            ("Bitcoin shows strong bullish momentum with increasing volume", 2),
            ("Ethereum price surging on DeFi adoption news", 2),
            ("Stock market rally continues on positive earnings", 2),
            ("Bullish trend confirmed with technical breakout", 2),
            ("Strong buying pressure drives market higher", 2),
            ("Cryptocurrency bull run gains momentum", 2),
            
            # Negative financial sentiment
            ("Bitcoin crashes 15% amid regulatory concerns", 0),
            ("Market volatility triggers sell-off", 0),
            ("Ethereum faces bearish pressure", 0),
            ("Stock market decline continues for third day", 0),
            ("Bearish sentiment dominates crypto markets", 0),
            ("Major correction expected in financial markets", 0),
            
            # Neutral financial sentiment
            ("Bitcoin trades sideways in tight range", 1),
            ("Market shows mixed signals today", 1),
            ("Trading volume remains average", 1),
            ("Ethereum consolidates near key support", 1),
            ("Financial markets await Federal Reserve decision", 1),
            ("Mixed sentiment in cryptocurrency sector", 1)
        ]
        
        texts, labels = zip(*sample_data)
        return list(texts), list(labels)
    
    def train_ml_models(self) -> Dict[str, Any]:
        """Train machine learning sentiment models"""
        logger.info("Training machine learning sentiment models")
        
        # Create sample data
        texts, labels = self.create_sample_data()
        
        # Preprocess texts
        processed_texts = [self.preprocessor.preprocess_for_ml(text) for text in texts]
        
        # Create TF-IDF vectorizer
        vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
        X = vectorizer.fit_transform(processed_texts)
        y = np.array(labels)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Train models
        models = {}
        results = {}
        
        # Random Forest
        rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
        rf_model.fit(X_train, y_train)
        rf_pred = rf_model.predict(X_test)
        rf_accuracy = accuracy_score(y_test, rf_pred)
        
        models['random_forest'] = rf_model
        results['random_forest'] = {
            'accuracy': rf_accuracy,
            'classification_report': classification_report(y_test, rf_pred)
        }
        
        # Logistic Regression
        lr_model = LogisticRegression(random_state=42)
        lr_model.fit(X_train, y_train)
        lr_pred = lr_model.predict(X_test)
        lr_accuracy = accuracy_score(y_test, lr_pred)
        
        models['logistic_regression'] = lr_model
        results['logistic_regression'] = {
            'accuracy': lr_accuracy,
            'classification_report': classification_report(y_test, lr_pred)
        }
        
        # Save models
        model_dir = Path(config.model.model_save_path)
        
        # Save vectorizer
        vectorizer_path = model_dir / "tfidf_vectorizer.pkl"
        with open(vectorizer_path, 'wb') as f:
            pickle.dump(vectorizer, f)
        
        # Save models
        for model_name, model in models.items():
            model_path = model_dir / f"sentiment_{model_name}.pkl"
            with open(model_path, 'wb') as f:
                pickle.dump(model, f)
        
        logger.info(f"ML models trained and saved. RF accuracy: {rf_accuracy:.3f}, LR accuracy: {lr_accuracy:.3f}")
        
        return results
    
    def train_deep_learning_model(self) -> Optional[Dict[str, Any]]:
        """Train deep learning sentiment model"""
        if not TENSORFLOW_AVAILABLE:
            logger.warning("TensorFlow not available, skipping deep learning model training")
            return None
        
        logger.info("Training deep learning sentiment model")
        
        # Create sample data
        texts, labels = self.create_sample_data()
        
        # Preprocess and tokenize
        processed_texts = [self.preprocessor.preprocess_for_ml(text) for text in texts]
        
        # Tokenize
        tokenizer = Tokenizer(num_words=1000, oov_token="<OOV>")
        tokenizer.fit_on_texts(processed_texts)
        sequences = tokenizer.texts_to_sequences(processed_texts)
        
        # Pad sequences
        max_length = 20
        X = pad_sequences(sequences, maxlen=max_length, padding='post')
        y = np.array(labels)
        
        # Build model
        model = Sequential([
            Embedding(1000, 64, input_length=max_length),
            LSTM(32, dropout=0.3, recurrent_dropout=0.3),
            Dense(16, activation='relu'),
            Dropout(0.5),
            Dense(3, activation='softmax')  # 3 classes: negative, neutral, positive
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        # Train model
        model.fit(X, y, epochs=50, batch_size=8, verbose=0)
        
        # Save model
        model_path = self.analyzer.model_dir / "sentiment_dl_model.h5"
        model.save(str(model_path))
        
        # Save tokenizer
        tokenizer_path = self.analyzer.model_dir / "sentiment_tokenizer.pkl"
        with open(tokenizer_path, 'wb') as f:
            pickle.dump(tokenizer, f)
        
        logger.info("Deep learning model trained and saved")
        
        return {"model_type": "deep_learning", "classes": ["negative", "neutral", "positive"]}

# Initialize global sentiment analyzer
sentiment_analyzer = SentimentAnalyzer()

# Test function
async def test_sentiment_analysis():
    """Test sentiment analysis functionality"""
    print("Testing sentiment analysis...")
    
    # Test with sample financial texts
    test_texts = [
        "Bitcoin is showing strong bullish momentum with high volume",
        "Ethereum price crashes 20% amid regulatory concerns",
        "Market trading sideways with mixed signals",
        "Bullish sentiment dominates crypto markets today"
    ]
    
    analyzer = SentimentAnalyzer()
    
    # Test individual analysis
    for text in test_texts:
        result = analyzer.analyze_text(text, "ensemble")
        print(f"Text: {text[:50]}...")
        print(f"Sentiment: {result.sentiment_label} (Score: {result.sentiment_score:.3f}, Confidence: {result.confidence:.3f})")
        print(f"Keywords: {result.keywords}")
        print("-" * 50)
    
    # Test batch analysis
    results = analyzer.analyze_batch(test_texts)
    aggregated = analyzer.aggregate_sentiment(results)
    
    print(f"\nAggregated Sentiment:")
    print(f"Overall Score: {aggregated.overall_score:.3f}")
    print(f"Confidence: {aggregated.confidence:.3f}")
    print(f"Positive Ratio: {aggregated.positive_ratio:.3f}")
    print(f"Negative Ratio: {aggregated.negative_ratio:.3f}")
    print(f"Neutral Ratio: {aggregated.neutral_ratio:.3f}")
    print(f"Trend: {aggregated.sentiment_trend}")
    print(f"Dominant Keywords: {aggregated.dominant_keywords}")
    
    # Test model training
    print("\nTesting model training...")
    trainer = SentimentModelTrainer(analyzer)
    ml_results = trainer.train_ml_models()
    print(f"ML Models trained: {list(ml_results.keys())}")
    
    if TENSORFLOW_AVAILABLE:
        dl_results = trainer.train_deep_learning_model()
        if dl_results:
            print(f"Deep learning model trained successfully")
    
    print("Sentiment analysis test completed!")

if __name__ == "__main__":
    asyncio.run(test_sentiment_analysis())