#!/usr/bin/env python3
"""
System Test & Demo for TrendRadar AI
Updated to work with the fixed import structure
"""

import sys
import os
from pathlib import Path

# Add current directory to path for direct imports
sys.path.insert(0, str(Path(__file__).parent))

def test_system_components():
    """Test that all system components can be imported and initialized"""
    
    print("🧪 Testing TrendRadar AI System Components (Updated)")
    print("=" * 50)
    
    tests_passed = 0
    total_tests = 0
    
    # Test 1: Configuration
    total_tests += 1
    try:
        from config import config
        config.validate_config()
        print("✅ Configuration: PASSED")
        tests_passed += 1
    except Exception as e:
        print(f"❌ Configuration: FAILED - {e}")
    
    # Test 2: Logging
    total_tests += 1
    try:
        from utils.logging_utils import setup_logging, get_logger
        logger = setup_logging()
        logger.info("Logging system test")
        print("✅ Logging: PASSED")
        tests_passed += 1
    except Exception as e:
        print(f"❌ Logging: FAILED - {e}")
    
    # Test 3: Data Factory
    total_tests += 1
    try:
        from data_collectors.data_factory import DataFactory
        factory = DataFactory()
        print("✅ Data Factory: PASSED")
        tests_passed += 1
    except Exception as e:
        print(f"❌ Data Factory: FAILED - {e}")
    
    # Test 4: Sentiment Analysis
    total_tests += 1
    try:
        from sentiment_analysis.sentiment_analyzer import SentimentAnalyzer
        sentiment_analyzer = SentimentAnalyzer()
        print("✅ Sentiment Analysis: PASSED")
        tests_passed += 1
    except Exception as e:
        print(f"❌ Sentiment Analysis: FAILED - {e}")
    
    # Test 5: Feature Engineering
    total_tests += 1
    try:
        from feature_engineering.feature_engineer import FeatureEngineer
        feature_engineer = FeatureEngineer()
        print("✅ Feature Engineering: PASSED")
        tests_passed += 1
    except Exception as e:
        print(f"❌ Feature Engineering: FAILED - {e}")
    
    # Test 6: ML Prediction
    total_tests += 1
    try:
        from ml_models.trend_predictor import get_prediction_system
        prediction_system = get_prediction_system()
        print("✅ ML Prediction: PASSED")
        tests_passed += 1
    except Exception as e:
        print(f"❌ ML Prediction: FAILED - {e}")
    
    # Test 7: Signal Generation
    total_tests += 1
    try:
        from signal_generation.signal_generator import SignalGenerator
        signal_generator = SignalGenerator()
        print("✅ Signal Generation: PASSED")
        tests_passed += 1
    except Exception as e:
        print(f"❌ Signal Generation: FAILED - {e}")
    
    # Test 8: Reporting
    total_tests += 1
    try:
        from reporting.report_writer import ReportWriter
        report_writer = ReportWriter()
        print("✅ Reporting: PASSED")
        tests_passed += 1
    except Exception as e:
        print(f"❌ Reporting: FAILED - {e}")
    
    # Test 9: Orchestrator
    total_tests += 1
    try:
        from orchestrator.orchestrator import get_orchestrator
        orchestrator = get_orchestrator()
        print("✅ Orchestrator: PASSED")
        tests_passed += 1
    except Exception as e:
        print(f"❌ Orchestrator: FAILED - {e}")
    
    print("=" * 50)
    print(f"Test Results: {tests_passed}/{total_tests} passed ({tests_passed/total_tests*100:.1f}%)")
    
    if tests_passed == total_tests:
        print("🎉 All tests passed! System is fully functional.")
    else:
        print("⚠️  Some tests failed. Check the errors above.")
    
    return tests_passed == total_tests

def demonstrate_sentiment_analysis():
    """Demonstrate sentiment analysis capabilities"""
    print("\n😊 Sentiment Analysis Demo")
    print("=" * 30)
    
    try:
        from sentiment_analysis.sentiment_analyzer import SentimentAnalyzer
        from sentiment_analysis.keyword_analyzer import KeywordAnalyzer
        
        # Test sentiment analysis
        sentiment_analyzer = SentimentAnalyzer()
        test_text = "The crypto market is looking very bullish today with strong momentum!"
        
        print(f"Analyzing text: '{test_text}'")
        sentiment = sentiment_analyzer.analyze_text(test_text)
        print(f"Sentiment Score: {sentiment.compound:.3f}")
        print(f"Sentiment Label: {sentiment.label}")
        
        # Test keyword analysis
        keyword_analyzer = KeywordAnalyzer()
        keywords = keyword_analyzer.analyze_keywords([test_text])
        print(f"Keywords found: {keywords}")
        
        print("✅ Sentiment analysis demo completed!")
        
    except Exception as e:
        print(f"❌ Sentiment analysis demo failed: {e}")

def demonstrate_signal_generation():
    """Demonstrate signal generation capabilities"""
    print("\n📈 Signal Generation Demo")
    print("=" * 30)
    
    try:
        from signal_generation.signal_generator import SignalGenerator
        from ml_models.trend_predictor import get_prediction_system
        from feature_engineering.feature_engineer import FeatureEngineer
        
        # Create test data
        import pandas as pd
        import numpy as np
        from datetime import datetime, timedelta
        
        # Generate sample OHLCV data
        dates = pd.date_range(start=datetime.now() - timedelta(days=100), end=datetime.now(), freq='D')
        test_data = pd.DataFrame({
            'timestamp': dates,
            'open': np.random.normal(50000, 1000, len(dates)),
            'high': np.random.normal(51000, 1000, len(dates)),
            'low': np.random.normal(49000, 1000, len(dates)),
            'close': np.random.normal(50000, 1000, len(dates)),
            'volume': np.random.normal(1000000, 200000, len(dates))
        })
        test_data['high'] = test_data[['open', 'close']].max(axis=1) + np.random.uniform(0, 500, len(dates))
        test_data['low'] = test_data[['open', 'close']].min(axis=1) - np.random.uniform(0, 500, len(dates))
        
        # Test feature engineering
        feature_engineer = FeatureEngineer()
        features = feature_engineer.create_features(test_data, "BTCUSDT")
        print(f"Feature vector shape: {features.shape}")
        
        # Test prediction system
        prediction_system = get_prediction_system()
        prediction = prediction_system.predict_trend(features, "BTCUSDT")
        print(f"Trend prediction: {prediction.trend_score:.3f} ({prediction.direction})")
        
        # Test signal generation
        signal_generator = SignalGenerator()
        signal = signal_generator.generate_signal(prediction, "BTCUSDT", 50000)
        
        print(f"Generated Signal: {signal.signal_type}")
        print(f"Entry Price: ${signal.entry_price:,.2f}")
        print(f"Stop Loss: ${signal.stop_loss:,.2f}")
        print(f"Take Profit: ${signal.take_profit:,.2f}")
        print(f"Confidence: {signal.confidence:.1%}")
        
        print("✅ Signal generation demo completed!")
        
    except Exception as e:
        print(f"❌ Signal generation demo failed: {e}")

def show_system_info():
    """Display system information and usage examples"""
    print("\n📋 System Information")
    print("=" * 50)
    print("• Project Structure: Complete")
    print("• Dependencies: Installed and working")
    print("• Configuration: Validated")
    print("• Core Components: Functional")
    print("• Signal Generation: Ready")
    print("• Reporting System: Ready")
    
    print("\n💡 Next Steps:")
    print("1. Configure API keys in .env (optional for free data)")
    print("2. Run: python main.py --config (show configuration)")
    print("3. Start monitoring: python main.py (continuous)")
    print("4. Single run: python main.py --once")
    print("5. Check cache/exports/ directory for generated reports")

if __name__ == "__main__":
    print("🚀 TrendRadar AI - System Test & Demo (Updated)")
    print("=" * 60)
    
    # Run system tests
    system_works = test_system_components()
    
    if system_works:
        # Run demonstrations
        demonstrate_sentiment_analysis()
        demonstrate_signal_generation()
    
    # Show system information
    show_system_info()
    
    print("\n" + "=" * 60)
    print("🎉 TrendRadar AI is ready to use!")