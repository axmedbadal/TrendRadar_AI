#!/usr/bin/env python3
"""
TrendRadar AI - Main Entry Point
Financial trend prediction and signal generation system

Usage:
    python main.py                    # Run continuous workflow
    python main.py --once            # Run single workflow
    python main.py --test            # Run system tests
    python main.py --config          # Show configuration
    python main.py --help            # Show help
"""

import argparse
import asyncio
import sys
import os
from pathlib import Path

# Add the project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root.parent))

from TrendRadar_AI.config import config
from TrendRadar_AI.utils.logging_utils import setup_logging, get_logger
from TrendRadar_AI.orchestrator.orchestrator import get_orchestrator, main as orchestrator_main
from TrendRadar_AI.data_collectors.data_factory import run_data_collection_test
from TrendRadar_AI.sentiment_analysis.sentiment_analyzer import test_sentiment_analysis
from TrendRadar_AI.feature_engineering.feature_engineer import test_feature_engineering
from TrendRadar_AI.ml_models.trend_predictor import test_prediction_system
from TrendRadar_AI.signal_generation.signal_generator import test_signal_generation
from TrendRadar_AI.reporting.report_writer import test_reporting_system

logger = get_logger(__name__)

def print_banner():
    """Print application banner"""
    banner = """
    ╔══════════════════════════════════════════════════════════════╗
    ║                                                              ║
    ║              🚀 TrendRadar AI v1.0.0 🚀                     ║
    ║                                                              ║
    ║         Financial Trend Prediction & Signal System         ║
    ║                                                              ║
    ║              • AI-Powered Predictions                       ║
    ║              • Real-time Signal Generation                  ║
    ║              • Multi-Source Data Analysis                   ║
    ║              • Deep Learning Models                         ║
    ║                                                              ║
    ╚══════════════════════════════════════════════════════════════╝
    """
    print(banner)

def show_configuration():
    """Display current system configuration"""
    print("\n" + "="*60)
    print("TRENDRADAR AI - SYSTEM CONFIGURATION")
    print("="*60)
    
    print(f"\n📊 Data Collection:")
    print(f"   Crypto Symbols: {', '.join(config.data.crypto_symbols)}")
    print(f"   Stock Symbols: {', '.join(config.data.stock_symbols)}")
    print(f"   Collection Interval: {config.data.data_collection_interval}s")
    
    print(f"\n🤖 ML Model Settings:")
    print(f"   LSTM Sequence Length: {config.model.lstm_sequence_length}")
    print(f"   LSTM Hidden Units: {config.model.lstm_hidden_units}")
    print(f"   Model Save Path: {config.model.model_save_path}")
    
    print(f"\n🎯 Signal Generation:")
    print(f"   Buy Threshold: {config.signal.buy_threshold}")
    print(f"   Sell Threshold: {config.signal.sell_threshold}")
    print(f"   High Confidence: {config.signal.high_confidence}")
    
    print(f"\n📁 Output Settings:")
    print(f"   Output Directory: {config.system.output_dir}")
    print(f"   Console Output: {config.system.console_output}")
    print(f"   CSV Output: {config.system.csv_output}")
    print(f"   JSON Output: {config.system.json_output}")
    
    print(f"\n🔑 API Configuration:")
    print(f"   Binance: {'✓' if config.api.binance_api_key else '○'}")
    print(f"   NewsAPI: {'✓' if config.api.newsapi_key else '○'}")
    print(f"   Alpha Vantage: {'✓' if config.api.alpha_vantage_key else '○'}")
    print(f"   Reddit: {'✓' if config.api.reddit_client_id else '○'}")
    print(f"   Twitter: {'✓' if config.api.twitter_bearer_token else '○'}")
    
    print("\n" + "="*60)
    print("💡 Note: System works with free alternatives even without API keys")
    print("="*60)

def run_system_tests():
    """Run comprehensive system tests"""
    print("\n🧪 Running TrendRadar AI System Tests...")
    print("="*60)
    
    test_results = {}
    
    # Test 1: Data Collection
    print("\n📊 Testing Data Collection Module...")
    try:
        run_data_collection_test()
        test_results['data_collection'] = '✓ PASSED'
    except Exception as e:
        test_results['data_collection'] = f'✗ FAILED: {e}'
        print(f"   Data collection test failed: {e}")
    
    # Test 2: Sentiment Analysis
    print("\n😊 Testing Sentiment Analysis Module...")
    try:
        test_sentiment_analysis()
        test_results['sentiment_analysis'] = '✓ PASSED'
    except Exception as e:
        test_results['sentiment_analysis'] = f'✗ FAILED: {e}'
        print(f"   Sentiment analysis test failed: {e}")
    
    # Test 3: Feature Engineering
    print("\n🔧 Testing Feature Engineering Module...")
    try:
        test_feature_engineering()
        test_results['feature_engineering'] = '✓ PASSED'
    except Exception as e:
        test_results['feature_engineering'] = f'✗ FAILED: {e}'
        print(f"   Feature engineering test failed: {e}")
    
    # Test 4: ML Prediction
    print("\n🤖 Testing ML Prediction Module...")
    try:
        test_prediction_system()
        test_results['ml_prediction'] = '✓ PASSED'
    except Exception as e:
        test_results['ml_prediction'] = f'✗ FAILED: {e}'
        print(f"   ML prediction test failed: {e}")
    
    # Test 5: Signal Generation
    print("\n📈 Testing Signal Generation Module...")
    try:
        test_signal_generation()
        test_results['signal_generation'] = '✓ PASSED'
    except Exception as e:
        test_results['signal_generation'] = f'✗ FAILED: {e}'
        print(f"   Signal generation test failed: {e}")
    
    # Test 6: Reporting System
    print("\n📄 Testing Reporting System...")
    try:
        test_reporting_system()
        test_results['reporting'] = '✓ PASSED'
    except Exception as e:
        test_results['reporting'] = f'✗ FAILED: {e}'
        print(f"   Reporting system test failed: {e}")
    
    # Print test summary
    print("\n" + "="*60)
    print("TEST RESULTS SUMMARY")
    print("="*60)
    
    passed = 0
    total = len(test_results)
    
    for module, result in test_results.items():
        status_icon = "✓" if "PASSED" in result else "✗"
        print(f"{status_icon} {module.replace('_', ' ').title()}: {result}")
        if "PASSED" in result:
            passed += 1
    
    print("="*60)
    print(f"Tests Passed: {passed}/{total} ({passed/total*100:.1f}%)")
    print("="*60)
    
    if passed == total:
        print("🎉 All tests passed! System is ready to use.")
    else:
        print("⚠️  Some tests failed. Check the logs for details.")
        print("💡 Note: Some failures may be due to missing API keys or dependencies.")

async def run_single_workflow():
    """Run a single workflow iteration"""
    print("\n🔄 Running Single Workflow...")
    print("="*60)
    
    try:
        orchestrator = get_orchestrator()
        result = await orchestrator.execute_full_workflow()
        
        print("\n" + "="*60)
        print("WORKFLOW COMPLETED")
        print("="*60)
        print(f"Workflow ID: {result['workflow_id']}")
        print(f"Status: {result['status']}")
        print(f"Duration: {result['duration']:.2f} seconds")
        print(f"Signals Generated: {result['signals_generated']}")
        print(f"Reports Created: {result['reports_created']}")
        print("="*60)
        
    except Exception as e:
        print(f"\n❌ Workflow failed: {e}")
        logger.error(f"Single workflow failed: {e}", exc_info=True)

def check_dependencies():
    """Check if required dependencies are installed"""
    print("🔍 Checking Dependencies...")
    
    required_packages = [
        'numpy', 'pandas', 'sklearn', 'requests', 'aiohttp',
        'yfinance', 'textblob', 'vaderSentiment'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\n❌ Missing required packages: {', '.join(missing_packages)}")
        print("💡 Install them with: pip install -r requirements.txt")
        return False
    else:
        print("✅ All required packages are installed")
        return True

def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="TrendRadar AI - Financial Trend Prediction System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                    # Run continuous workflow
  python main.py --once            # Run single workflow
  python main.py --test            # Run system tests
  python main.py --config          # Show configuration
  
Environment Variables:
  BINANCE_API_KEY=your_key         # Optional Binance API key
  NEWSAPI_KEY=your_key            # Optional NewsAPI key
  ALPHA_VANTAGE_KEY=your_key      # Optional Alpha Vantage key
  
Note: System works with free alternatives even without API keys.
        """
    )
    
    parser.add_argument('--once', action='store_true',
                       help='Run single workflow and exit')
    parser.add_argument('--test', action='store_true',
                       help='Run system tests')
    parser.add_argument('--config', action='store_true',
                       help='Show current configuration')
    parser.add_argument('--check-deps', action='store_true',
                       help='Check if dependencies are installed')
    parser.add_argument('--version', action='version', version='TrendRadar AI v1.0.0')
    
    args = parser.parse_args()
    
    # Print banner
    print_banner()
    
    # Check dependencies if requested
    if args.check_deps:
        if not check_dependencies():
            sys.exit(1)
        return
    
    # Show configuration
    if args.config:
        config.validate_config()
        show_configuration()
        return
    
    # Run tests
    if args.test:
        if not check_dependencies():
            sys.exit(1)
        run_system_tests()
        return
    
    # Validate configuration
    if not config.validate_config():
        print("❌ Configuration validation failed")
        sys.exit(1)
    
    # Run single workflow
    if args.once:
        if not check_dependencies():
            sys.exit(1)
        asyncio.run(run_single_workflow())
        return
    
    # Start continuous workflow (default)
    if not check_dependencies():
        sys.exit(1)
    
    print("🚀 Starting TrendRadar AI Continuous Workflow")
    print("💡 Press Ctrl+C to stop gracefully")
    print("="*60)
    
    try:
        asyncio.run(orchestrator_main())
    except KeyboardInterrupt:
        print("\n👋 Shutting down TrendRadar AI...")
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        logger.error(f"Unexpected error in main: {e}", exc_info=True)
        sys.exit(1)

if __name__ == "__main__":
    main()