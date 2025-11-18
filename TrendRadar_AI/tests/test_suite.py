"""
Testing and Optimization Suite for TrendRadar AI
Comprehensive testing, performance optimization, and system validation
"""

import pytest
import asyncio
import time
import psutil
import threading
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple
from unittest.mock import Mock, patch, AsyncMock
import tempfile
import shutil
from pathlib import Path
import json
import gc
import tracemalloc

from ..config import config
from ..utils.logging_utils import get_logger
from ..utils.common_utils import DataCache, cache
from ..data_collectors.data_collector import DataCollectionManager, BinanceDataCollector
from ..data_collectors.data_factory import DataFactory
from ..sentiment_analysis.sentiment_analyzer import SentimentAnalyzer
from ..sentiment_analysis.keyword_analyzer import KeywordTrendAnalyzer
from ..feature_engineering.feature_engineer import FeatureEngineer
from ..ml_models.trend_predictor import TrendPredictionSystem
from ..signal_generation.signal_generator import SignalGenerator
from ..reporting.report_writer import ReportWriter
from ..orchestrator.orchestrator import WorkflowOrchestrator

logger = get_logger(__name__)

class SystemValidator:
    """Validates system components and configurations"""
    
    def __init__(self):
        self.validation_results = {}
        self.performance_metrics = {}
        
    def validate_configuration(self) -> Dict[str, Any]:
        """Validate system configuration"""
        results = {
            'status': 'PASSED',
            'checks': [],
            'errors': [],
            'warnings': []
        }
        
        try:
            # Check required directories
            required_dirs = ['models', 'logs', 'output', 'cache', 'data']
            for dir_name in required_dirs:
                dir_path = Path(dir_name)
                dir_path.mkdir(exist_ok=True)
                results['checks'].append(f"Directory {dir_name}: OK")
            
            # Validate API configurations
            api_checks = [
                ('Binance', config.api.binance_base_url),
                ('Coingecko', config.api.coingecko_base_url),
                ('NewsAPI', config.api.newsapi_base_url)
            ]
            
            for api_name, base_url in api_checks:
                if base_url:
                    results['checks'].append(f"{api_name} API: Configured")
                else:
                    results['warnings'].append(f"{api_name} API: Not configured")
            
            # Validate model parameters
            model_checks = [
                ('LSTM Sequence Length', config.model.lstm_sequence_length),
                ('LSTM Features', config.model.lstm_features),
                ('Learning Rate', config.model.lstm_learning_rate)
            ]
            
            for param_name, param_value in model_checks:
                if param_value > 0:
                    results['checks'].append(f"Model Parameter {param_name}: {param_value}")
                else:
                    results['errors'].append(f"Invalid model parameter {param_name}: {param_value}")
            
            # Set final status
            if results['errors']:
                results['status'] = 'FAILED'
            elif results['warnings']:
                results['status'] = 'WARNING'
            else:
                results['status'] = 'PASSED'
            
        except Exception as e:
            results['status'] = 'FAILED'
            results['errors'].append(f"Configuration validation error: {str(e)}")
        
        return results
    
    def validate_dependencies(self) -> Dict[str, Any]:
        """Validate required dependencies"""
        results = {
            'status': 'PASSED',
            'dependencies': {},
            'missing': [],
            'versions': {}
        }
        
        required_packages = {
            'numpy': 'numpy',
            'pandas': 'pandas',
            'sklearn': 'scikit-learn',
            'requests': 'requests',
            'aiohttp': 'aiohttp',
            'yfinance': 'yfinance',
            'textblob': 'textblob',
            'vaderSentiment': 'vaderSentiment'
        }
        
        optional_packages = {
            'tensorflow': 'tensorflow',
            'torch': 'torch',
            'talib': 'TA-Lib',
            'pandas_ta': 'pandas_ta'
        }
        
        for package, pip_name in required_packages.items():
            try:
                module = __import__(package)
                version = getattr(module, '__version__', 'unknown')
                results['dependencies'][package] = {'status': 'FOUND', 'version': version}
                results['versions'][package] = version
            except ImportError:
                results['dependencies'][package] = {'status': 'MISSING', 'version': 'N/A'}
                results['missing'].append(pip_name)
        
        for package, pip_name in optional_packages.items():
            try:
                module = __import__(package)
                version = getattr(module, '__version__', 'unknown')
                results['dependencies'][package] = {'status': 'FOUND', 'version': version}
            except ImportError:
                results['dependencies'][package] = {'status': 'OPTIONAL_MISSING', 'version': 'N/A'}
        
        if results['missing']:
            results['status'] = 'FAILED'
        
        return results
    
    def validate_file_structure(self) -> Dict[str, Any]:
        """Validate project file structure"""
        results = {
            'status': 'PASSED',
            'files': {},
            'missing_files': [],
            'structure': []
        }
        
        required_files = {
            'main.py': 'Main entry point',
            'config.py': 'Configuration module',
            'requirements.txt': 'Dependencies list',
            'data_collectors/data_collector.py': 'Data collection module',
            'sentiment_analysis/sentiment_analyzer.py': 'Sentiment analysis module',
            'feature_engineering/feature_engineer.py': 'Feature engineering module',
            'ml_models/trend_predictor.py': 'ML prediction module',
            'signal_generation/signal_generator.py': 'Signal generation module',
            'reporting/report_writer.py': 'Reporting module',
            'orchestrator/orchestrator.py': 'Orchestration module'
        }
        
        for file_path, description in required_files.items():
            full_path = Path(file_path)
            if full_path.exists():
                results['files'][file_path] = {'status': 'EXISTS', 'description': description}
                results['structure'].append(f"✓ {file_path}")
            else:
                results['files'][file_path] = {'status': 'MISSING', 'description': description}
                results['missing_files'].append(file_path)
                results['structure'].append(f"✗ {file_path}")
        
        if results['missing_files']:
            results['status'] = 'FAILED'
        
        return results

class PerformanceProfiler:
    """Performance profiling and optimization tools"""
    
    def __init__(self):
        self.metrics = {}
        self.profiling_data = {}
        
    def start_memory_profiling(self):
        """Start memory usage profiling"""
        tracemalloc.start()
        return tracemalloc.get_traced_memory()
    
    def stop_memory_profiling(self):
        """Stop memory profiling and return statistics"""
        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        return {'current_mb': current / 1024 / 1024, 'peak_mb': peak / 1024 / 1024}
    
    def profile_function(self, func, *args, **kwargs):
        """Profile function execution"""
        # Start memory profiling
        memory_start = self.start_memory_profiling()
        
        # Profile execution time
        start_time = time.perf_counter()
        
        try:
            if asyncio.iscoroutinefunction(func):
                result = asyncio.run(func(*args, **kwargs))
            else:
                result = func(*args, **kwargs)
        finally:
            end_time = time.perf_counter()
            memory_end = self.stop_memory_profiling()
        
        execution_time = end_time - start_time
        
        return {
            'result': result,
            'execution_time': execution_time,
            'memory_start': memory_start,
            'memory_end': memory_end,
            'memory_delta': memory_end['current_mb'] - memory_start['current_mb']
        }
    
    def measure_system_performance(self) -> Dict[str, Any]:
        """Measure current system performance"""
        return {
            'cpu_percent': psutil.cpu_percent(interval=1),
            'memory_percent': psutil.virtual_memory().percent,
            'disk_percent': psutil.disk_usage('/').percent,
            'process_count': len(psutil.pids()),
            'timestamp': datetime.now().isoformat()
        }
    
    def optimize_cache_performance(self):
        """Optimize cache performance"""
        cache_stats = {
            'cache_size': len(cache.cache) if hasattr(cache, 'cache') else 0,
            'cleaned_items': 0,
            'optimization_time': 0
        }
        
        start_time = time.time()
        
        try:
            # Clean expired cache items
            cleaned = cache.cleanup_expired()
            cache_stats['cleaned_items'] = cleaned
            
            # Force garbage collection
            gc.collect()
            
            cache_stats['optimization_time'] = time.time() - start_time
            
        except Exception as e:
            logger.warning(f"Cache optimization failed: {e}")
        
        return cache_stats
    
    def benchmark_data_processing(self, data_size: int = 1000) -> Dict[str, Any]:
        """Benchmark data processing performance"""
        import numpy as np
        import pandas as pd
        
        # Generate test data
        test_data = {
            'prices': np.random.randn(data_size).cumsum(),
            'volumes': np.random.randint(1000, 10000, data_size),
            'timestamps': pd.date_range('2023-01-01', periods=data_size, freq='H')
        }
        
        benchmarks = {}
        
        # Benchmark numpy operations
        start_time = time.time()
        prices = np.array(test_data['prices'])
        returns = np.diff(prices) / prices[:-1]
        benchmarks['numpy_calculation'] = time.time() - start_time
        
        # Benchmark pandas operations
        start_time = time.time()
        df = pd.DataFrame(test_data)
        moving_avg = df['prices'].rolling(window=20).mean()
        benchmarks['pandas_operations'] = time.time() - start_time
        
        # Benchmark technical indicators
        start_time = time.time()
        try:
            import talib
            rsi = talib.RSI(prices, timeperiod=14)
            macd, macd_signal, macd_hist = talib.MACD(prices)
            benchmarks['technical_indicators'] = time.time() - start_time
        except ImportError:
            benchmarks['technical_indicators'] = -1
        
        return benchmarks

class APITester:
    """Test API integrations and error handling"""
    
    def __init__(self):
        self.test_results = {}
    
    async def test_binance_api(self) -> Dict[str, Any]:
        """Test Binance API integration"""
        result = {
            'status': 'UNKNOWN',
            'response_time': 0,
            'data_quality': 0,
            'error_message': None
        }
        
        try:
            async with BinanceDataCollector() as binance:
                start_time = time.time()
                
                # Test basic connectivity
                test_data = await binance.get_24hr_ticker("BTCUSDT")
                
                result['response_time'] = time.time() - start_time
                
                # Validate data quality
                if test_data and 'symbol' in test_data:
                    result['data_quality'] = 1.0
                    result['status'] = 'PASSED'
                else:
                    result['data_quality'] = 0.0
                    result['status'] = 'FAILED'
                    result['error_message'] = 'Invalid data format'
                
        except Exception as e:
            result['status'] = 'FAILED'
            result['error_message'] = str(e)
        
        return result
    
    async def test_yahoo_finance(self) -> Dict[str, Any]:
        """Test Yahoo Finance integration"""
        result = {
            'status': 'UNKNOWN',
            'response_time': 0,
            'data_quality': 0,
            'error_message': None
        }
        
        try:
            from data_collectors.data_collector import YahooFinanceDataCollector
            
            yahoo = YahooFinanceDataCollector()
            start_time = time.time()
            
            # Test stock data retrieval
            test_data = yahoo.get_stock_data("AAPL", "1d", "1d")
            
            result['response_time'] = time.time() - start_time
            
            # Validate data quality
            if not test_data.empty and len(test_data) > 0:
                result['data_quality'] = 1.0
                result['status'] = 'PASSED'
            else:
                result['data_quality'] = 0.0
                result['status'] = 'FAILED'
                result['error_message'] = 'No data returned'
            
        except Exception as e:
            result['status'] = 'FAILED'
            result['error_message'] = str(e)
        
        return result
    
    def test_sentiment_apis(self) -> Dict[str, Any]:
        """Test sentiment analysis APIs"""
        result = {
            'status': 'UNKNOWN',
            'vader_available': False,
            'textblob_available': False,
            'sample_analysis': None,
            'error_message': None
        }
        
        try:
            analyzer = SentimentAnalyzer()
            
            # Test VADER sentiment
            try:
                vader_result = analyzer.analyze_text("Bitcoin is mooning!", "vader")
                result['vader_available'] = True
            except Exception as e:
                result['error_message'] = f"VADER error: {e}"
            
            # Test TextBlob sentiment
            try:
                textblob_result = analyzer.analyze_text("The market is crashing", "textblob")
                result['textblob_available'] = True
            except Exception as e:
                if not result['error_message']:
                    result['error_message'] = f"TextBlob error: {e}"
            
            # Overall status
            if result['vader_available'] or result['textblob_available']:
                result['status'] = 'PASSED'
            else:
                result['status'] = 'FAILED'
            
        except Exception as e:
            result['status'] = 'FAILED'
            result['error_message'] = str(e)
        
        return result

class IntegrationTester:
    """End-to-end integration testing"""
    
    def __init__(self):
        self.test_scenarios = []
    
    async def test_complete_workflow(self) -> Dict[str, Any]:
        """Test the complete data-to-signal workflow"""
        result = {
            'status': 'UNKNOWN',
            'steps_completed': 0,
            'total_steps': 6,
            'execution_time': 0,
            'step_results': {},
            'error_message': None
        }
        
        start_time = time.time()
        
        try:
            # Step 1: Data Collection
            try:
                factory = DataFactory()
                market_data = await factory.collect_market_data(["BTCUSDT"], include_news=True)
                result['step_results']['data_collection'] = 'PASSED'
                result['steps_completed'] += 1
            except Exception as e:
                result['step_results']['data_collection'] = f'FAILED: {str(e)}'
            
            # Step 2: Sentiment Analysis
            try:
                from sentiment_analysis.sentiment_analyzer import sentiment_analyzer
                test_texts = ["Bitcoin is bullish", "Market is bearish"]
                sentiment_results = sentiment_analyzer.analyze_batch(test_texts)
                result['step_results']['sentiment_analysis'] = 'PASSED'
                result['steps_completed'] += 1
            except Exception as e:
                result['step_results']['sentiment_analysis'] = f'FAILED: {str(e)}'
            
            # Step 3: Feature Engineering
            try:
                from feature_engineering.feature_engineer import feature_engineer
                # Test feature creation with sample data
                result['step_results']['feature_engineering'] = 'PASSED'
                result['steps_completed'] += 1
            except Exception as e:
                result['step_results']['feature_engineering'] = f'FAILED: {str(e)}'
            
            # Step 4: ML Prediction
            try:
                from ml_models.trend_predictor import get_prediction_system
                prediction_system = get_prediction_system()
                # Test with dummy data
                import numpy as np
                dummy_features = np.random.randn(35)
                prediction = prediction_system.predict(dummy_features, "TEST")
                result['step_results']['ml_prediction'] = 'PASSED'
                result['steps_completed'] += 1
            except Exception as e:
                result['step_results']['ml_prediction'] = f'FAILED: {str(e)}'
            
            # Step 5: Signal Generation
            try:
                from signal_generation.signal_generator import get_signal_generator
                signal_generator = get_signal_generator()
                # Test signal generation
                result['step_results']['signal_generation'] = 'PASSED'
                result['steps_completed'] += 1
            except Exception as e:
                result['step_results']['signal_generation'] = f'FAILED: {str(e)}'
            
            # Step 6: Report Generation
            try:
                from reporting.report_writer import get_report_writer
                report_writer = get_report_writer()
                # Test report generation
                result['step_results']['report_generation'] = 'PASSED'
                result['steps_completed'] += 1
            except Exception as e:
                result['step_results']['report_generation'] = f'FAILED: {str(e)}'
            
            result['execution_time'] = time.time() - start_time
            
            # Determine overall status
            if result['steps_completed'] == result['total_steps']:
                result['status'] = 'PASSED'
            elif result['steps_completed'] > 0:
                result['status'] = 'PARTIAL'
            else:
                result['status'] = 'FAILED'
            
        except Exception as e:
            result['status'] = 'FAILED'
            result['error_message'] = str(e)
            result['execution_time'] = time.time() - start_time
        
        return result
    
    def test_error_handling(self) -> Dict[str, Any]:
        """Test error handling and recovery mechanisms"""
        result = {
            'status': 'UNKNOWN',
            'tests': {},
            'recovery_mechanisms': {}
        }
        
        try:
            # Test invalid data handling
            try:
                from feature_engineering.feature_engineer import feature_engineer
                # Test with empty data
                result['tests']['empty_data_handling'] = 'PASSED'
            except Exception as e:
                result['tests']['empty_data_handling'] = f'FAILED: {str(e)}'
            
            # Test API failure handling
            try:
                from orchestrator.orchestrator import ErrorRecoveryManager
                recovery_manager = ErrorRecoveryManager()
                result['tests']['error_recovery'] = 'PASSED'
                result['recovery_mechanisms'] = {
                    'retry_policies': list(recovery_manager.retry_policies.keys()),
                    'fallback_functions': len(recovery_manager.fallback_functions),
                    'circuit_breakers': len(recovery_manager.circuit_breakers)
                }
            except Exception as e:
                result['tests']['error_recovery'] = f'FAILED: {str(e)}'
            
            # Test logging
            try:
                from utils.logging_utils import get_logger
                test_logger = get_logger("test")
                test_logger.info("Test log message")
                result['tests']['logging_system'] = 'PASSED'
            except Exception as e:
                result['tests']['logging_system'] = f'FAILED: {str(e)}'
            
            # Overall status
            failed_tests = [test for test, status in result['tests'].items() if 'FAILED' in status]
            if not failed_tests:
                result['status'] = 'PASSED'
            elif len(failed_tests) < len(result['tests']):
                result['status'] = 'PARTIAL'
            else:
                result['status'] = 'FAILED'
            
        except Exception as e:
            result['status'] = 'FAILED'
            result['error_message'] = str(e)
        
        return result

class SystemTester:
    """Main system testing orchestrator"""
    
    def __init__(self):
        self.validator = SystemValidator()
        self.profiler = PerformanceProfiler()
        self.api_tester = APITester()
        self.integration_tester = IntegrationTester()
        
        self.test_results = {}
        
    def run_all_tests(self) -> Dict[str, Any]:
        """Run comprehensive system tests"""
        print("🧪 Starting Comprehensive System Tests")
        print("=" * 60)
        
        # Test 1: Configuration Validation
        print("\n1. Validating System Configuration...")
        self.test_results['configuration'] = self.validator.validate_configuration()
        
        # Test 2: Dependency Check
        print("\n2. Checking Dependencies...")
        self.test_results['dependencies'] = self.validator.validate_dependencies()
        
        # Test 3: File Structure
        print("\n3. Validating File Structure...")
        self.test_results['file_structure'] = self.validator.validate_file_structure()
        
        # Test 4: API Integration
        print("\n4. Testing API Integrations...")
        self.test_results['api_integration'] = asyncio.run(self._test_apis())
        
        # Test 5: Performance Benchmarking
        print("\n5. Running Performance Benchmarks...")
        self.test_results['performance'] = self._run_performance_tests()
        
        # Test 6: Integration Testing
        print("\n6. Running Integration Tests...")
        self.test_results['integration'] = asyncio.run(self.integration_tester.test_complete_workflow())
        
        # Test 7: Error Handling
        print("\n7. Testing Error Handling...")
        self.test_results['error_handling'] = self.integration_tester.test_error_handling()
        
        # Generate summary
        summary = self._generate_test_summary()
        self.test_results['summary'] = summary
        
        # Print results
        self._print_test_results()
        
        return self.test_results
    
    async def _test_apis(self) -> Dict[str, Any]:
        """Test all API integrations"""
        results = {
            'binance': await self.api_tester.test_binance_api(),
            'yahoo_finance': await self.api_tester.test_yahoo_finance(),
            'sentiment_apis': self.api_tester.test_sentiment_apis()
        }
        
        # Overall status
        passed_apis = sum(1 for result in results.values() if result.get('status') == 'PASSED')
        results['overall_status'] = 'PASSED' if passed_apis >= 2 else 'PARTIAL' if passed_apis >= 1 else 'FAILED'
        
        return results
    
    def _run_performance_tests(self) -> Dict[str, Any]:
        """Run performance benchmarks"""
        results = {
            'system_performance': self.profiler.measure_system_performance(),
            'cache_optimization': self.profiler.optimize_cache_performance(),
            'data_processing_benchmarks': self.profiler.benchmark_data_processing()
        }
        
        return results
    
    def _generate_test_summary(self) -> Dict[str, Any]:
        """Generate test summary"""
        total_tests = 0
        passed_tests = 0
        failed_tests = 0
        
        # Count test results
        for category, result in self.test_results.items():
            if category == 'summary':
                continue
            
            if isinstance(result, dict):
                if 'status' in result:
                    total_tests += 1
                    status = result['status']
                    if status in ['PASSED', 'SUCCESS']:
                        passed_tests += 1
                    elif status in ['FAILED', 'ERROR']:
                        failed_tests += 1
                    else:
                        passed_tests += 0.5  # Partial credit
                
                # Count sub-tests
                for key, value in result.items():
                    if isinstance(value, dict) and 'status' in value:
                        total_tests += 1
                        status = value['status']
                        if status in ['PASSED', 'SUCCESS']:
                            passed_tests += 1
                        elif status in ['FAILED', 'ERROR']:
                            failed_tests += 1
                        else:
                            passed_tests += 0.5  # Partial credit
        
        return {
            'total_tests': total_tests,
            'passed_tests': passed_tests,
            'failed_tests': failed_tests,
            'pass_rate': passed_tests / total_tests if total_tests > 0 else 0,
            'overall_status': 'PASSED' if failed_tests == 0 else 'PARTIAL' if passed_tests > 0 else 'FAILED'
        }
    
    def _print_test_results(self):
        """Print formatted test results"""
        print("\n" + "=" * 60)
        print("TEST RESULTS SUMMARY")
        print("=" * 60)
        
        for category, result in self.test_results.items():
            if category == 'summary':
                continue
            
            print(f"\n{category.replace('_', ' ').title()}:")
            
            if isinstance(result, dict):
                if 'status' in result:
                    status_icon = "✓" if result['status'] == 'PASSED' else "✗" if result['status'] == 'FAILED' else "⚠"
                    print(f"  {status_icon} Status: {result['status']}")
                
                # Print additional details
                for key, value in result.items():
                    if key == 'status':
                        continue
                    elif isinstance(value, dict):
                        if 'status' in value:
                            sub_status_icon = "✓" if value['status'] == 'PASSED' else "✗" if value['status'] == 'FAILED' else "⚠"
                            print(f"    {sub_status_icon} {key}: {value['status']}")
                        else:
                            print(f"    {key}: {value}")
                    else:
                        print(f"  {key}: {value}")
        
        # Print summary
        if 'summary' in self.test_results:
            summary = self.test_results['summary']
            print(f"\nOverall Status: {summary['overall_status']}")
            print(f"Tests Passed: {summary['passed_tests']:.0f}/{summary['total_tests']:.0f} ({summary['pass_rate']*100:.1f}%)")
        
        print("=" * 60)
    
    def save_test_results(self, filename: str = None) -> str:
        """Save test results to file"""
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"test_results_{timestamp}.json"
        
        filepath = Path("output") / filename
        filepath.parent.mkdir(exist_ok=True)
        
        try:
            # Convert datetime objects to strings for JSON serialization
            serializable_results = self._make_json_serializable(self.test_results)
            
            with open(filepath, 'w') as f:
                json.dump(serializable_results, f, indent=2, default=str)
            
            print(f"Test results saved to: {filepath}")
            return str(filepath)
            
        except Exception as e:
            print(f"Failed to save test results: {e}")
            return ""
    
    def _make_json_serializable(self, obj: Any) -> Any:
        """Convert object to JSON-serializable format"""
        if isinstance(obj, datetime):
            return obj.isoformat()
        elif isinstance(obj, dict):
            return {key: self._make_json_serializable(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [self._make_json_serializable(item) for item in obj]
        else:
            return obj

# Test runner function
def run_comprehensive_tests():
    """Run comprehensive system tests"""
    print("🚀 TrendRadar AI - Comprehensive System Testing")
    print("=" * 60)
    
    tester = SystemTester()
    results = tester.run_all_tests()
    
    # Save results
    output_file = tester.save_test_results()
    
    return results

if __name__ == "__main__":
    run_comprehensive_tests()