"""
Core Orchestration System for TrendRadar AI
Coordinates all system components, manages workflows, and handles error recovery
"""

import asyncio
import signal
import sys
import traceback
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple, Callable
from dataclasses import dataclass, asdict
from pathlib import Path
import logging
import time
import threading
import queue

from ..config import config
from ..utils.logging_utils import get_logger
from ..utils.common_utils import DataCache, save_json, load_json
from ..data_collectors.data_factory import DataFactory
from ..sentiment_analysis.sentiment_analyzer import sentiment_analyzer
from ..sentiment_analysis.keyword_analyzer import get_keyword_analyzer
from ..feature_engineering.feature_engineer import feature_engineer
from ..ml_models.trend_predictor import get_prediction_system
from ..signal_generation.signal_generator import get_signal_generator
from ..reporting.report_writer import get_report_writer

logger = get_logger(__name__)

@dataclass
class WorkflowStatus:
    """Workflow execution status"""
    step_name: str
    status: str  # "running", "completed", "failed", "skipped"
    start_time: datetime
    end_time: Optional[datetime] = None
    duration: Optional[timedelta] = None
    error_message: Optional[str] = None
    output_data: Optional[Any] = None
    retry_count: int = 0

@dataclass
class SystemState:
    """Current system state"""
    is_running: bool = False
    current_workflow: Optional[str] = None
    last_update: Optional[datetime] = None
    total_workflows_completed: int = 0
    total_workflows_failed: int = 0
    active_alerts: List[str] = None
    system_health: str = "UNKNOWN"
    performance_metrics: Dict[str, float] = None
    workflow_history: List[WorkflowStatus] = None

    def __post_init__(self):
        if self.active_alerts is None:
            self.active_alerts = []
        if self.performance_metrics is None:
            self.performance_metrics = {}
        if self.workflow_history is None:
            self.workflow_history = []

class ErrorRecoveryManager:
    """Manages error recovery and fallback mechanisms"""
    
    def __init__(self):
        self.retry_policies = {
            'api_call': {'max_retries': 3, 'backoff_factor': 2.0},
            'data_processing': {'max_retries': 2, 'backoff_factor': 1.5},
            'model_prediction': {'max_retries': 1, 'backoff_factor': 1.0}
        }
        self.fallback_functions = {}
        self.circuit_breakers = {}
        
        logger.info("Error recovery manager initialized")
    
    def register_fallback(self, operation: str, fallback_func: Callable):
        """Register fallback function for operation"""
        self.fallback_functions[operation] = fallback_func
        logger.info(f"Registered fallback for {operation}")
    
    def register_circuit_breaker(self, service: str, failure_threshold: int = 5, 
                                timeout: timedelta = timedelta(minutes=5)):
        """Register circuit breaker for external service"""
        self.circuit_breakers[service] = {
            'failure_count': 0,
            'last_failure': None,
            'failure_threshold': failure_threshold,
            'timeout': timeout,
            'state': 'CLOSED'  # CLOSED, OPEN, HALF_OPEN
        }
        logger.info(f"Registered circuit breaker for {service}")
    
    async def execute_with_retry(self, operation: str, func: Callable, 
                               *args, **kwargs) -> Any:
        """Execute function with retry logic"""
        policy = self.retry_policies.get(operation, {'max_retries': 1, 'backoff_factor': 1.0})
        max_retries = policy['max_retries']
        backoff_factor = policy['backoff_factor']
        
        for attempt in range(max_retries + 1):
            try:
                if asyncio.iscoroutinefunction(func):
                    result = await func(*args, **kwargs)
                else:
                    result = func(*args, **kwargs)
                
                # Reset circuit breaker on success
                if operation in self.circuit_breakers:
                    self.circuit_breakers[operation]['failure_count'] = 0
                    self.circuit_breakers[operation]['state'] = 'CLOSED'
                
                return result
                
            except Exception as e:
                logger.warning(f"Operation {operation} failed (attempt {attempt + 1}/{max_retries + 1}): {e}")
                
                if attempt < max_retries:
                    # Wait before retry
                    delay = backoff_factor ** attempt
                    await asyncio.sleep(delay)
                else:
                    # All retries exhausted, try fallback
                    if operation in self.fallback_functions:
                        logger.info(f"Attempting fallback for {operation}")
                        try:
                            fallback_result = self.fallback_functions[operation](*args, **kwargs)
                            return fallback_result
                        except Exception as fallback_error:
                            logger.error(f"Fallback for {operation} failed: {fallback_error}")
                    
                    # Check circuit breaker
                    if operation in self.circuit_breakers:
                        self._update_circuit_breaker(operation, e)
                    
                    raise e
    
    def _update_circuit_breaker(self, service: str, error: Exception):
        """Update circuit breaker state"""
        if service not in self.circuit_breakers:
            return
        
        breaker = self.circuit_breakers[service]
        breaker['failure_count'] += 1
        breaker['last_failure'] = datetime.now()
        
        if breaker['failure_count'] >= breaker['failure_threshold']:
            breaker['state'] = 'OPEN'
            logger.error(f"Circuit breaker opened for {service} due to {breaker['failure_count']} failures")
    
    def is_circuit_open(self, service: str) -> bool:
        """Check if circuit breaker is open"""
        if service not in self.circuit_breakers:
            return False
        
        breaker = self.circuit_breakers[service]
        
        if breaker['state'] == 'CLOSED':
            return False
        elif breaker['state'] == 'OPEN':
            # Check if timeout has passed
            time_since_failure = datetime.now() - breaker['last_failure']
            if time_since_failure > breaker['timeout']:
                breaker['state'] = 'HALF_OPEN'
                logger.info(f"Circuit breaker for {service} moved to HALF_OPEN state")
                return False
            return True
        else:  # HALF_OPEN
            return False

class WorkflowOrchestrator:
    """Main orchestrator for managing data collection and analysis workflows"""
    
    def __init__(self):
        self.data_factory = DataFactory()
        self.prediction_system = get_prediction_system()
        self.signal_generator = get_signal_generator()
        self.report_writer = get_report_writer()
        self.error_recovery = ErrorRecoveryManager()
        
        # System state
        self.system_state = SystemState()
        self.workflow_lock = threading.Lock()
        self.stop_event = threading.Event()
        
        # Performance monitoring
        self.metrics = {
            'workflows_executed': 0,
            'workflows_successful': 0,
            'workflows_failed': 0,
            'average_execution_time': 0.0,
            'data_collection_time': 0.0,
            'prediction_time': 0.0,
            'signal_generation_time': 0.0
        }
        
        # Setup error recovery
        self._setup_error_recovery()
        
        logger.info("Workflow orchestrator initialized")
    
    def _setup_error_recovery(self):
        """Setup error recovery mechanisms"""
        # Register fallback functions
        self.error_recovery.register_fallback('data_collection', self._fallback_data_collection)
        self.error_recovery.register_fallback('sentiment_analysis', self._fallback_sentiment_analysis)
        self.error_recovery.register_fallback('prediction', self._fallback_prediction)
        self.error_recovery.register_fallback('signal_generation', self._fallback_signal_generation)
        
        # Register circuit breakers
        self.error_recovery.register_circuit_breaker('binance_api')
        self.error_recovery.register_circuit_breaker('yahoo_finance')
        self.error_recovery.register_circuit_breaker('news_api')
        
        logger.info("Error recovery mechanisms configured")
    
    async def run_continuous_workflow(self, interval_minutes: int = 5):
        """Run continuous workflow with specified interval"""
        logger.info(f"Starting continuous workflow with {interval_minutes} minute intervals")
        
        self.system_state.is_running = True
        self.system_state.system_health = "ACTIVE"
        
        try:
            while not self.stop_event.is_set():
                try:
                    await self.execute_full_workflow()
                    
                    # Wait for next interval
                    self.stop_event.wait(interval_minutes * 60)
                    
                except Exception as e:
                    logger.error(f"Workflow iteration failed: {e}")
                    self.system_state.total_workflows_failed += 1
                    
                    # Wait before next attempt
                    self.stop_event.wait(60)  # 1 minute cooldown
                    
        except KeyboardInterrupt:
            logger.info("Received interrupt signal, shutting down gracefully")
        finally:
            self.system_state.is_running = False
            self.system_state.system_health = "STOPPED"
            logger.info("Continuous workflow stopped")
    
    async def execute_full_workflow(self) -> Dict[str, Any]:
        """Execute the complete data-to-signal workflow"""
        workflow_id = f"workflow_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        workflow_status = WorkflowStatus(
            step_name=workflow_id,
            status="running",
            start_time=datetime.now()
        )
        
        try:
            with self.workflow_lock:
                self.system_state.current_workflow = workflow_id
                self.system_state.last_update = datetime.now()
                
                logger.info(f"Starting workflow: {workflow_id}")
                
                # Step 1: Data Collection
                logger.info("Step 1: Collecting market and social data...")
                market_data, social_data = await self._execute_data_collection()
                workflow_status.output_data = {'market_data': market_data, 'social_data': social_data}
                
                # Step 2: Sentiment Analysis
                logger.info("Step 2: Analyzing sentiment...")
                sentiment_data = await self._execute_sentiment_analysis(social_data)
                
                # Step 3: Feature Engineering
                logger.info("Step 3: Engineering features...")
                features_data = await self._execute_feature_engineering(market_data, sentiment_data)
                
                # Step 4: ML Prediction
                logger.info("Step 4: Generating predictions...")
                predictions = await self._execute_ml_prediction(features_data)
                
                # Step 5: Signal Generation
                logger.info("Step 5: Generating trading signals...")
                signals = await self._execute_signal_generation(predictions, market_data)
                
                # Step 6: Report Generation
                logger.info("Step 6: Generating reports...")
                reports = await self._execute_report_generation(signals, predictions, market_data)
                
                # Update workflow status
                workflow_status.status = "completed"
                workflow_status.end_time = datetime.now()
                workflow_status.duration = workflow_status.end_time - workflow_status.start_time
                
                # Update system metrics
                self._update_metrics(workflow_status.duration.total_seconds(), True)
                
                logger.info(f"Workflow {workflow_id} completed successfully in {workflow_status.duration}")
                
                # Add to history
                self.system_state.workflow_history.append(workflow_status)
                
                # Keep only last 100 workflows
                if len(self.system_state.workflow_history) > 100:
                    self.system_state.workflow_history = self.system_state.workflow_history[-100:]
                
                return {
                    'workflow_id': workflow_id,
                    'status': 'completed',
                    'duration': workflow_status.duration.total_seconds(),
                    'signals_generated': len(signals),
                    'reports_created': len(reports)
                }
                
        except Exception as e:
            logger.error(f"Workflow {workflow_id} failed: {e}")
            
            workflow_status.status = "failed"
            workflow_status.end_time = datetime.now()
            workflow_status.duration = workflow_status.end_time - workflow_status.start_time
            workflow_status.error_message = str(e)
            
            # Update system metrics
            self._update_metrics(workflow_status.duration.total_seconds(), False)
            
            # Add to history
            self.system_state.workflow_history.append(workflow_status)
            
            # Update system state
            self.system_state.total_workflows_failed += 1
            self.system_state.system_health = "DEGRADED"
            
            raise e
        
        finally:
            self.system_state.current_workflow = None
            self.system_state.last_update = datetime.now()
    
    async def _execute_data_collection(self) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Execute data collection step"""
        start_time = time.time()
        
        try:
            # Use error recovery for data collection
            market_data = await self.error_recovery.execute_with_retry(
                'data_collection',
                self.data_factory.collect_market_data
            )
            
            social_data = await self.error_recovery.execute_with_retry(
                'data_collection',
                self.data_factory.collect_social_data
            )
            
            self.metrics['data_collection_time'] = time.time() - start_time
            
            return market_data, social_data
            
        except Exception as e:
            logger.error(f"Data collection failed: {e}")
            # Return fallback data
            return await self._fallback_data_collection()
    
    async def _execute_sentiment_analysis(self, social_data: Dict[str, Any]) -> Dict[str, Any]:
        """Execute sentiment analysis step"""
        start_time = time.time()
        
        try:
            sentiment_results = []
            
            # Analyze Reddit posts
            if 'reddit_data' in social_data and social_data['reddit_data']:
                reddit_texts = [post.get('title', '') + ' ' + post.get('content', '') 
                              for post in social_data['reddit_data']]
                reddit_results = sentiment_analyzer.analyze_batch(reddit_texts, "ensemble")
                sentiment_results.extend(reddit_results)
            
            # Analyze Twitter posts
            if 'twitter_data' in social_data and social_data['twitter_data']:
                twitter_texts = [tweet.get('text', '') for tweet in social_data['twitter_data']]
                twitter_results = sentiment_analyzer.analyze_batch(twitter_texts, "ensemble")
                sentiment_results.extend(twitter_results)
            
            # Aggregate sentiment
            if sentiment_results:
                aggregated_sentiment = sentiment_analyzer.aggregate_sentiment(sentiment_results)
                
                # Get trending keywords
                keyword_analyzer = get_keyword_analyzer()
                if 'reddit_data' in social_data:
                    all_texts = reddit_texts if 'reddit_texts' in locals() else []
                    trending_keywords = keyword_analyzer.get_top_trending_keywords(all_texts)
                else:
                    trending_keywords = []
                
                return {
                    'aggregated_sentiment': aggregated_sentiment,
                    'trending_keywords': trending_keywords,
                    'analysis_count': len(sentiment_results)
                }
            else:
                return await self._fallback_sentiment_analysis()
            
        except Exception as e:
            logger.error(f"Sentiment analysis failed: {e}")
            return await self._fallback_sentiment_analysis()
    
    async def _execute_feature_engineering(self, market_data: Dict[str, Any], 
                                         sentiment_data: Dict[str, Any]) -> Dict[str, Any]:
        """Execute feature engineering step"""
        try:
            # Create features for each symbol
            features_data = {}
            
            # Process crypto data
            if 'crypto_data' in market_data and market_data['crypto_data']:
                for market_item in market_data['crypto_data'][-10:]:  # Last 10 records
                    symbol = market_item.symbol
                    
                    # Get historical data for technical analysis
                    historical_data = self._get_historical_data_for_symbol(symbol, market_data)
                    
                    # Create ML features
                    ml_features = feature_engineer.create_ml_features(
                        symbol=symbol,
                        current_data=market_item,
                        historical_data=historical_data,
                        sentiment_data=sentiment_data.get('aggregated_sentiment'),
                        market_data=market_data,
                        keyword_data=sentiment_data.get('trending_keywords')
                    )
                    
                    features_data[symbol] = ml_features
            
            return features_data
            
        except Exception as e:
            logger.error(f"Feature engineering failed: {e}")
            return {}
    
    async def _execute_ml_prediction(self, features_data: Dict[str, Any]) -> List[Any]:
        """Execute ML prediction step"""
        start_time = time.time()
        
        try:
            predictions = []
            
            for symbol, features in features_data.items():
                try:
                    # Create feature vector
                    feature_vector = feature_engineer.create_feature_vector(features)
                    
                    # Generate prediction
                    prediction = self.prediction_system.predict(
                        feature_vector, 
                        symbol=symbol,
                        use_ensemble=True
                    )
                    
                    predictions.append(prediction)
                    
                except Exception as e:
                    logger.error(f"Prediction failed for {symbol}: {e}")
                    # Add fallback prediction
                    fallback_pred = await self._fallback_prediction()
                    fallback_pred.symbol = symbol
                    predictions.append(fallback_pred)
            
            self.metrics['prediction_time'] = time.time() - start_time
            
            return predictions
            
        except Exception as e:
            logger.error(f"ML prediction failed: {e}")
            return await self._fallback_prediction()
    
    async def _execute_signal_generation(self, predictions: List[Any], 
                                       market_data: Dict[str, Any]) -> List[Any]:
        """Execute signal generation step"""
        start_time = time.time()
        
        try:
            # Get current prices
            current_prices = {}
            
            if 'crypto_data' in market_data:
                for item in market_data['crypto_data']:
                    if hasattr(item, 'symbol') and hasattr(item, 'close_price'):
                        current_prices[item.symbol] = item.close_price
            
            # Extract market conditions
            market_conditions = {
                'volatility': self._calculate_market_volatility(market_data),
                'stress': self._calculate_market_stress(market_data),
                'fear_greed_index': 50.0  # Placeholder
            }
            
            # Generate signals
            signals = self.signal_generator.generate_multiple_signals(
                predictions, current_prices, market_conditions
            )
            
            self.metrics['signal_generation_time'] = time.time() - start_time
            
            return signals
            
        except Exception as e:
            logger.error(f"Signal generation failed: {e}")
            return await self._fallback_signal_generation()
    
    async def _execute_report_generation(self, signals: List[Any], 
                                       predictions: List[Any], 
                                       market_data: Dict[str, Any]) -> Dict[str, str]:
        """Execute report generation step"""
        try:
            # Add signals to report writer
            for signal in signals:
                self.report_writer.add_signal(signal)
            
            # Generate analysis data
            analysis_data = {
                'total_signals': len(signals),
                'avg_confidence': np.mean([s.confidence for s in signals]) if signals else 0,
                'signal_types': {s.signal_type: 0 for s in signals},
                'symbols_tracked': list(set(s.symbol for s in signals)),
                'market_data_points': len(market_data.get('crypto_data', [])) + len(market_data.get('stock_data', []))
            }
            
            # Count signal types
            for signal in signals:
                analysis_data['signal_types'][signal.signal_type] += 1
            
            # Generate all reports
            reports = self.report_writer.generate_all_reports(signals, analysis_data)
            
            return reports
            
        except Exception as e:
            logger.error(f"Report generation failed: {e}")
            return {}
    
    def _update_metrics(self, execution_time: float, success: bool):
        """Update system performance metrics"""
        self.metrics['workflows_executed'] += 1
        
        if success:
            self.metrics['workflows_successful'] += 1
            self.system_state.total_workflows_completed += 1
        else:
            self.metrics['workflows_failed'] += 1
            self.system_state.total_workflows_failed += 1
        
        # Update average execution time
        total_workflows = self.metrics['workflows_executed']
        current_avg = self.metrics['average_execution_time']
        self.metrics['average_execution_time'] = ((current_avg * (total_workflows - 1)) + execution_time) / total_workflows
    
    def _get_historical_data_for_symbol(self, symbol: str, market_data: Dict[str, Any]) -> Any:
        """Get historical data for a specific symbol"""
        # This is a simplified implementation
        # In practice, you'd get proper historical OHLCV data
        import pandas as pd
        from datetime import datetime, timedelta
        
        dates = pd.date_range(start=datetime.now() - timedelta(days=30), periods=30, freq='D')
        np.random.seed(42)
        base_price = 50000 if 'BTC' in symbol else 3000 if 'ETH' in symbol else 100
        
        historical_data = pd.DataFrame({
            'open': [base_price + np.random.normal(0, base_price * 0.02) for _ in range(30)],
            'high': [base_price + abs(np.random.normal(0, base_price * 0.03)) for _ in range(30)],
            'low': [base_price - abs(np.random.normal(0, base_price * 0.03)) for _ in range(30)],
            'close': [base_price + np.random.normal(0, base_price * 0.02) for _ in range(30)],
            'volume': [np.random.uniform(1000000, 2000000) for _ in range(30)]
        }, index=dates)
        
        return historical_data
    
    def _calculate_market_volatility(self, market_data: Dict[str, Any]) -> float:
        """Calculate overall market volatility"""
        # Simplified volatility calculation
        return 0.5  # Placeholder
    
    def _calculate_market_stress(self, market_data: Dict[str, Any]) -> float:
        """Calculate market stress indicator"""
        # Simplified stress calculation
        return 0.3  # Placeholder
    
    # Fallback methods
    async def _fallback_data_collection(self) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Fallback data collection"""
        logger.info("Using fallback data collection")
        
        # Return minimal fallback data
        market_data = {
            'timestamp': datetime.now(),
            'crypto_data': [],
            'stock_data': [],
            'news_data': []
        }
        
        social_data = {
            'timestamp': datetime.now(),
            'reddit_data': [],
            'twitter_data': [],
            'trends_data': []
        }
        
        return market_data, social_data
    
    async def _fallback_sentiment_analysis(self) -> Dict[str, Any]:
        """Fallback sentiment analysis"""
        logger.info("Using fallback sentiment analysis")
        
        from ..sentiment_analysis.sentiment_analyzer import AggregatedSentiment
        
        return {
            'aggregated_sentiment': AggregatedSentiment(
                overall_score=0.0,
                confidence=0.0,
                positive_ratio=0.33,
                negative_ratio=0.33,
                neutral_ratio=0.34,
                dominant_keywords=[],
                sentiment_trend="stable",
                analysis_count=0,
                time_period=(datetime.now(), datetime.now())
            ),
            'trending_keywords': [],
            'analysis_count': 0
        }
    
    async def _fallback_prediction(self):
        """Fallback prediction"""
        from ..ml_models.trend_predictor import PredictionResult
        
        return PredictionResult(
            symbol="UNKNOWN",
            timestamp=datetime.now(),
            trend_score=0.5,
            prediction=0.0,
            confidence=0.0,
            prediction_direction="neutral",
            time_horizon="1d",
            model_used="fallback",
            features_used=0,
            contributing_factors={}
        )
    
    async def _fallback_signal_generation(self) -> List[Any]:
        """Fallback signal generation"""
        from ..signal_generation.signal_generator import TradingSignal
        
        return [
            TradingSignal(
                symbol="BTCUSDT",
                signal_type="HOLD",
                timestamp=datetime.now(),
                trend_score=0.5,
                confidence=0.0,
                entry_price=50000.0,
                reasoning="Fallback signal due to system error"
            )
        ]
    
    def get_system_status(self) -> SystemState:
        """Get current system status"""
        self.system_state.performance_metrics = self.metrics.copy()
        self.system_state.last_update = datetime.now()
        
        # Determine overall health
        if self.system_state.is_running:
            if self.metrics['workflows_executed'] > 0:
                success_rate = self.metrics['workflows_successful'] / self.metrics['workflows_executed']
                if success_rate > 0.9:
                    self.system_state.system_health = "HEALTHY"
                elif success_rate > 0.7:
                    self.system_state.system_health = "DEGRADED"
                else:
                    self.system_state.system_health = "UNHEALTHY"
            else:
                self.system_state.system_health = "ACTIVE"
        else:
            self.system_state.system_health = "STOPPED"
        
        return self.system_state
    
    def stop(self):
        """Stop the orchestrator"""
        logger.info("Stopping workflow orchestrator")
        self.stop_event.set()
        self.system_state.is_running = False

# Global orchestrator instance
orchestrator = None

def get_orchestrator() -> WorkflowOrchestrator:
    """Get or create orchestrator instance"""
    global orchestrator
    if orchestrator is None:
        orchestrator = WorkflowOrchestrator()
    return orchestrator

# Main entry function
async def main():
    """Main entry point for TrendRadar AI"""
    logger.info("Starting TrendRadar AI System")
    
    # Handle shutdown gracefully
    def signal_handler(signum, frame):
        logger.info(f"Received signal {signum}, shutting down gracefully...")
        orchestrator.stop()
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    try:
        # Get orchestrator and start continuous workflow
        orchestrator = get_orchestrator()
        
        # Start scheduled reports
        orchestrator.report_writer.start_scheduled_reports()
        
        # Run continuous workflow
        await orchestrator.run_continuous_workflow(interval_minutes=5)
        
    except KeyboardInterrupt:
        logger.info("Received keyboard interrupt")
    except Exception as e:
        logger.error(f"System error: {e}")
        logger.error(traceback.format_exc())
    finally:
        if orchestrator:
            orchestrator.stop()
        logger.info("TrendRadar AI System stopped")

if __name__ == "__main__":
    asyncio.run(main())