"""
Reporting and Output System for TrendRadar AI
Generates comprehensive reports, CSV outputs, and real-time signal displays
"""

import csv
import json
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Union
from dataclasses import asdict
from pathlib import Path
import logging
import threading
import time
import schedule

from ..config import config
from ..utils.logging_utils import get_logger
from ..utils.common_utils import DataCache, save_json, load_json
from ..signal_generation.signal_generator import TradingSignal, SignalPerformance, get_signal_generator

logger = get_logger(__name__)

class CSVReportGenerator:
    """Generates CSV reports for trading signals and analysis"""
    
    def __init__(self):
        self.output_dir = Path(config.system.output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Create subdirectories
        (self.output_dir / "signals").mkdir(exist_ok=True)
        (self.output_dir / "analysis").mkdir(exist_ok=True)
        (self.output_dir / "performance").mkdir(exist_ok=True)
        
        logger.info("CSV report generator initialized")
    
    def generate_signals_csv(self, signals: List[TradingSignal], 
                           filename: str = None) -> str:
        """Generate CSV file with trading signals"""
        try:
            if filename is None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"trading_signals_{timestamp}.csv"
            
            filepath = self.output_dir / "signals" / filename
            
            with open(filepath, 'w', newline='', encoding='utf-8') as csvfile:
                fieldnames = [
                    'signal_id', 'symbol', 'signal_type', 'timestamp', 
                    'entry_price', 'target_price', 'stop_loss', 'trend_score',
                    'confidence', 'risk_reward_ratio', 'time_horizon', 'reasoning',
                    'risk_level', 'position_size', 'technical_confluence',
                    'sentiment_factors', 'market_conditions', 'valid_until'
                ]
                
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                writer.writeheader()
                
                for signal in signals:
                    row = {
                        'signal_id': signal.signal_id,
                        'symbol': signal.symbol,
                        'signal_type': signal.signal_type,
                        'timestamp': signal.timestamp.isoformat(),
                        'entry_price': signal.entry_price,
                        'target_price': signal.target_price,
                        'stop_loss': signal.stop_loss,
                        'trend_score': signal.trend_score,
                        'confidence': signal.confidence,
                        'risk_reward_ratio': signal.risk_reward_ratio,
                        'time_horizon': signal.time_horizon,
                        'reasoning': signal.reasoning,
                        'risk_level': signal.risk_level,
                        'position_size': signal.position_size,
                        'technical_confluence': ';'.join(signal.technical_confluence or []),
                        'sentiment_factors': ';'.join(signal.sentiment_factors or []),
                        'market_conditions': signal.market_conditions,
                        'valid_until': signal.valid_until.isoformat() if signal.valid_until else ''
                    }
                    writer.writerow(row)
            
            logger.info(f"Signals CSV generated: {filepath}")
            return str(filepath)
            
        except Exception as e:
            logger.error(f"Failed to generate signals CSV: {e}")
            return ""
    
    def generate_daily_signals_csv(self, signals: List[TradingSignal]) -> str:
        """Generate daily signals summary CSV"""
        try:
            today = datetime.now().strftime("%Y%m%d")
            filename = f"daily_signals_{today}.csv"
            return self.generate_signals_csv(signals, filename)
            
        except Exception as e:
            logger.error(f"Failed to generate daily signals CSV: {e}")
            return ""
    
    def generate_performance_csv(self, performances: List[SignalPerformance],
                               filename: str = None) -> str:
        """Generate CSV file with signal performance tracking"""
        try:
            if filename is None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"signal_performance_{timestamp}.csv"
            
            filepath = self.output_dir / "performance" / filename
            
            with open(filepath, 'w', newline='', encoding='utf-8') as csvfile:
                fieldnames = [
                    'signal_id', 'symbol', 'signal_type', 'entry_time', 'entry_price',
                    'exit_time', 'exit_price', 'outcome', 'profit_loss', 'profit_loss_pct',
                    'hold_duration', 'max_profit', 'max_loss'
                ]
                
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                writer.writeheader()
                
                for performance in performances:
                    row = {
                        'signal_id': performance.signal_id,
                        'symbol': performance.symbol,
                        'signal_type': performance.signal_type,
                        'entry_time': performance.entry_time.isoformat(),
                        'entry_price': performance.entry_price,
                        'exit_time': performance.exit_time.isoformat() if performance.exit_time else '',
                        'exit_price': performance.exit_price,
                        'outcome': performance.outcome,
                        'profit_loss': performance.profit_loss,
                        'profit_loss_pct': performance.profit_loss_pct,
                        'hold_duration': str(performance.hold_duration) if performance.hold_duration else '',
                        'max_profit': performance.max_profit,
                        'max_loss': performance.max_loss
                    }
                    writer.writerow(row)
            
            logger.info(f"Performance CSV generated: {filepath}")
            return str(filepath)
            
        except Exception as e:
            logger.error(f"Failed to generate performance CSV: {e}")
            return ""
    
    def generate_market_analysis_csv(self, analysis_data: Dict[str, Any],
                                   filename: str = None) -> str:
        """Generate CSV with market analysis data"""
        try:
            if filename is None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"market_analysis_{timestamp}.csv"
            
            filepath = self.output_dir / "analysis" / filename
            
            # Convert analysis data to DataFrame
            rows = []
            for symbol, data in analysis_data.items():
                row = {'symbol': symbol}
                row.update(data)
                rows.append(row)
            
            df = pd.DataFrame(rows)
            df.to_csv(filepath, index=False)
            
            logger.info(f"Market analysis CSV generated: {filepath}")
            return str(filepath)
            
        except Exception as e:
            logger.error(f"Failed to generate market analysis CSV: {e}")
            return ""
    
    def generate_summary_csv(self, summary_data: Dict[str, Any],
                           filename: str = None) -> str:
        """Generate summary CSV with key metrics"""
        try:
            if filename is None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"daily_summary_{timestamp}.csv"
            
            filepath = self.output_dir / filename
            
            # Flatten summary data for CSV
            rows = []
            for category, data in summary_data.items():
                if isinstance(data, dict):
                    for metric, value in data.items():
                        rows.append({
                            'category': category,
                            'metric': metric,
                            'value': value,
                            'timestamp': datetime.now().isoformat()
                        })
                else:
                    rows.append({
                        'category': category,
                        'metric': 'value',
                        'value': data,
                        'timestamp': datetime.now().isoformat()
                    })
            
            df = pd.DataFrame(rows)
            df.to_csv(filepath, index=False)
            
            logger.info(f"Summary CSV generated: {filepath}")
            return str(filepath)
            
        except Exception as e:
            logger.error(f"Failed to generate summary CSV: {e}")
            return ""

class JSONReportGenerator:
    """Generates JSON reports for detailed analysis"""
    
    def __init__(self):
        self.output_dir = Path(config.system.output_dir)
        self.output_dir.mkdir(exist_ok=True)
        logger.info("JSON report generator initialized")
    
    def generate_comprehensive_report(self, data: Dict[str, Any],
                                    filename: str = None) -> str:
        """Generate comprehensive JSON report"""
        try:
            if filename is None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"comprehensive_report_{timestamp}.json"
            
            filepath = self.output_dir / filename
            
            # Add metadata
            report = {
                'metadata': {
                    'generated_at': datetime.now().isoformat(),
                    'version': '1.0.0',
                    'system': 'TrendRadar AI'
                },
                'data': data
            }
            
            if save_json(report, filepath):
                logger.info(f"Comprehensive JSON report generated: {filepath}")
                return str(filepath)
            else:
                logger.error(f"Failed to save JSON report: {filepath}")
                return ""
                
        except Exception as e:
            logger.error(f"Failed to generate comprehensive report: {e}")
            return ""
    
    def generate_signal_report(self, signals: List[TradingSignal],
                             filename: str = None) -> str:
        """Generate detailed signal report in JSON format"""
        try:
            if filename is None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"signal_report_{timestamp}.json"
            
            filepath = self.output_dir / filename
            
            # Convert signals to dictionaries
            signals_data = []
            for signal in signals:
                signal_dict = asdict(signal)
                # Convert datetime objects to strings
                signal_dict['timestamp'] = signal.timestamp.isoformat()
                if signal.valid_until:
                    signal_dict['valid_until'] = signal.valid_until.isoformat()
                signals_data.append(signal_dict)
            
            report = {
                'metadata': {
                    'generated_at': datetime.now().isoformat(),
                    'total_signals': len(signals),
                    'report_type': 'signal_analysis'
                },
                'signals': signals_data,
                'summary': {
                    'signal_types': self._count_signal_types(signals),
                    'average_confidence': np.mean([s.confidence for s in signals]) if signals else 0,
                    'symbols_tracked': list(set(s.symbol for s in signals)),
                    'date_range': {
                        'earliest': min(s.timestamp for s in signals).isoformat() if signals else None,
                        'latest': max(s.timestamp for s in signals).isoformat() if signals else None
                    }
                }
            }
            
            if save_json(report, filepath):
                logger.info(f"Signal JSON report generated: {filepath}")
                return str(filepath)
            else:
                return ""
                
        except Exception as e:
            logger.error(f"Failed to generate signal report: {e}")
            return ""
    
    def _count_signal_types(self, signals: List[TradingSignal]) -> Dict[str, int]:
        """Count signal types"""
        counts = {'BUY': 0, 'SELL': 0, 'HOLD': 0}
        for signal in signals:
            counts[signal.signal_type] = counts.get(signal.signal_type, 0) + 1
        return counts

class ConsoleOutput:
    """Real-time console output for signals and status"""
    
    def __init__(self):
        self.signals_display_lock = threading.Lock()
        self.last_display_time = {}
        self.display_interval = 5  # seconds
        
        logger.info("Console output initialized")
    
    def display_signal(self, signal: TradingSignal, auto_clear: bool = True):
        """Display signal in console with formatting"""
        try:
            current_time = time.time()
            last_display = self.last_display_time.get(signal.symbol, 0)
            
            if current_time - last_display < self.display_interval:
                return  # Too recent to display again
            
            self.last_display_time[signal.symbol] = current_time
            
            with self.signals_display_lock:
                if auto_clear:
                    print("\033[H\033[J", end="")  # Clear screen
                
                # Color codes for different signal types
                colors = {
                    'BUY': '\033[92m',    # Green
                    'SELL': '\033[91m',   # Red
                    'HOLD': '\033[93m'    # Yellow
                }
                reset_color = '\033[0m'
                
                color = colors.get(signal.signal_type, '\033[0m')
                
                print("=" * 60)
                print(f"{color}TRADING SIGNAL{reset_color}")
                print("=" * 60)
                print(f"Symbol:     {signal.symbol}")
                print(f"Signal:     {color}{signal.signal_type}{reset_color}")
                print(f"Timestamp:  {signal.timestamp.strftime('%Y-%m-%d %H:%M:%S')}")
                print(f"Entry:      ${signal.entry_price:,.2f}")
                print(f"Target:     ${signal.target_price:,.2f}")
                print(f"Stop Loss:  ${signal.stop_loss:,.2f}")
                print(f"Trend:      {signal.trend_score:.3f}")
                print(f"Confidence: {signal.confidence:.3f}")
                print(f"Risk/Rew:   {signal.risk_reward_ratio:.2f}")
                print(f"Risk:       {signal.risk_level}")
                print("=" * 60)
                
                if signal.reasoning:
                    print(f"Reasoning:  {signal.reasoning[:80]}{'...' if len(signal.reasoning) > 80 else ''}")
                
                print("=" * 60)
                
        except Exception as e:
            logger.error(f"Console display failed: {e}")
    
    def display_status(self, status_data: Dict[str, Any]):
        """Display system status"""
        try:
            with self.signals_display_lock:
                print("\033[H\033[J", end="")  # Clear screen
                
                print("=" * 60)
                print("TRENDRADAR AI - SYSTEM STATUS")
                print("=" * 60)
                
                for key, value in status_data.items():
                    if isinstance(value, dict):
                        print(f"{key}:")
                        for subkey, subvalue in value.items():
                            print(f"  {subkey}: {subvalue}")
                    else:
                        print(f"{key}: {value}")
                
                print("=" * 60)
                print(f"Last Update: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
                print("=" * 60)
                
        except Exception as e:
            logger.error(f"Status display failed: {e}")
    
    def display_performance_summary(self, performance_data: Dict[str, Any]):
        """Display performance summary"""
        try:
            with self.signals_display_lock:
                print("=" * 60)
                print("PERFORMANCE SUMMARY")
                print("=" * 60)
                
                for key, value in performance_data.items():
                    if isinstance(value, list):
                        print(f"{key}: {len(value)} items")
                    elif isinstance(value, float):
                        print(f"{key}: {value:.3f}")
                    else:
                        print(f"{key}: {value}")
                
                print("=" * 60)
                
        except Exception as e:
            logger.error(f"Performance display failed: {e}")

class ReportScheduler:
    """Schedules and manages automatic report generation"""
    
    def __init__(self, csv_generator: CSVReportGenerator, 
                 json_generator: JSONReportGenerator):
        self.csv_generator = csv_generator
        self.json_generator = json_generator
        self.scheduler_running = False
        self.signals_cache = []
        self.performance_cache = []
        
        logger.info("Report scheduler initialized")
    
    def add_signal(self, signal: TradingSignal):
        """Add signal to cache for scheduled reports"""
        self.signals_cache.append(signal)
        
        # Keep only last 24 hours of signals
        cutoff_time = datetime.now() - timedelta(hours=24)
        self.signals_cache = [s for s in self.signals_cache if s.timestamp > cutoff_time]
    
    def add_performance(self, performance: SignalPerformance):
        """Add performance data to cache"""
        self.performance_cache.append(performance)
    
    def schedule_reports(self):
        """Schedule automatic report generation"""
        try:
            # Daily reports at 9:00 AM
            schedule.every().day.at("09:00").do(self.generate_daily_reports)
            
            # Hourly status updates
            schedule.every().hour.do(self.generate_hourly_status)
            
            # Weekly reports on Sunday at 10:00 AM
            schedule.every().sunday.at("10:00").do(self.generate_weekly_reports)
            
            self.scheduler_running = True
            logger.info("Report scheduling started")
            
            # Run scheduler in background thread
            scheduler_thread = threading.Thread(target=self._run_scheduler, daemon=True)
            scheduler_thread.start()
            
        except Exception as e:
            logger.error(f"Failed to schedule reports: {e}")
    
    def _run_scheduler(self):
        """Run the scheduler"""
        while self.scheduler_running:
            schedule.run_pending()
            time.sleep(60)  # Check every minute
    
    def generate_daily_reports(self):
        """Generate daily reports"""
        try:
            logger.info("Generating daily reports...")
            
            # Generate CSV reports
            if self.signals_cache:
                self.csv_generator.generate_daily_signals_csv(self.signals_cache)
                self.json_generator.generate_signal_report(self.signals_cache)
            
            # Generate performance reports
            if self.performance_cache:
                self.csv_generator.generate_performance_csv(self.performance_cache)
            
            logger.info("Daily reports generated successfully")
            
        except Exception as e:
            logger.error(f"Failed to generate daily reports: {e}")
    
    def generate_hourly_status(self):
        """Generate hourly status report"""
        try:
            status_data = {
                'active_signals': len(self.signals_cache),
                'completed_performances': len(self.performance_cache),
                'last_signal': self.signals_cache[-1].signal_id if self.signals_cache else "None",
                'system_status': 'ACTIVE'
            }
            
            console = ConsoleOutput()
            console.display_status(status_data)
            
        except Exception as e:
            logger.error(f"Failed to generate hourly status: {e}")
    
    def generate_weekly_reports(self):
        """Generate weekly reports"""
        try:
            logger.info("Generating weekly reports...")
            
            # Filter last 7 days of data
            week_ago = datetime.now() - timedelta(days=7)
            week_signals = [s for s in self.signals_cache if s.timestamp > week_ago]
            week_performance = [p for p in self.performance_cache if p.entry_time > week_ago]
            
            if week_signals:
                timestamp = datetime.now().strftime("%Y%m%d")
                self.csv_generator.generate_signals_csv(week_signals, f"weekly_signals_{timestamp}.csv")
                self.json_generator.generate_signal_report(week_signals, f"weekly_report_{timestamp}.json")
            
            if week_performance:
                timestamp = datetime.now().strftime("%Y%m%d")
                self.csv_generator.generate_performance_csv(week_performance, f"weekly_performance_{timestamp}.csv")
            
            logger.info("Weekly reports generated successfully")
            
        except Exception as e:
            logger.error(f"Failed to generate weekly reports: {e}")
    
    def stop_scheduler(self):
        """Stop the scheduler"""
        self.scheduler_running = False
        schedule.clear()
        logger.info("Report scheduler stopped")

class ReportWriter:
    """Main report writer orchestrating all report generation"""
    
    def __init__(self):
        self.csv_generator = CSVReportGenerator()
        self.json_generator = JSONReportGenerator()
        self.console = ConsoleOutput()
        self.scheduler = ReportScheduler(self.csv_generator, self.json_generator)
        
        # Data caches
        self.signals_cache = []
        self.performance_cache = []
        self.analysis_cache = {}
        
        logger.info("Report writer initialized")
    
    def add_signal(self, signal: TradingSignal):
        """Add signal and update caches"""
        self.signals_cache.append(signal)
        self.scheduler.add_signal(signal)
        
        # Display in console if enabled
        if config.system.console_output:
            self.console.display_signal(signal)
    
    def add_performance(self, performance: SignalPerformance):
        """Add performance data"""
        self.performance_cache.append(performance)
        self.scheduler.add_performance(performance)
    
    def generate_all_reports(self, signals: List[TradingSignal] = None,
                           analysis_data: Dict[str, Any] = None) -> Dict[str, str]:
        """Generate all report formats"""
        if signals is None:
            signals = self.signals_cache
        
        if analysis_data is None:
            analysis_data = self.analysis_cache
        
        generated_files = {}
        
        try:
            # Generate CSV reports
            if signals:
                csv_file = self.csv_generator.generate_signals_csv(signals)
                if csv_file:
                    generated_files['signals_csv'] = csv_file
            
            # Generate JSON reports
            if signals:
                json_file = self.json_generator.generate_signal_report(signals)
                if json_file:
                    generated_files['signals_json'] = json_file
            
            # Generate analysis reports
            if analysis_data:
                analysis_csv = self.csv_generator.generate_market_analysis_csv(analysis_data)
                if analysis_csv:
                    generated_files['analysis_csv'] = analysis_csv
                
                comprehensive_json = self.json_generator.generate_comprehensive_report({
                    'signals': signals,
                    'analysis': analysis_data,
                    'performance': self.performance_cache
                })
                if comprehensive_json:
                    generated_files['comprehensive_json'] = comprehensive_json
            
            # Generate performance reports
            if self.performance_cache:
                performance_csv = self.csv_generator.generate_performance_csv(self.performance_cache)
                if performance_csv:
                    generated_files['performance_csv'] = performance_csv
            
            logger.info(f"Generated {len(generated_files)} report files")
            return generated_files
            
        except Exception as e:
            logger.error(f"Report generation failed: {e}")
            return generated_files
    
    def start_scheduled_reports(self):
        """Start scheduled report generation"""
        self.scheduler.schedule_reports()
    
    def stop_scheduled_reports(self):
        """Stop scheduled report generation"""
        self.scheduler.stop_scheduler()
    
    def get_report_summary(self) -> Dict[str, Any]:
        """Get summary of all reports and cached data"""
        return {
            'signals_count': len(self.signals_cache),
            'performance_count': len(self.performance_cache),
            'analysis_count': len(self.analysis_cache),
            'scheduled_reports': self.scheduler.scheduler_running,
            'output_directory': str(self.csv_generator.output_dir),
            'last_signals': [s.signal_id for s in self.signals_cache[-5:]],
            'last_performance': [p.signal_id for p in self.performance_cache[-5:]] if self.performance_cache else []
        }

# Global report writer instance
report_writer = None

def get_report_writer() -> ReportWriter:
    """Get or create report writer instance"""
    global report_writer
    if report_writer is None:
        report_writer = ReportWriter()
    return report_writer

# Test function
def test_reporting_system():
    """Test reporting system functionality"""
    print("Testing reporting system...")
    
    from ..signal_generation.signal_generator import TradingSignal
    from datetime import datetime
    
    # Create sample signals
    sample_signals = [
        TradingSignal(
            symbol="BTCUSDT",
            signal_type="BUY",
            timestamp=datetime.now(),
            trend_score=0.8,
            confidence=0.85,
            entry_price=50000.0,
            target_price=55000.0,
            stop_loss=48000.0,
            reasoning="Strong bullish signal with high confidence"
        ),
        TradingSignal(
            symbol="ETHUSDT",
            signal_type="SELL",
            timestamp=datetime.now(),
            trend_score=0.2,
            confidence=0.75,
            entry_price=3000.0,
            target_price=2800.0,
            stop_loss=3100.0,
            reasoning="Bearish momentum detected"
        )
    ]
    
    # Test report writer
    writer = get_report_writer()
    
    print("1. Testing signal addition...")
    for signal in sample_signals:
        writer.add_signal(signal)
    print(f"Added {len(sample_signals)} signals")
    
    print("2. Testing report generation...")
    generated_files = writer.generate_all_reports(sample_signals)
    print(f"Generated {len(generated_files)} files:")
    for file_type, filepath in generated_files.items():
        print(f"  - {file_type}: {filepath}")
    
    print("3. Testing report summary...")
    summary = writer.get_report_summary()
    print(f"Report Summary: {summary}")
    
    print("\nReporting system test completed!")

if __name__ == "__main__":
    test_reporting_system()