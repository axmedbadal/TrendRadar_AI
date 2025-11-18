"""
Logging configuration and utility functions for TrendRadar AI
"""

import logging
import logging.handlers
import os
import sys
from datetime import datetime
from typing import Optional
from pathlib import Path

class TrendRadarLogger:
    """Custom logger class for TrendRadar AI"""
    
    def __init__(self, name: str = "TrendRadar", log_level: str = "INFO", log_dir: str = "logs"):
        self.name = name
        self.log_level = getattr(logging, log_level.upper(), logging.INFO)
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True)
        
        # Create logger
        self.logger = logging.getLogger(name)
        self.logger.setLevel(self.log_level)
        
        # Remove existing handlers
        self.logger.handlers.clear()
        
        # Create formatters
        detailed_formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s'
        )
        simple_formatter = logging.Formatter(
            '%(asctime)s - %(levelname)s - %(message)s'
        )
        
        # File handler with rotation (10MB max, 5 backup files)
        log_file = self.log_dir / f"{name.lower()}.log"
        file_handler = logging.handlers.RotatingFileHandler(
            log_file, maxBytes=10*1024*1024, backupCount=5
        )
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(detailed_formatter)
        self.logger.addHandler(file_handler)
        
        # Error file handler
        error_log_file = self.log_dir / f"{name.lower()}_error.log"
        error_handler = logging.handlers.RotatingFileHandler(
            error_log_file, maxBytes=5*1024*1024, backupCount=3
        )
        error_handler.setLevel(logging.ERROR)
        error_handler.setFormatter(detailed_formatter)
        self.logger.addHandler(error_handler)
        
        # Console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(self.log_level)
        console_handler.setFormatter(simple_formatter)
        self.logger.addHandler(console_handler)
    
    def get_logger(self) -> logging.Logger:
        """Get the configured logger instance"""
        return self.logger
    
    def log_api_call(self, api_name: str, endpoint: str, status: str, response_time: Optional[float] = None):
        """Log API calls with structured data"""
        msg = f"API Call - {api_name} - {endpoint} - Status: {status}"
        if response_time:
            msg += f" - Response time: {response_time:.2f}s"
        
        if status.startswith('2'):
            self.logger.info(msg)
        elif status.startswith('4') or status.startswith('5'):
            self.logger.error(msg)
        else:
            self.logger.warning(msg)
    
    def log_data_collection(self, source: str, data_type: str, count: int, symbols: list):
        """Log data collection events"""
        self.logger.info(f"Data Collection - Source: {source} - Type: {data_type} - "
                        f"Records: {count} - Symbols: {symbols}")
    
    def log_model_prediction(self, model_name: str, symbol: str, prediction: float, confidence: float):
        """Log ML model predictions"""
        self.logger.info(f"Model Prediction - {model_name} - {symbol} - "
                        f"Prediction: {prediction:.4f} - Confidence: {confidence:.4f}")
    
    def log_signal_generation(self, symbol: str, signal: str, confidence: float, factors: dict):
        """Log trading signal generation"""
        self.logger.info(f"Signal Generated - {symbol} - {signal} - Confidence: {confidence:.4f} - "
                        f"Factors: {factors}")
    
    def log_error_with_context(self, error: Exception, context: str, additional_info: dict = None):
        """Log errors with context information"""
        self.logger.error(f"Error in {context}: {str(error)}", exc_info=True)
        if additional_info:
            self.logger.error(f"Additional context: {additional_info}")

# Global logger instance
logger_instance = None

def setup_logging(name: str = "TrendRadar", log_level: str = "INFO", log_dir: str = "logs") -> logging.Logger:
    """Setup logging for the application"""
    global logger_instance
    logger_instance = TrendRadarLogger(name, log_level, log_dir)
    return logger_instance.get_logger()

def get_logger(name: Optional[str] = None) -> logging.Logger:
    """Get the configured logger instance"""
    if logger_instance is None:
        setup_logging()
    return logging.getLogger(name or "TrendRadar")

def log_function_call(func):
    """Decorator to log function calls"""
    def wrapper(*args, **kwargs):
        logger = get_logger()
        logger.debug(f"Calling function: {func.__name__} with args: {args}, kwargs: {kwargs}")
        try:
            result = func(*args, **kwargs)
            logger.debug(f"Function {func.__name__} completed successfully")
            return result
        except Exception as e:
            logger.error(f"Function {func.__name__} failed: {str(e)}", exc_info=True)
            raise
    return wrapper

def log_performance(func):
    """Decorator to log function performance"""
    def wrapper(*args, **kwargs):
        import time
        start_time = time.time()
        logger = get_logger()
        
        try:
            result = func(*args, **kwargs)
            end_time = time.time()
            execution_time = end_time - start_time
            logger.info(f"Function {func.__name__} executed in {execution_time:.2f} seconds")
            return result
        except Exception as e:
            end_time = time.time()
            execution_time = end_time - start_time
            logger.error(f"Function {func.__name__} failed after {execution_time:.2f}s: {str(e)}", exc_info=True)
            raise
    return wrapper

# Utility functions for common logging patterns
def log_api_error(api_name: str, error: Exception, endpoint: str = ""):
    """Log API-related errors"""
    logger = get_logger()
    logger.error(f"API Error - {api_name} - Endpoint: {endpoint} - Error: {str(error)}", exc_info=True)

def log_data_quality_issue(source: str, issue: str, details: dict):
    """Log data quality issues"""
    logger = get_logger()
    logger.warning(f"Data Quality Issue - Source: {source} - Issue: {issue} - Details: {details}")

def log_ml_model_status(model_name: str, status: str, metrics: dict = None):
    """Log ML model status updates"""
    logger = get_logger()
    msg = f"Model Status - {model_name} - Status: {status}"
    if metrics:
        msg += f" - Metrics: {metrics}"
    logger.info(msg)

def create_timestamp() -> str:
    """Create a timestamp string for logging"""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def safe_log_json(data: dict, logger: logging.Logger, level: int = logging.INFO):
    """Safely log JSON data (handle serialization issues)"""
    try:
        import json
        json_str = json.dumps(data, default=str, indent=2)
        logger.log(level, f"JSON Data: {json_str}")
    except (TypeError, ValueError) as e:
        logger.warning(f"Could not serialize data for logging: {e}")
        logger.log(level, f"Data (raw): {str(data)}")

# Initialize logging on import
if __name__ == "__main__":
    # Test logging setup
    logger = setup_logging()
    logger.info("Logging system initialized")
    logger.debug("This is a debug message")
    logger.warning("This is a warning message")
    logger.error("This is an error message")