"""
TrendRadar AI - Main Package
Financial trend prediction and signal generation system
"""

__version__ = "1.0.0"
__author__ = "MiniMax Agent"
__description__ = "AI-powered financial trend prediction and trading signal system"

from .config import config
from .utils.logging_utils import setup_logging, get_logger
from .utils.common_utils import cache, initialize_directories

# Initialize the system
initialize_directories()
logger = setup_logging()
logger.info(f"TrendRadar AI v{__version__} initialized")

# Package metadata
__all__ = [
    "config",
    "setup_logging", 
    "get_logger",
    "cache",
    "initialize_directories"
]