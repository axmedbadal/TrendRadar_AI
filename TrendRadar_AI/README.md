# 🚀 TrendRadar AI

**AI-Powered Financial Trend Prediction and Trading Signal System**

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13%2B-orange)
![License](https://img.shields.io/badge/License-MIT-green)
![Version](https://img.shields.io/badge/Version-1.0.0-red)

TrendRadar AI is a comprehensive financial trend prediction system that combines machine learning, deep learning, sentiment analysis, and technical analysis to generate trading signals for cryptocurrency and stock markets.

## ✨ Features

### 🤖 AI-Powered Predictions
- **LSTM Neural Networks** for time series prediction
- **Ensemble Learning** combining multiple ML models
- **Real-time Signal Generation** with BUY/SELL/HOLD recommendations
- **Confidence Scoring** for signal reliability assessment

### 📊 Multi-Source Data Integration
- **Binance API** for cryptocurrency data
- **Yahoo Finance** for stock market data
- **NewsAPI** for financial news sentiment
- **Social Media** (Reddit, Twitter) sentiment analysis
- **Google Trends** for market interest tracking
- **Coingecko** for additional crypto data

### 📈 Advanced Analytics
- **Technical Indicators**: RSI, MACD, EMA, Bollinger Bands, Stochastic
- **Sentiment Analysis**: VADER, TextBlob, and custom ML models
- **Feature Engineering**: 35+ engineered features for ML training
- **Risk Management**: Position sizing and stop-loss recommendations

### 📋 Comprehensive Reporting
- **CSV Reports** for signal tracking and analysis
- **JSON Reports** for detailed system outputs
- **Real-time Console** signal display
- **Performance Tracking** with historical analysis
- **Automated Scheduling** for daily/weekly reports

## 🏗️ System Architecture

```
TrendRadar AI
├── 📊 Data Collection Layer
│   ├── Market Data (Binance, Yahoo Finance, Coingecko)
│   ├── News Data (NewsAPI, Financial News)
│   └── Social Data (Reddit, Twitter, Google Trends)
│
├── 😊 Sentiment Analysis Engine
│   ├── Text Preprocessing
│   ├── Sentiment Classification
│   └── Keyword Trend Analysis
│
├── 🔧 Feature Engineering Pipeline
│   ├── Technical Indicators
│   ├── Price Action Features
│   ├── Sentiment Features
│   └── Market Features
│
├── 🤖 ML Prediction System
│   ├── LSTM Neural Network
│   ├── Traditional ML Models
│   ├── Ensemble Prediction
│   └── Trend Scoring (0-1 scale)
│
├── 📈 Signal Generation Engine
│   ├── BUY/SELL/HOLD Logic
│   ├── Risk Assessment
│   ├── Position Sizing
│   └── Signal Validation
│
├── 📋 Reporting System
│   ├── CSV Output Generation
│   ├── JSON Report Creation
│   ├── Real-time Console Display
│   └── Scheduled Reports
│
└── 🎛️ Core Orchestration
    ├── Workflow Management
    ├── Error Recovery
    ├── System Monitoring
    └── Performance Optimization
```

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Installation

1. **Clone or download the project**
```bash
# If using git
git clone <repository-url>
cd TrendRadar-AI

# Or download and extract the ZIP file
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Optional: Configure API keys**
```bash
# Copy the example environment file
cp .env.example .env

# Edit .env file with your API keys (optional)
nano .env
```

### Basic Usage

**Run system tests:**
```bash
python main.py --test
```

**Run single workflow:**
```bash
python main.py --once
```

**Start continuous monitoring:**
```bash
python main.py
```

**Show configuration:**
```bash
python main.py --config
```

## ⚙️ Configuration

### API Keys (Optional)

The system works with free alternatives even without API keys, but you can enhance functionality by adding:

```bash
# .env file
BINANCE_API_KEY=your_binance_api_key
BINANCE_SECRET_KEY=your_binance_secret_key
NEWSAPI_KEY=your_newsapi_key
ALPHA_VANTAGE_KEY=your_alpha_vantage_key
REDDIT_CLIENT_ID=your_reddit_client_id
REDDIT_CLIENT_SECRET=your_reddit_client_secret
TWITTER_BEARER_TOKEN=your_twitter_bearer_token
```

### System Settings

Edit `config.py` to customize:

- **Symbols to track**: Crypto and stock symbols
- **ML Model parameters**: LSTM settings, learning rates
- **Signal thresholds**: Buy/sell thresholds
- **Collection intervals**: Data update frequency
- **Output settings**: CSV, JSON, console display

## 📊 Usage Examples

### 1. Basic Signal Generation

```python
from TrendRadar_AI.orchestrator.orchestrator import get_orchestrator
import asyncio

async def generate_signals():
    orchestrator = get_orchestrator()
    result = await orchestrator.execute_full_workflow()
    print(f"Generated {result['signals_generated']} signals")

asyncio.run(generate_signals())
```

### 2. Custom Data Collection

```python
from TrendRadar_AI.data_collectors.data_factory import DataFactory

async def collect_data():
    factory = DataFactory()
    market_data = await factory.collect_market_data(["BTCUSDT", "ETHUSDT"])
    social_data = await factory.collect_social_data(["bitcoin", "ethereum"])
    return market_data, social_data
```

### 3. Sentiment Analysis

```python
from TrendRadar_AI.sentiment_analysis.sentiment_analyzer import sentiment_analyzer

# Analyze single text
result = sentiment_analyzer.analyze_text("Bitcoin is pumping to the moon!")
print(f"Sentiment: {result.sentiment_label} (Score: {result.sentiment_score})")

# Batch analysis
texts = ["Bullish momentum", "Market crash", "Sideways trading"]
results = sentiment_analyzer.analyze_batch(texts)
```

### 4. Feature Engineering

```python
from TrendRadar_AI.feature_engineering.feature_engineer import feature_engineer
from TrendRadar_AI.data_collectors.data_collector import MarketData
from datetime import datetime

# Create ML features
ml_features = feature_engineer.create_ml_features(
    symbol="BTCUSDT",
    current_data=MarketData("BTCUSDT", datetime.now(), 50000, 51000, 49000, 50500, 1000000, "test"),
    historical_data=historical_dataframe,
    sentiment_data=aggregated_sentiment,
    market_data=market_data_dict
)

# Convert to feature vector
feature_vector = feature_engineer.create_feature_vector(ml_features)
```

## 📈 Output Formats

### Trading Signals (CSV)

```csv
signal_id,symbol,signal_type,timestamp,entry_price,target_price,stop_loss,trend_score,confidence,risk_level
BTCUSDT_20231201_120000,BTCUSDT,BUY,2023-12-01T12:00:00,50000.0,55000.0,48000.0,0.85,0.8,MEDIUM
```

### Performance Reports (CSV)

```csv
signal_id,symbol,signal_type,entry_time,entry_price,exit_time,exit_price,outcome,profit_loss
BTCUSDT_20231201_120000,BTCUSDT,BUY,2023-12-01T12:00:00,50000.0,2023-12-01T14:30:00,52000.0,WIN,2000.0
```

### JSON Reports

```json
{
  "metadata": {
    "generated_at": "2023-12-01T12:00:00",
    "total_signals": 5,
    "report_type": "signal_analysis"
  },
  "signals": [...],
  "summary": {
    "signal_types": {"BUY": 3, "SELL": 2, "HOLD": 0},
    "average_confidence": 0.78
  }
}
```

## 🧪 Testing

Run comprehensive system tests:

```bash
python tests/test_suite.py
```

Or use the main script:

```bash
python main.py --test
```

Test categories:
- ✅ Configuration validation
- ✅ Dependency checks
- ✅ API integration tests
- ✅ Performance benchmarks
- ✅ End-to-end workflow
- ✅ Error handling

## 🏗️ Development

### Project Structure

```
TrendRadar-AI/
├── main.py                    # Main entry point
├── config.py                  # System configuration
├── requirements.txt           # Dependencies
├── .env.example              # Environment variables template
│
├── TrendRadar_AI/            # Main package
│   ├── __init__.py
│   ├── config.py             # Configuration settings
│   │
│   ├── data_collectors/      # Data collection modules
│   │   ├── data_collector.py
│   │   ├── social_collectors.py
│   │   └── data_factory.py
│   │
│   ├── sentiment_analysis/   # Sentiment analysis
│   │   ├── sentiment_analyzer.py
│   │   └── keyword_analyzer.py
│   │
│   ├── feature_engineering/  # Feature engineering
│   │   └── feature_engineer.py
│   │
│   ├── ml_models/           # Machine learning
│   │   └── trend_predictor.py
│   │
│   ├── signal_generation/   # Signal generation
│   │   └── signal_generator.py
│   │
│   ├── reporting/           # Reporting system
│   │   └── report_writer.py
│   │
│   ├── orchestrator/        # System orchestration
│   │   └── orchestrator.py
│   │
│   └── utils/              # Utilities
│       ├── logging_utils.py
│       └── common_utils.py
│
├── tests/                   # Test suite
│   └── test_suite.py
│
├── output/                  # Generated reports
│   ├── signals/
│   ├── analysis/
│   └── performance/
│
├── models/                  # Trained models
├── cache/                   # Data cache
├── data/                    # Data storage
└── logs/                    # Log files
```

### Adding New Features

1. **New Data Source**: Add to `data_collectors/`
2. **New ML Model**: Add to `ml_models/`
3. **New Indicators**: Add to `feature_engineering/`
4. **New Signal Logic**: Add to `signal_generation/`

## 🔧 Customization

### Adding New Symbols

Edit `config.py`:

```python
# Crypto symbols to track
crypto_symbols = ["BTCUSDT", "ETHUSDT", "ADAUSDT", "DOTUSDT", "LINKUSDT"]

# Stock symbols to track
stock_symbols = ["AAPL", "GOOGL", "MSFT", "AMZN", "TSLA"]
```

### Modifying Signal Thresholds

```python
# Signal thresholds
buy_threshold = 0.7      # Trend score for BUY signal
sell_threshold = 0.3     # Trend score for SELL signal
hold_threshold_range = (0.3, 0.7)  # Neutral range
```

### Custom Technical Indicators

Add to `feature_engineering/feature_engineer.py`:

```python
def custom_indicator(self, prices: np.ndarray) -> float:
    """Your custom technical indicator"""
    # Implementation here
    return indicator_value
```

## 🚨 Important Notes

### Risk Disclaimer

⚠️ **This software is for educational and research purposes only. It should not be considered as financial advice.**

- Past performance does not guarantee future results
- Always do your own research before making investment decisions
- Never invest more than you can afford to lose
- Consider consulting with a financial advisor

### System Limitations

- **Real-time data**: Data may have slight delays depending on API response times
- **Prediction accuracy**: No ML model is 100% accurate; use signals as additional data points
- **API dependencies**: System performance depends on external API availability
- **Resource usage**: Continuous operation requires adequate system resources

### Best Practices

1. **Start with paper trading** before using real money
2. **Combine signals** with your own analysis
3. **Use proper risk management** (position sizing, stop losses)
4. **Monitor system logs** for any issues
5. **Regularly update** dependencies and API keys

## 📚 API Documentation

### Core Classes

#### `WorkflowOrchestrator`
Main system orchestrator managing the complete workflow.

```python
orchestrator = WorkflowOrchestrator()
result = await orchestrator.execute_full_workflow()
```

#### `SentimentAnalyzer`
Analyzes sentiment from text data.

```python
analyzer = SentimentAnalyzer()
result = analyzer.analyze_text("Bitcoin is bullish!", method="ensemble")
```

#### `FeatureEngineer`
Creates ML features from raw data.

```python
engineer = FeatureEngineer()
features = engineer.create_ml_features(symbol, current_data, historical_data, sentiment_data)
```

#### `TrendPredictionSystem`
Generates trend predictions using ML models.

```python
predictor = TrendPredictionSystem()
prediction = predictor.predict(feature_vector, symbol="BTCUSDT")
```

#### `SignalGenerator`
Generates trading signals from predictions.

```python
generator = SignalGenerator()
signal = generator.generate_signal(prediction, current_price, symbol)
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Run the test suite
6. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🆘 Support

### Common Issues

**Q: System fails to start**
A: Check if all dependencies are installed: `pip install -r requirements.txt`

**Q: No signals generated**
A: Ensure data collection is working and check logs for errors

**Q: Poor prediction accuracy**
A: Models need training data. Consider adding more historical data

**Q: API rate limits**
A: Reduce collection frequency or add API keys for higher limits

### Getting Help

- Check the logs in `logs/` directory
- Run system tests: `python main.py --test`
- Review configuration: `python main.py --config`

## 🎯 Roadmap

### Version 1.1 (Planned)
- [ ] Web dashboard for real-time monitoring
- [ ] Mobile app notifications
- [ ] Additional ML models (XGBoost, LightGBM)
- [ ] Options and futures support
- [ ] Portfolio management features

### Version 1.2 (Future)
- [ ] Multi-timeframe analysis
- [ ] Advanced pattern recognition
- [ ] Social sentiment from more platforms
- [ ] Backtesting framework
- [ ] API for external integrations

## 📊 Performance

### System Requirements
- **CPU**: 2+ cores recommended
- **RAM**: 4GB minimum, 8GB recommended
- **Storage**: 1GB for data and models
- **Internet**: Stable connection for API calls

### Expected Performance
- **Data collection**: 30-60 seconds per cycle
- **Signal generation**: 5-15 seconds
- **Memory usage**: 200-500MB typical
- **CPU usage**: 10-30% during processing

---

**Built with ❤️ by MiniMax Agent**

*Empowering traders with AI-driven insights*