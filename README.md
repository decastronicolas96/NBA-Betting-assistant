# 🏀 NBA Betting Agent

An AI-powered NBA betting assistant that provides comprehensive betting analysis, arbitrage opportunities, and data-driven recommendations for NBA games.

## 📋 Table of Contents

- [Features](#features)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [Key Features Explained](#key-features-explained)
- [Architecture](#architecture)
- [Testing](#testing)
- [Project Structure](#project-structure)

## ✨ Features

### Core Functionality

1. **Game Selection & Navigation**
   - Browse upcoming NBA games organized by date
   - Click on any match to view detailed analysis
   - Intuitive navigation with "Back to Games" button and breadcrumbs
   - Preserves selected date and filters when navigating

2. **AI-Powered Betting Recommendations**
   - LLM-generated betting advice based on:
     - Recent team/player performance
     - Head-to-head matchups
     - Standings and season context
     - News articles and team updates
     - Wikipedia team/player context
   - Always specifies which sportsbooks/platforms to use
   - Includes confidence levels and profit potential

3. **Arbitrage Detection** 🟢
   - Automatic detection of arbitrage opportunities across:
     - Moneyline markets
     - Point spread markets (same line)
     - Totals markets (same line)
   - Shows guaranteed profit amounts
   - Provides stake sizing recommendations
   - Highlights which sportsbooks to use for each bet

4. **Odds Analysis**
   - Best price highlighting across all sportsbooks
   - Implied probability calculations
   - Market disagreement indicators
   - Comprehensive odds tables with visual highlights

5. **Value & Edge Analysis**
   - Model probability vs. implied probability comparison
   - Edge calculation (percentage points)
   - Value badges for opportunities with edge > threshold
   - Best odds identification per outcome

6. **Confidence Breakdown**
   - **Model Strength**: LLM-derived confidence based on stats, form, and matchup
   - **Market Agreement**: Computed from odds dispersion across sportsbooks
   - **Perceived News Risk**: LLM analysis of news volatility and uncertainty
   - Each metric includes help tooltips explaining how to use it

7. **News Integration**
   - Fetches recent news articles for teams
   - Analyzes news for betting-relevant information
   - Identifies volatility and risk factors

8. **NBA Statistics**
   - Recent game logs for teams
   - League standings
   - Player and team statistics
   - Historical matchup data

9. **AI Guardrails & Security** 🛡️
   - **Input Sanitization**: Protects against prompt injection and malicious control characters
   - **Resource Management**: Strict token limits, context window management, and request timeouts
   - **Reliability**: Exponential backoff retry logic for transient LLM API failures
   - **Graceful Degradation**: Safe JSON parsing and fallback defaults to prevent crashes

## 🚀 Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup Steps

1. **Clone or navigate to the project directory:**
   ```bash
   cd Project/nba_qa_app
   ```

2. **Create a virtual environment (recommended):**
   ```bash
   python -m venv venv
   ```

3. **Activate the virtual environment:**
   - **Windows (PowerShell):**
     ```powershell
     .\venv\Scripts\Activate.ps1
     ```
   - **Windows (Command Prompt):**
     ```cmd
     venv\Scripts\activate.bat
     ```
   - **macOS/Linux:**
     ```bash
     source venv/bin/activate
     ```

4. **Install dependencies:**
   ```bash
   pip install streamlit pandas numpy requests wikipedia-api nba-api openai python-dotenv
   ```

5. **Set up environment variables:**
   - Copy `env.example` to `.env`:
     ```bash
     cp env.example .env
     ```
   - Edit `.env` and add your API keys:
     ```
     OPENAI_API_KEY=your-openai-api-key-here
     NEWS_API_KEY=your-news-api-key-here (optional)
     ODDS_API_KEY=your-odds-api-key-here (optional)
     ```

## ⚙️ Configuration

### Required API Keys

- **OPENAI_API_KEY**: Required for LLM-powered betting recommendations
  - Get your key from: https://platform.openai.com/api-keys

### Optional API Keys

- **NEWS_API_KEY**: For fetching team news articles
  - Get your key from: https://newsapi.org/
  - Default: Uses a shared key (may have rate limits)

- **ODDS_API_KEY**: For fetching betting odds
  - Get your key from: https://the-odds-api.com/
  - Default: Uses a shared key (may have rate limits)

**Note**: The app includes default API keys for NEWS_API and ODDS_API, but these may have rate limits. For production use, get your own keys.

## 📖 Usage

### Starting the Application

**Option 1: Using the provided scripts**
- **Windows (PowerShell):**
  ```powershell
   .\run_app.ps1
   ```
- **Windows (Batch):**
  ```cmd
   run_app.bat
   ```

**Option 2: Manual start**
```bash
streamlit run app.py
```

The app will open in your default web browser at `http://localhost:8501`

### Using the Application

1. **Browse Games**: View upcoming NBA games organized by date
2. **Select a Match**: Click on any game card to view detailed analysis
3. **Review Analysis**:
   - **AI Answer**: Betting recommendations with specific sportsbooks
   - **Confidence Breakdown**: Three metrics with explanations
   - **Odds Tables**: Best prices highlighted, arbitrage opportunities shown
   - **Value & Edge**: Model probabilities vs. implied probabilities
4. **Navigate Back**: Use the "← Back to Games" button to return to the games list

### Sidebar Settings

- **Show LLM routing decisions**: Display which data sources the LLM uses
- **Use LLM to write final answer**: Enable/disable AI-generated recommendations
- **Enable LLM probability & confidence analysis**: Enable advanced probability analysis
- **Show calculations**: Display implied probabilities and dispersion metrics
- **Edge threshold**: Minimum edge percentage to show value badge (default: 2.0%)
- **Bankroll for arb sizing**: Bankroll amount for arbitrage stake calculations (default: $100)

## 🔍 Key Features Explained

### Arbitrage Opportunities

When arbitrage is detected, the AI answer will:
- **Prioritize the arbitrage opportunity** as the primary recommendation
- **Specify exact sportsbooks** to use for each bet
- **Show guaranteed profit** (e.g., "Guaranteed profit of $1.20 on a $100 bet")
- **Provide stake sizing** (how much to bet on each outcome)

Example arbitrage recommendation:
> 🟢 **ARBITRAGE OPPORTUNITY**: Bet $52.50 on Lakers at FanDuel (odds: -110) and $47.50 on Celtics at DraftKings (odds: +105). Guaranteed profit of $1.20 regardless of outcome.

### Confidence Breakdown

- **Model Strength (0-100)**: How reliable the prediction is based on available data
  - Higher = more consistent evidence, more reliable predictions
- **Market Agreement (0-100)**: How aligned sportsbooks are on the odds
  - High agreement = market efficiency, strong consensus
  - Low agreement = potential value opportunities or uncertainty
- **Perceived News Risk (0-100)**: Volatility from recent news
  - Higher = more risk/uncertainty, predictions may be less reliable
  - Consider reducing position size when risk is high

### Best Price Highlighting

- Odds tables automatically highlight the best price for each outcome
- Shows which sportsbook offers the best odds
- Summary line above each table shows best prices

### Market Disagreement Indicator

- **Books aligned**: Low disagreement (< 1.5% range)
- **Moderate disagreement**: 1.5% - 3.5% range
- **High disagreement**: > 3.5% range (may indicate value opportunities)

## 🏗️ Architecture

### Main Components

1. **Data Sources**:
   - NBA API: Statistics, standings, game logs
   - Wikipedia API: Team/player context and history
   - News API: Recent team news and updates
   - Odds API: Betting odds from multiple sportsbooks

2. **Core Functions**:
   - `parse_odds()`: Normalizes odds data from multiple sportsbooks
   - `detect_arbitrage_enhanced()`: Detects arbitrage opportunities
   - `compute_market_dispersion()`: Calculates odds dispersion metrics
   - `select_best_odds()`: Identifies best prices across books
   - `llm_augment_answer()`: Generates AI betting recommendations
   - `_llm_model_probability_cached()`: Generates model probabilities and confidence breakdown
   - `safe_llm_call()` & `sanitize_user_input()`: Security wrappers for handling LLM interactions

3. **UI Components**:
   - Games list view: Browse upcoming matches
   - Match analysis view: Detailed betting analysis
   - Odds tables: Interactive tables with best price highlighting
   - Confidence breakdown: Visual metrics with explanations

### Data Flow

1. User selects a game → Event ID stored in session state
2. Fetch odds, news, and NBA stats for the selected game
3. Parse and normalize odds data
4. Detect arbitrage opportunities
5. Compute market dispersion and best odds
6. Generate LLM recommendations with arbitrage info
7. Display comprehensive analysis

## 🧪 Testing

Run unit tests for mathematical functions:

```bash
python test_quick_wins.py
```

Tests cover:
- American odds to implied probability conversion
- Implied probability to American odds conversion
- Dispersion metrics calculation
- Best odds selection
- Arbitrage detection logic

## 📁 Project Structure

```
nba_qa_app/
├── app.py                    # Main application file
├── test_quick_wins.py       # Unit tests for betting functions
├── env.example              # Environment variables template
├── .gitignore              # Git ignore rules
├── README.md               # This file
├── run_app.ps1             # PowerShell script to run app
├── run_app.bat             # Batch script to run app
└── venv/                   # Virtual environment (not in git)
```

## 🔒 Security Notes

- **Never commit `.env` file** to version control
- API keys are stored in environment variables
- Default API keys in code are for development only
- Use your own API keys for production
- All user inputs are sanitized to prevent prompt injection and handle API failures gracefully

## ⚠️ Responsible Gambling

This tool provides **informational betting advice only**. 

- Never bet more than you can afford to lose
- Gambling should be for entertainment purposes
- The app does not guarantee any outcomes
- Always gamble responsibly

## 🐛 Troubleshooting

### Common Issues

1. **"OpenAI not available" warning**
   - Install OpenAI: `pip install openai`
   - Check your `OPENAI_API_KEY` in `.env`

2. **No games showing**
   - Check your internet connection
   - Verify `ODDS_API_KEY` is valid
   - Try refreshing the page

3. **Arbitrage not detected**
   - Arbitrage opportunities are rare
   - Check multiple markets (moneyline, spread, totals)
   - Ensure odds are from different sportsbooks

4. **LLM errors**
   - Verify `OPENAI_API_KEY` is valid and has credits
   - Check API rate limits
   - Try disabling "Use LLM to write final answer" temporarily

## 📝 License

This project is for educational and informational purposes only.

## 🤝 Contributing

This is a personal project, but suggestions and improvements are welcome!

---

**Last Updated**: January 2026
**Version**: 1.0 (Complete with Quick Wins 1-5)
