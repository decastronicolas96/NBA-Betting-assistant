# Deployment Secrets Configuration

This document explains how to configure API keys for deployment on Streamlit Cloud.

## 🔐 Streamlit Secrets Configuration

When deploying to Streamlit Cloud, you need to add your API keys as **Secrets** in the Streamlit dashboard.

### Steps to Add Secrets:

1. Go to your Streamlit Cloud app dashboard
2. Click on **Settings** (gear icon)
3. Click on **Secrets** in the left sidebar
4. Add the following keys in the secrets editor:

```toml
OPENAI_API_KEY = "sk-your-actual-openai-key-here"
NEWS_API_KEY = "your-actual-news-api-key-here"
ODDS_API_KEY = "your-actual-odds-api-key-here"
```

### Required Secret Names (exact match):

- `OPENAI_API_KEY` - Required for LLM-powered betting recommendations
- `NEWS_API_KEY` - Optional, for fetching team news articles
- `ODDS_API_KEY` - Optional, for fetching betting odds

### Priority Order:

The app checks for keys in this order:
1. **Streamlit Secrets** (for deployed apps) - Highest priority
2. **Environment Variables** (for local development with `.env` file)
3. **None** - App will show warnings but may still work with limited features

## 📝 Local Development

For local development, create a `.env` file (copy from `env.example`):

```bash
cp env.example .env
```

Then edit `.env` and add your keys:
```
OPENAI_API_KEY=your-key-here
NEWS_API_KEY=your-key-here
ODDS_API_KEY=your-key-here
```

**Important:** The `.env` file is already in `.gitignore` and will NOT be committed to GitHub.

## ✅ Security Checklist

Before pushing to GitHub, ensure:

- [x] No hardcoded API keys in `app.py` ✅ (already removed)
- [x] `.env` file is in `.gitignore` ✅ (already configured)
- [x] `env.example` only contains placeholder values ✅ (already updated)
- [ ] Add real keys to Streamlit Secrets before deploying
- [ ] Never commit actual API keys to the repository

## 🔗 API Key Sources

- **OpenAI API Key**: https://platform.openai.com/api-keys
- **News API Key**: https://newsapi.org/
- **Odds API Key**: https://the-odds-api.com/
