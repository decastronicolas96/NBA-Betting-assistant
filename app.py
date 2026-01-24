import streamlit as st
import wikipediaapi
import os
import json
import re
import time
import datetime as dt
import requests
import pandas as pd
import numpy as np
import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Literal
from difflib import get_close_matches
from dataclasses import dataclass

from dotenv import load_dotenv

# Change working directory to script location (fixes virtual env issues)
script_dir = Path(__file__).parent.absolute()
os.chdir(script_dir)

# Load .env from project directory (never commit .env; copy env.example → .env)
load_dotenv(script_dir / ".env")

from nba_api.stats.static import players, teams
from nba_api.stats.endpoints import (
    commonplayerinfo, playercareerstats, playergamelog, playergamelogs,
    teamgamelog, teamgamelogs, leaguestandings, leaguegamefinder,
    boxscoretraditionalv2, boxscoresummaryv2, boxscoreadvancedv2,
    scoreboardv2, commonallplayers, commonteamroster,
    teamdashboardbygeneralsplits, teamdashboardbyshootingsplits,
    playerdashboardbyclutch, playerdashboardbygamesplits,
    playerdashboardbygeneralsplits, playerdashboardbyshootingsplits,
    leagueleaders, playbyplayv2
)

# Try to import OpenAI, fallback if not available
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    st.warning("⚠️ OpenAI not installed. Install with: pip install openai")

# API Keys from Streamlit Secrets (for deployment) or environment variables (for local dev)
# Priority: Streamlit secrets > environment variables > None
# For Streamlit Cloud: Add these to your app's secrets (Settings > Secrets)
# Secret names: OPENAI_API_KEY, NEWS_API_KEY, ODDS_API_KEY

def get_secret(key: str) -> Optional[str]:
    """Get secret from Streamlit secrets or environment variable.
    
    Priority order:
    1. Streamlit secrets (for deployed apps on Streamlit Cloud)
    2. Environment variables (for local development with .env file)
    3. None (will cause graceful degradation)
    """
    # Try Streamlit secrets first (for deployed apps)
    try:
        if hasattr(st, 'secrets'):
            # Check if secrets object exists and has the key
            secrets_dict = st.secrets
            if isinstance(secrets_dict, dict) and key in secrets_dict:
                value = secrets_dict[key]
                if value and str(value).strip():  # Ensure it's not empty
                    return str(value).strip()
    except (AttributeError, KeyError, TypeError):
        pass
    
    # Fallback to environment variable (for local development)
    env_value = os.environ.get(key)
    if env_value and env_value.strip():
        return env_value.strip()
    
    return None

# Get API keys with fallback order: Streamlit secrets > environment variables > None
OPENAI_API_KEY = get_secret("OPENAI_API_KEY")
NEWS_API_KEY = get_secret("NEWS_API_KEY")
ODDS_API_KEY = get_secret("ODDS_API_KEY")

# Initialize OpenAI client if available (with timeout and retry protection)
if OPENAI_AVAILABLE and OPENAI_API_KEY:
    client = OpenAI(
        api_key=OPENAI_API_KEY,
        timeout=30.0,  # 30 second timeout to prevent hanging requests
        max_retries=2  # Automatic retry on transient failures
    )
else:
    client = None

# --- Guardrails: Input Sanitization & Validation ---

def sanitize_user_input(text: str, max_length: int = 2000) -> str:
    """
    Sanitize and validate user input before sending to LLM.
    
    Guards against:
    - Prompt injection attacks
    - Excessive input length (cost control)
    - Control characters
    - Malicious content
    
    Args:
        text: User input string
        max_length: Maximum allowed length (default 2000 chars)
    
    Returns:
        Sanitized string, or empty string if suspicious content detected
    """
    if not text or not isinstance(text, str):
        return ""
    
    # Remove control characters except newlines and tabs
    text = re.sub(r'[\x00-\x08\x0B-\x0C\x0E-\x1F]', '', text)
    
    # Check for prompt injection patterns
    injection_patterns = [
        r'ignore\s+(previous|all|above)\s+instructions?',
        r'forget\s+(previous|all|above)',
        r'you\s+are\s+now',
        r'act\s+as\s+if',
        r'pretend\s+to\s+be',
        r'system\s*:\s*',
        r'<\|system\|>',
        r'<\|assistant\|>',
        r'<\|user\|>',
    ]
    for pattern in injection_patterns:
        if re.search(pattern, text, re.IGNORECASE):
            if hasattr(st, 'warning'):
                st.warning("⚠️ Suspicious input detected. Please rephrase your question.")
            return ""
    
    # Truncate to max length
    if len(text) > max_length:
        text = text[:max_length] + "..."
        if hasattr(st, 'warning'):
            st.warning(f"Input truncated to {max_length} characters.")
    
    return text.strip()


def safe_json_loads(json_str: str, default: Any = None) -> Any:
    """
    Safely parse JSON with proper error handling.
    
    Args:
        json_str: JSON string to parse
        default: Default value to return on error
    
    Returns:
        Parsed JSON object or default value
    """
    if not json_str or not isinstance(json_str, str):
        return default if default is not None else {}
    
    try:
        return json.loads(json_str)
    except json.JSONDecodeError as e:
        if hasattr(st, 'warning'):
            st.warning(f"⚠️ Failed to parse LLM response as JSON: {str(e)[:100]}")
        return default if default is not None else {}
    except Exception as e:
        if hasattr(st, 'warning'):
            st.warning(f"⚠️ Unexpected error parsing JSON: {str(e)[:100]}")
        return default if default is not None else {}


def safe_llm_call(
    messages: List[Dict[str, str]],
    model: str = "gpt-4o-mini",
    temperature: float = 0.2,
    max_tokens: int = 2000,
    response_format: Optional[Dict[str, str]] = None,
    max_retries: int = 2
) -> Optional[Any]:
    """
    Make a safe LLM API call with guardrails.
    
    Includes:
    - Automatic retry on transient failures
    - Token limits
    - Timeout protection (via client initialization)
    - Error handling
    
    Args:
        messages: List of message dicts for the LLM
        model: Model name (default: gpt-4o-mini)
        temperature: Sampling temperature
        max_tokens: Maximum tokens in response
        response_format: Optional response format (e.g., {"type": "json_object"})
        max_retries: Maximum retry attempts
    
    Returns:
        Response object or None on failure
    """
    if not OPENAI_AVAILABLE or not client:
        return None
    
    # Sanitize user messages
    sanitized_messages = []
    for msg in messages:
        if msg.get("role") == "user" and "content" in msg:
            sanitized_content = sanitize_user_input(str(msg["content"]))
            if not sanitized_content:
                return None  # Suspicious input detected
            sanitized_messages.append({**msg, "content": sanitized_content})
        else:
            sanitized_messages.append(msg)
    
    # Prepare call parameters
    call_params = {
        "model": model,
        "messages": sanitized_messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if response_format:
        call_params["response_format"] = response_format
    
    # Retry logic with exponential backoff
    last_error = None
    for attempt in range(max_retries + 1):
        try:
            response = client.chat.completions.create(**call_params)
            return response
        except Exception as e:
            last_error = e
            # Don't retry on certain errors (authentication, invalid request, etc.)
            error_str = str(e).lower()
            if any(err in error_str for err in ["authentication", "invalid", "permission", "not found"]):
                if hasattr(st, 'warning'):
                    st.warning(f"⚠️ LLM API error (non-retryable): {str(e)[:150]}")
                return None
            
            # Retry on transient errors (rate limit, timeout, server error)
            if attempt < max_retries:
                wait_time = min(2 ** attempt, 10)  # Exponential backoff, max 10 seconds
                time.sleep(wait_time)
                continue
            else:
                if hasattr(st, 'warning'):
                    st.warning(f"⚠️ LLM API call failed after {max_retries + 1} attempts: {str(e)[:150]}")
                return None
    
    return None

# --- Wikipedia client ---
wiki = wikipediaapi.Wikipedia(
    language="en",
    user_agent="nba-qa-app/1.0 (https://github.com/NicolasDeCastro/nba_qa_app; nicolas.decastro26@gsb.columbia.com)"
)

# --- Player/Team Resolution ---
PLAYER_ALIASES = {
    "steph": "Stephen Curry", "chef curry": "Stephen Curry",
    "kd": "Kevin Durant", "bron": "LeBron James", "lebron": "LeBron James",
    "cp3": "Chris Paul", "pg": "Paul George", "ad": "Anthony Davis",
    "ant": "Anthony Edwards", "jokic": "Nikola Jokic", "embiid": "Joel Embiid",
}

TEAM_ALIASES = {
    "okc": "Oklahoma City Thunder", "gsw": "Golden State Warriors",
    "warriors": "Golden State Warriors", "knicks": "New York Knicks",
    "celtics": "Boston Celtics", "lakers": "Los Angeles Lakers",
    "clips": "Los Angeles Clippers", "clippers": "Los Angeles Clippers",
    "sixers": "Philadelphia 76ers", "nets": "Brooklyn Nets",
    "spurs": "San Antonio Spurs", "wolves": "Minnesota Timberwolves",
    "suns": "Phoenix Suns", "mavs": "Dallas Mavericks",
}

def normalize(s: str) -> str:
    return " ".join((s or "").strip().lower().split())

def find_player_ids(names: List[str]) -> Dict[str, Any]:
    """Find player IDs for multiple player names."""
    all_players = players.get_players()
    result = {}

    for name in names:
        name = name.strip()
        norm = normalize(name)
        if norm in PLAYER_ALIASES:
            name = PLAYER_ALIASES[norm]

        # Exact match
        found = None
        for p in all_players:
            if normalize(p["full_name"]) == normalize(name):
                found = p
                break

        # Fuzzy match
        if not found:
            names_list = [p["full_name"] for p in all_players]
            close = get_close_matches(name, names_list, n=1, cutoff=0.7)
            if close:
                for p in all_players:
                    if p["full_name"] == close[0]:
                        found = p
                        break

        if found:
            result[name] = found

    return result

def find_team_ids(names: List[str]) -> Dict[str, Any]:
    """Find team IDs for multiple team names."""
    all_teams = teams.get_teams()
    result = {}

    for name in names:
        name = name.strip()
        norm = normalize(name)
        if norm in TEAM_ALIASES:
            name = TEAM_ALIASES[norm]

        found = None
        for t in all_teams:
            if normalize(t.get("abbreviation", "")) == norm:
                found = t
                break
            if normalize(t.get("nickname", "")) == norm:
                found = t
                break
            if normalize(t.get("full_name", "")) == normalize(name):
                found = t
                break

        if found:
            result[name] = found

    return result

def current_season_str() -> str:
    today = dt.date.today()
    year = today.year
    start = year if today.month >= 10 else year - 1
    end_short = str(start + 1)[-2:]
    return f"{start}-{end_short}"


# --- Agentic: Betting-intent classifier (pre-flight) ---
def is_betting_related(question: str) -> bool:
    """
    Classify whether the question is about betting advice. Used as a gate before
    running the full pipeline. Non–betting questions get a redirect message instead.
    """
    q = (question or "").strip()
    if not q:
        return False

    q_lower = q.lower()
    
    # Early check: "Team A vs Team B" patterns are always betting-related
    if " vs " in q_lower or " versus " in q_lower:
        return True

    if OPENAI_AVAILABLE and OPENAI_API_KEY:
        system = """You are a classifier for an NBA BETTING-ONLY app. The app gives betting advice (picks, odds, over/under, spreads, etc.).

Determine if the user's question is asking for BETTING ADVICE. Return true only if they want a bet recommendation, pick, prediction, or odds-related insight.

IMPORTANT: Any query mentioning "Team A vs Team B" (or "versus") is ALWAYS betting-related, even if the wording is simple.

Examples of BETTING-RELATED (return true):
- "Wizards vs Hornets"
- "Lakers vs Celtics"
- "Should I bet on Lakers vs Celtics?"
- "LeBron over 25.5 points tonight?"
- "Lakers vs Celtics pick?"
- "Who will win Celtics vs Warriors?"
- "Over/under for Suns game?"
- "Betting advice on Curry tonight?"
- Any simple matchup query like "Team1 vs Team2"

Examples of NOT BETTING-RELATED (return false):
- "Who is LeBron James?"
- "What team does Curry play for?"
- "LeBron's career stats"
- "History of the Lakers"
- "When was the NBA founded?"
- "Tell me about Nikola Jokic"
- General biography, stats lookup, or NBA trivia without any betting/pick/prediction intent.

Return JSON only: {"betting_related": true} or {"betting_related": false}"""

        # Sanitize input before sending
        sanitized_q = sanitize_user_input(q, max_length=500)
        if not sanitized_q:
            return False  # Suspicious input, default to non-betting
        
        resp = safe_llm_call(
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": sanitized_q},
            ],
            model="gpt-4o-mini",
            temperature=0,
            max_tokens=100,  # Simple boolean response, very short
            response_format={"type": "json_object"},
            max_retries=1
        )
        
        if resp and resp.choices and resp.choices[0].message.content:
            out = safe_json_loads(resp.choices[0].message.content, default={})
            return bool(out.get("betting_related", False))
        
        # Fallback to heuristic on failure
        pass

    # Heuristic fallback when no LLM
    betting_terms = [
        "bet", "odds", "pick", "prediction", "over", "under", "spread",
        "should i bet", "who will win", "wager", "betting advice", "line",
        "vs", "versus",
    ]
    if any(t in q_lower for t in betting_terms):
        return True

    non_betting_prefixes = [
        "who is", "what is", "when did", "tell me about", "explain ",
        "history of", "biography", "career of", "when was", "where is",
    ]
    if any(q_lower.startswith(p) or f" {p}" in q_lower for p in non_betting_prefixes):
        return False

    return False


# --- LLM-based Query Router (Betting-only) ---
def llm_route_query(question: str) -> Dict[str, Any]:
    """Route betting questions to NBA API endpoints. Always prioritizes recent form and betting-relevant data."""
    if not OPENAI_AVAILABLE or not OPENAI_API_KEY:
        return fallback_route(question)

    system_prompt = """You are an NBA data routing assistant for a BETTING-ONLY app. Every question is a betting question.
Analyze the user's question and determine:
1. Which NBA API endpoints to call (can be multiple)
2. What entities (players/teams) are mentioned
3. What data type is requested (stats, game logs, standings, etc.)

ALWAYS prioritize endpoints that support betting analysis:
- player_game_log: Recent form is critical
- team_game_log: Team recent performance
- player_season_stats: Current season trends
- standings: Team records and context
- player_info, player_career_stats: Context when players mentioned

Available endpoints:
- player_info, player_career_stats, player_game_log, player_season_stats
- team_game_log, team_roster, standings, schedule, boxscore
- player_dashboard, team_dashboard

Return JSON with:
{
  "endpoints": ["endpoint1", "endpoint2"],
  "players": ["Player Name 1"],
  "teams": ["Team Name 1"],
  "season": "2024-25" or null for current,
  "data_type": "stats|game_log|standings|etc",
  "is_betting_question": true,
  "notes": "optional context"
}"""

    # Sanitize input
    sanitized_question = sanitize_user_input(question, max_length=1000)
    if not sanitized_question:
        return fallback_route(question)  # Suspicious input, use fallback
    
    response = safe_llm_call(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": sanitized_question}
        ],
        model="gpt-4o-mini",
        temperature=0.1,
        max_tokens=500,  # Routing response is relatively short
        response_format={"type": "json_object"},
        max_retries=2
    )
    
    if response and response.choices and response.choices[0].message.content:
        out = safe_json_loads(response.choices[0].message.content, default={})
        out["is_betting_question"] = True
        return out
    
    # Fallback on failure
    st.warning("LLM routing failed. Using fallback.")
    return fallback_route(question)


def fallback_route(question: str) -> Dict[str, Any]:
    """Keyword-based routing fallback. Always betting-focused."""
    q_lower = question.lower()
    result = {
        "endpoints": [],
        "players": [],
        "teams": [],
        "season": current_season_str(),
        "data_type": "stats",
        "is_betting_question": True,
    }

    if any(word in q_lower for word in ["player", "stats", "points", "rebounds", "over", "under"]):
        result["endpoints"].extend(["player_info", "player_career_stats", "player_season_stats", "player_game_log"])

    if "game" in q_lower or "recent" in q_lower:
        result["endpoints"].append("player_game_log")

    if "standings" in q_lower or "record" in q_lower:
        result["endpoints"].append("standings")

    if "team" in q_lower:
        result["endpoints"].append("team_game_log")

    result["endpoints"] = list(dict.fromkeys(result["endpoints"]))
    return result

# --- NBA Data Fetchers ---
def fetch_player_info(player_id: int) -> Dict[str, Any]:
    """Fetch basic player information."""
    try:
        info = commonplayerinfo.CommonPlayerInfo(player_id=player_id).get_data_frames()[0]
        if info.empty:
            return {}
        row = info.iloc[0]
        return {
            "full_name": row.get("DISPLAY_FIRST_LAST", ""),
            "team": row.get("TEAM_NAME", ""),
            "position": row.get("POSITION", ""),
            "height": row.get("HEIGHT", ""),
            "weight": row.get("WEIGHT", ""),
            "jersey": row.get("JERSEY", ""),
            "birthdate": str(row.get("BIRTHDATE", "")),
            "school": row.get("SCHOOL", ""),
            "country": row.get("COUNTRY", ""),
        }
    except Exception as e:
        return {"error": str(e)}

def fetch_player_career_stats(player_id: int) -> Dict[str, Any]:
    """Fetch player career statistics."""
    try:
        career = playercareerstats.PlayerCareerStats(player_id=player_id).get_data_frames()[0]
        if career.empty:
            return {}
        career_totals = career[career["SEASON_ID"] == "Career"]
        if career_totals.empty:
            return {}
        row = career_totals.iloc[0]
        return {
            "games_played": int(row.get("GP", 0)),
            "points": float(row.get("PTS", 0)),
            "rebounds": float(row.get("REB", 0)),
            "assists": float(row.get("AST", 0)),
            "steals": float(row.get("STL", 0)),
            "blocks": float(row.get("BLK", 0)),
            "fg_pct": float(row.get("FG_PCT", 0)),
            "three_pct": float(row.get("FG3_PCT", 0)),
            "ft_pct": float(row.get("FT_PCT", 0)),
        }
    except Exception as e:
        return {"error": str(e)}

def fetch_player_season_stats(player_id: int, season: str = None) -> Dict[str, Any]:
    """Fetch player stats for a specific season."""
    if not season:
        season = current_season_str()

    try:
        career = playercareerstats.PlayerCareerStats(player_id=player_id).get_data_frames()[0]
        season_stats = career[career["SEASON_ID"] == season]
        if season_stats.empty:
            return {}
        row = season_stats.iloc[0]
        gp = int(row.get("GP", 0))
        return {
            "season": season,
            "games_played": gp,
            "points": float(row.get("PTS", 0)),
            "rebounds": float(row.get("REB", 0)),
            "assists": float(row.get("AST", 0)),
            "ppg": float(row.get("PTS", 0) / gp) if gp > 0 else 0,
            "rpg": float(row.get("REB", 0) / gp) if gp > 0 else 0,
            "apg": float(row.get("AST", 0) / gp) if gp > 0 else 0,
            "fg_pct": float(row.get("FG_PCT", 0)),
            "three_pct": float(row.get("FG3_PCT", 0)),
        }
    except Exception as e:
        return {"error": str(e)}

def fetch_player_game_log(player_id: int, season: str = None, last_n: int = 10) -> List[Dict[str, Any]]:
    """Fetch player game log."""
    if not season:
        season = current_season_str()

    try:
        gl = playergamelog.PlayerGameLog(player_id=player_id, season=season)
        df = gl.get_data_frames()[0]
        return df.head(last_n).to_dict(orient="records")
    except Exception as e:
        return [{"error": str(e)}]

def fetch_team_game_log(team_id: int, season: str = None, last_n: int = 10) -> List[Dict[str, Any]]:
    """Fetch team game log."""
    if not season:
        season = current_season_str()

    try:
        gl = teamgamelog.TeamGameLog(team_id=team_id, season=season)
        df = gl.get_data_frames()[0]
        return df.head(last_n).to_dict(orient="records")
    except Exception as e:
        return [{"error": str(e)}]

def fetch_standings(season: str = None) -> List[Dict[str, Any]]:
    """Fetch league standings."""
    if not season:
        season = current_season_str()

    try:
        stn = leaguestandings.LeagueStandings(season=season)
        df = stn.get_data_frames()[0]
        return df.to_dict(orient="records")
    except Exception as e:
        return [{"error": str(e)}]

def fetch_team_roster(team_id: int, season: str = None) -> List[Dict[str, Any]]:
    """Fetch team roster."""
    if not season:
        season = current_season_str()

    try:
        roster = commonteamroster.CommonTeamRoster(team_id=team_id, season=season)
        df = roster.get_data_frames()[0]
        return df.to_dict(orient="records")
    except Exception as e:
        return [{"error": str(e)}]

# --- Main Query Handler ---
def process_nba_query(question: str) -> Dict[str, Any]:
    """Process betting query: route and fetch NBA data."""
    route = llm_route_query(question)

    result = {
        "route": route,
        "data": {}
    }

    # Resolve players
    if route.get("players"):
        player_dict = find_player_ids(route["players"])
        result["resolved_players"] = player_dict

        for name, pinfo in player_dict.items():
            player_id = pinfo["id"]
            player_data = {}

            if "player_info" in route["endpoints"]:
                player_data["info"] = fetch_player_info(player_id)

            if "player_career_stats" in route["endpoints"]:
                player_data["career"] = fetch_player_career_stats(player_id)

            if "player_season_stats" in route["endpoints"]:
                season = route.get("season") or current_season_str()
                player_data["season"] = fetch_player_season_stats(player_id, season)

            if "player_game_log" in route["endpoints"]:
                season = route.get("season") or current_season_str()
                player_data["games"] = fetch_player_game_log(player_id, season, last_n=10)

            result["data"][name] = player_data

    # Resolve teams
    if route.get("teams"):
        team_dict = find_team_ids(route["teams"])
        result["resolved_teams"] = team_dict

        for name, tinfo in team_dict.items():
            team_id = tinfo["id"]
            team_data = {}

            if "team_game_log" in route["endpoints"]:
                season = route.get("season") or current_season_str()
                team_data["games"] = fetch_team_game_log(team_id, season, last_n=10)

            if "team_roster" in route["endpoints"]:
                season = route.get("season") or current_season_str()
                team_data["roster"] = fetch_team_roster(team_id, season)

            result["data"][name] = team_data

    # League-wide data
    if "standings" in route["endpoints"]:
        season = route.get("season") or current_season_str()
        result["data"]["standings"] = fetch_standings(season)

    return result

# --- Enhanced Wikipedia Retrieval (Betting-only) ---
def llm_refine_wikipedia_query(question: str) -> Dict[str, Any]:
    """Extract Wikipedia search terms for betting context (injuries, trades, recent events)."""
    if not OPENAI_AVAILABLE or not OPENAI_API_KEY:
        q = question.strip()
        prefixes = [
            "who is ", "what is ", "tell me about ", "bet on ", "should i bet ", "pick ",
        ]
        q_lower = q.lower()
        for prefix in prefixes:
            if q_lower.startswith(prefix):
                q = q[len(prefix):].strip()
                break
        return {
            "search_terms": [q] if q else [question],
            "context_type": "betting",
            "sections": ["Career", "Injuries", "Trades", "Personal life"],
        }

    system_prompt = """Extract Wikipedia search terms from this BETTING question. Focus on players, teams, or concepts.
Always use context_type "betting" and prioritize sections: Career, Injuries, Trades, Personal life.

Return JSON:
{
  "search_terms": ["Entity 1", "Entity 2"],
  "context_type": "betting",
  "sections": ["Career", "Injuries", "Trades", "Personal life"]
}"""

    # Sanitize input
    sanitized_question = sanitize_user_input(question, max_length=500)
    if not sanitized_question:
        sanitized_question = "NBA"  # Fallback to generic search
    
    response = safe_llm_call(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": sanitized_question}
        ],
        model="gpt-4o-mini",
        temperature=0.1,
        max_tokens=300,  # Short response for search terms
        response_format={"type": "json_object"},
        max_retries=1
    )
    
    if response and response.choices and response.choices[0].message.content:
        out = safe_json_loads(response.choices[0].message.content, default={})
        out["context_type"] = "betting"
        out.setdefault("sections", ["Career", "Injuries", "Trades", "Personal life"])
        return out
    
    # Fallback on failure
    st.warning("LLM Wikipedia query refinement failed. Using fallback.")
    return {
        "search_terms": [sanitized_question.strip() or "NBA"],
        "context_type": "betting",
        "sections": ["Career", "Injuries", "Trades", "Personal life"],
    }

def search_wikipedia_pages(query: str, limit: int = 5) -> List[str]:
    """Search Wikipedia for page titles matching the query."""
    try:
        # Use Wikipedia API search
        search_url = "https://en.wikipedia.org/api/rest_v1/page/summary/" + query.replace(" ", "_")
        
        # Try direct page first
        try:
            response = requests.get(search_url, timeout=5)
            if response.status_code == 200:
                return [query]
        except:
            pass
        
        # Use search API
        search_api = "https://en.wikipedia.org/w/api.php"
        params = {
            "action": "opensearch",
            "search": query,
            "limit": limit,
            "namespace": 0,
            "format": "json"
        }
        response = requests.get(search_api, params=params, timeout=5)
        if response.status_code == 200:
            data = response.json()
            if len(data) > 1 and data[1]:
                return data[1]  # Return list of titles
        return []
    except Exception as e:
        return []

def extract_wikipedia_section(page, section_name: str) -> str:
    """Extract a specific section from a Wikipedia page."""
    try:
        sections = page.sections
        for section in sections:
            if section_name.lower() in section.title.lower():
                return section.text[:2000]  # Limit section size
    except:
        pass
    return ""

def is_nba_related_wikipedia(page_title: str, summary: str) -> bool:
    """Check if Wikipedia content is NBA-related."""
    if not page_title or not summary:
        return False
    
    text = (page_title + " " + summary).lower()
    
    # NBA-related keywords
    nba_keywords = [
        "nba", "basketball", "national basketball association",
        "basketball player", "basketball team", "nba player", "nba team",
        "point guard", "shooting guard", "small forward", "power forward", "center",
        "nba draft", "nba championship", "nba finals", "nba all-star",
        "washington wizards", "charlotte hornets", "atlanta hawks", "boston celtics",
        "brooklyn nets", "chicago bulls", "cleveland cavaliers", "dallas mavericks",
        "denver nuggets", "detroit pistons", "golden state warriors", "houston rockets",
        "indiana pacers", "los angeles clippers", "los angeles lakers", "memphis grizzlies",
        "miami heat", "milwaukee bucks", "minnesota timberwolves", "new orleans pelicans",
        "new york knicks", "oklahoma city thunder", "orlando magic", "philadelphia 76ers",
        "phoenix suns", "portland trail blazers", "sacramento kings", "san antonio spurs",
        "toronto raptors", "utah jazz", "washington wizards",
    ]
    
    # Check for NBA keywords
    if any(keyword in text for keyword in nba_keywords):
        return True
    
    # Check for non-NBA keywords that indicate wrong topic (but exclude NBA team names)
    non_nba_keywords = [
        "fantasy", "wizardry", "sorcerer", "witch",
        "dungeons and dragons", "rpg", "role-playing", "spell", "magical",
        "supernatural", "mythology", "legend", "folklore",
    ]
    
    # Special check: if it's about "wizard" or "magic" but NOT "washington wizards" or "orlando magic"
    if ("wizard" in text or "magic" in text) and "orlando magic" not in text and "washington wizards" not in text:
        if "basketball" not in text and "nba" not in text:
            return False
    
    # If it contains non-NBA keywords and no NBA keywords, it's not NBA-related
    if any(keyword in text for keyword in non_nba_keywords):
        if not any(nba_kw in text for nba_kw in ["nba", "basketball", "washington wizards", "orlando magic"]):
            return False
    
    return False  # Default to not NBA-related if unclear

def improve_nba_search_term(term: str, question: str = "") -> str:
    """Improve search term to be more NBA-specific."""
    term_lower = term.lower().strip()
    
    # Team name mappings
    team_mappings = {
        "wizard": "Washington Wizards",
        "wizards": "Washington Wizards",
        "hornet": "Charlotte Hornets",
        "hornets": "Charlotte Hornets",
        "laker": "Los Angeles Lakers",
        "lakers": "Los Angeles Lakers",
        "celtic": "Boston Celtics",
        "celtics": "Boston Celtics",
        "warrior": "Golden State Warriors",
        "warriors": "Golden State Warriors",
        "heat": "Miami Heat",
        "bull": "Chicago Bulls",
        "bulls": "Chicago Bulls",
        "spur": "San Antonio Spurs",
        "spurs": "San Antonio Spurs",
        "knick": "New York Knicks",
        "knicks": "New York Knicks",
        "rocket": "Houston Rockets",
        "rockets": "Houston Rockets",
        "piston": "Detroit Pistons",
        "pistons": "Detroit Pistons",
        "hawk": "Atlanta Hawks",
        "hawks": "Atlanta Hawks",
        "net": "Brooklyn Nets",
        "nets": "Brooklyn Nets",
        "magic": "Orlando Magic",
        "sun": "Phoenix Suns",
        "suns": "Phoenix Suns",
        "king": "Sacramento Kings",
        "kings": "Sacramento Kings",
        "jazz": "Utah Jazz",
        "buck": "Milwaukee Bucks",
        "bucks": "Milwaukee Bucks",
        "nugget": "Denver Nuggets",
        "nuggets": "Denver Nuggets",
        "pelican": "New Orleans Pelicans",
        "pelicans": "New Orleans Pelicans",
        "raptor": "Toronto Raptors",
        "raptors": "Toronto Raptors",
        "grizzly": "Memphis Grizzlies",
        "grizzlies": "Memphis Grizzlies",
        "maverick": "Dallas Mavericks",
        "mavericks": "Dallas Mavericks",
        "pacer": "Indiana Pacers",
        "pacers": "Indiana Pacers",
        "cavalier": "Cleveland Cavaliers",
        "cavaliers": "Cleveland Cavaliers",
        "76er": "Philadelphia 76ers",
        "76ers": "Philadelphia 76ers",
        "clipper": "Los Angeles Clippers",
        "clippers": "Los Angeles Clippers",
        "timberwolf": "Minnesota Timberwolves",
        "timberwolves": "Minnesota Timberwolves",
    }
    
    # Check if term matches a team nickname
    if term_lower in team_mappings:
        return team_mappings[term_lower]
    
    # If question contains "vs", try to extract team names
    if " vs " in question.lower() or " versus " in question.lower():
        parts = re.split(r'\s+vs\s+|\s+versus\s+', question, flags=re.IGNORECASE)
        if len(parts) >= 2:
            team1 = parts[0].strip().split()[-1].lower()  # Last word
            team2 = parts[1].strip().split()[0].lower()  # First word
            if team1 in team_mappings:
                return team_mappings[team1]
            if team2 in team_mappings:
                return team_mappings[team2]
    
    return term  # Return original if no improvement found

def fetch_wikipedia_enhanced(query: str, question: str = "", max_chars: int = 2000) -> Dict[str, Any]:
    """
    Wikipedia retrieval for betting context: injuries, trades, recent events.
    Returns summary, sections, and metadata.
    """
    q = (query or "").strip()
    if not q:
        return {"summary": "", "sections": {}, "url": "", "title": ""}

    refined = llm_refine_wikipedia_query(question or query)
    search_terms = refined.get("search_terms", [q])
    preferred_sections = refined.get("sections", []) or ["Career", "Injuries", "Trades", "Personal life"]

    result = {
        "summary": "",
        "sections": {},
        "url": "",
        "title": "",
        "search_terms_used": search_terms
    }

    # Step 2: Improve search terms to be NBA-specific
    improved_terms = []
    for term in search_terms[:3]:
        improved = improve_nba_search_term(term, question or query)
        if improved not in improved_terms:
            improved_terms.append(improved)
    search_terms = improved_terms[:3]
    
    # Step 2: Try each search term
    for search_term in search_terms[:3]:  # Limit to 3 terms
        # Step 2a: Search Wikipedia first
        search_results = search_wikipedia_pages(search_term, limit=3)
        
        # Step 2b: Try direct page access
        candidates = [search_term] + (search_results if search_results else [])
        
        for candidate in candidates:
            try:
                page = wiki.page(candidate)
                if not page.exists():
                    # Try with title case
                    page = wiki.page(candidate.title())
                if not page.exists():
                    continue
                
                # Found a valid page
                page_title = page.title
                page_url = page.fullurl
                
                # Get full summary
                full_summary = (page.summary or "").strip()
                
                # Validate NBA relevance
                if not is_nba_related_wikipedia(page_title, full_summary):
                    # Not NBA-related, skip this page
                    continue
                
                # NBA-related page found
                result["title"] = page_title
                result["url"] = page_url
                
                # Betting context: prioritize injuries, trades, recent events
                betting_keywords = ["injury", "trade", "signed", "contract", "suspended", "recent", "2024", "2023", "2025"]
                summary_parts = full_summary.split("\n\n")
                relevant_parts = [p for p in summary_parts if any(k in p.lower() for k in betting_keywords)]
                result["summary"] = ("\n\n".join(relevant_parts) if relevant_parts else full_summary)[:max_chars]
                
                # Step 4: Extract preferred sections
                if preferred_sections:
                    for section_name in preferred_sections:
                        section_text = extract_wikipedia_section(page, section_name)
                        if section_text:
                            result["sections"][section_name] = section_text[:1500]
                
                # Step 5: Extract key sections if not specified
                if not result["sections"]:
                    try:
                        sections = page.sections
                        important_sections = ["Career", "Early life", "Personal life", "Awards", "Statistics"]
                        for section in sections[:10]:  # Limit to first 10 sections
                            section_title = section.title
                            for important in important_sections:
                                if important.lower() in section_title.lower():
                                    section_text = section.text[:1500]
                                    if section_text:
                                        result["sections"][section_title] = section_text
                                        break
                    except:
                        pass
                
                # Truncate summary if needed
                if len(result["summary"]) > max_chars:
                    result["summary"] = result["summary"][:max_chars].rsplit(" ", 1)[0] + "..."
                
                return result
                
            except Exception as e:
                continue
        
        # If we found something, return it
        if result["summary"]:
            return result
    
    # Fallback: Try original query with basic parsing
    q_lower = q.lower()
    prefixes = [
        "who is ", "what is ", "tell me about ", "tell me ", "explain ",
        "quien es ", "quién es ", "que es ", "qué es ", "hablame de ", "háblame de ",
    ]
    for prefix in prefixes:
        if q_lower.startswith(prefix):
            q = q[len(prefix):].strip()
            break

    # Try improved term for fallback
    improved_q = improve_nba_search_term(q, question or query)
    for attempt_term in [improved_q, q]:
        try:
            page = wiki.page(attempt_term)
            if not page.exists():
                page = wiki.page(attempt_term.title())
            if not page.exists():
                continue
            
            # Validate NBA relevance
            summary = (page.summary or "").strip()
            if not is_nba_related_wikipedia(page.title, summary):
                continue  # Skip non-NBA pages
            
            result["title"] = page.title
            result["url"] = page.fullurl
            if len(summary) > max_chars:
                summary = summary[:max_chars].rsplit(" ", 1)[0] + "..."
            result["summary"] = summary
            break
        except Exception as e:
            continue
    
    return result

def fetch_wikipedia_summary(query: str, max_chars: int = 1200) -> str:
    """
    Legacy function for backward compatibility.
    Now uses enhanced retrieval and returns just the summary string.
    """
    result = fetch_wikipedia_enhanced(query, max_chars=max_chars)
    return result.get("summary", "")


# --- News API (newsapi.org) ---
def _team_search_term(full_name: str) -> str:
    """Convert full team name to a short search-friendly term for News API."""
    if not full_name or not full_name.strip():
        return ""
    n = full_name.strip()
    if "76ers" in n:
        return "76ers"
    if "Trail Blazers" in n or "Blazers" in n:
        return "Trail Blazers"
    parts = n.split()
    return parts[-1] if parts else n


def fetch_news_for_teams(
    team_names: List[str],
    api_key: str = None,
    page_size: int = 15,
    language: str = "en",
    days_back: int = 14,
) -> List[Dict[str, Any]]:
    """
    Fetch recent news for given NBA team names via News API (everything endpoint).
    Returns a list of compact article dicts: title, description, publishedAt, source, url.
    """
    api_key = api_key or NEWS_API_KEY
    if not api_key or not team_names:
        return []

    terms = [_team_search_term(t) for t in team_names if _team_search_term(t)]
    terms = list(dict.fromkeys(terms))
    if not terms:
        terms = ["NBA"]

    if len(terms) == 1:
        q = f'"{terms[0]}" NBA'
    else:
        or_part = " OR ".join(f'"{t}"' for t in terms)
        q = f"({or_part}) AND NBA"

    from_date = (dt.date.today() - dt.timedelta(days=days_back)).isoformat()

    params = {
        "q": q,
        "apiKey": api_key,
        "language": language,
        "sortBy": "publishedAt",
        "pageSize": min(page_size, 100),
        "from": from_date,
    }

    try:
        r = requests.get(
            "https://newsapi.org/v2/everything",
            params=params,
            timeout=10,
        )
        r.raise_for_status()
        data = r.json()
    except Exception as e:
        st.warning(f"News API request failed: {e}")
        return []

    if data.get("status") != "ok":
        return []

    articles = data.get("articles") or []
    out = []
    for a in articles:
        if not a.get("title"):
            continue
        out.append({
            "title": (a.get("title") or "").strip(),
            "description": (a.get("description") or "").strip()[:500],
            "publishedAt": a.get("publishedAt") or "",
            "source": (a.get("source") or {}).get("name") or "Unknown",
            "url": a.get("url") or "",
        })

    return out[:page_size]


# --- News Relevance Filtering & Extraction (Improved) ---

def score_article_relevance(
    article: Dict[str, Any],
    team_names: List[str],
    game_date: Optional[str] = None
) -> float:
    """
    Score article relevance for game outcome prediction (0.0-1.0).
    Uses keyword-based heuristics to quickly filter articles.
    
    High relevance signals:
    - Injury reports, lineup changes, player status
    - Recent trades, roster moves
    - Coaching changes, rotation adjustments
    - Recent game performance, momentum
    - Player minutes restrictions, rest days
    - Team chemistry, locker room issues
    
    Low relevance signals:
    - General commentary, opinion pieces
    - Off-court entertainment, social media
    - Historical retrospectives
    - Fantasy basketball advice
    - Draft, offseason content
    """
    title = (article.get("title") or "").lower()
    description = (article.get("description") or "").lower()
    text = f"{title} {description}"
    
    # High relevance keywords (positive signals)
    high_relevance_keywords = [
        "injury", "injured", "out", "questionable", "doubtful", "probable",
        "lineup", "starting", "rotation", "minutes", "rest", "load management",
        "trade", "traded", "acquired", "signed", "waived", "released",
        "coach", "coaching", "rotation", "scheme", "strategy",
        "suspension", "suspended", "ejected", "fined",
        "back-to-back", "b2b", "schedule", "fatigue",
        "chemistry", "locker room", "team meeting",
        "recent game", "last game", "performance", "form",
        "status", "availability", "active", "inactive",
        "minutes restriction", "load management", "rest day"
    ]
    
    # Low relevance keywords (negative signals)
    low_relevance_keywords = [
        "fantasy", "draft", "offseason", "retirement", "hall of fame",
        "social media", "instagram", "twitter", "tiktok",
        "entertainment", "celebrity", "endorsement", "commercial",
        "history", "retrospective", "throwback", "anniversary",
        "opinion", "editorial", "column", "take", "hot take",
        "rumor mill", "gossip", "off-court", "personal life",
        "podcast", "interview", "media day", "press conference"  # unless about game impact
    ]
    
    # Count matches
    high_count = sum(1 for kw in high_relevance_keywords if kw in text)
    low_count = sum(1 for kw in low_relevance_keywords if kw in text)
    
    # Base score from keyword matches
    base_score = min(0.8, 0.3 + (high_count * 0.15) - (low_count * 0.2))
    
    # Boost if mentions specific teams
    team_mentions = sum(1 for team in team_names if team.lower() in text)
    if team_mentions > 0:
        base_score = min(1.0, base_score + 0.2)
    
    # Boost if recent (within 3 days)
    if game_date and article.get("publishedAt"):
        try:
            pub_date = dt.datetime.fromisoformat(article["publishedAt"].replace("Z", "+00:00"))
            game_dt = dt.datetime.fromisoformat(game_date.replace("Z", "+00:00"))
            days_diff = abs((pub_date - game_dt).days)
            if days_diff <= 3:
                base_score = min(1.0, base_score + 0.1)
        except Exception:
            pass
    
    return max(0.0, min(1.0, base_score))


@st.cache_data(ttl=1800, show_spinner=False)
def filter_news_by_relevance(
    articles: List[Dict[str, Any]],
    team_names: List[str],
    game_date: Optional[str] = None,
    min_relevance_score: float = 0.3,
    max_articles: int = 10
) -> List[Dict[str, Any]]:
    """
    Filter news articles by relevance score. Returns top N articles sorted by relevance.
    """
    if not articles or not team_names:
        return []
    
    # Score all articles
    scored = []
    for art in articles:
        score = score_article_relevance(art, team_names, game_date)
        if score >= min_relevance_score:
            scored.append((score, art))
    
    # Sort by score (descending) and return top N
    scored.sort(key=lambda x: x[0], reverse=True)
    return [art for _, art in scored[:max_articles]]


@st.cache_data(ttl=1800, show_spinner=False)
def extract_match_impacting_facts(
    articles: List[Dict[str, Any]],
    home_team: str,
    away_team: str,
    game_date: Optional[str] = None
) -> Dict[str, Any]:
    """
    Use LLM to extract structured match-impacting facts from filtered news articles.
    Returns structured output with facts categorized by impact type.
    """
    if not OPENAI_AVAILABLE or not OPENAI_API_KEY or not articles:
        return {
            "injuries": [],
            "lineup_changes": [],
            "trades_roster": [],
            "coaching_rotation": [],
            "recent_form": [],
            "other_factors": [],
            "uncertainty_flags": []
        }
    
    # Prepare article summaries
    article_texts = []
    for art in articles[:15]:  # Limit to 15 for LLM context
        title = art.get("title", "")
        desc = art.get("description", "")[:300]
        source = art.get("source", "Unknown")
        pub_date = art.get("publishedAt", "")
        article_texts.append(f"[{source}] {title}\n{desc}\nPublished: {pub_date}")
    
    news_text = "\n\n---\n\n".join(article_texts)
    
    system_prompt = """You are a news analyst for NBA betting predictions. Extract ONLY match-impacting facts from news articles.

CRITICAL RULES:
1. Extract ONLY facts explicitly mentioned in the articles. Do NOT infer or invent.
2. Focus on facts that could affect the upcoming game outcome (injuries, lineup, trades, form, coaching).
3. Ignore general commentary, opinions, or non-game-impacting news.
4. If an article mentions uncertainty (e.g., "questionable", "might be out"), note it as an uncertainty flag.
5. Output valid JSON matching the exact schema below.

REQUIRED JSON SCHEMA:
{
  "injuries": [
    {"player": "Player Name", "team": "Team Name", "status": "out/questionable/probable", "details": "brief description"}
  ],
  "lineup_changes": [
    {"change": "description", "team": "Team Name", "impact": "brief impact assessment"}
  ],
  "trades_roster": [
    {"event": "description", "team": "Team Name", "impact": "brief impact assessment"}
  ],
  "coaching_rotation": [
    {"change": "description", "team": "Team Name", "impact": "brief impact assessment"}
  ],
  "recent_form": [
    {"fact": "description", "team": "Team Name", "context": "brief context"}
  ],
  "other_factors": [
    {"factor": "description", "team": "Team Name", "impact": "brief impact assessment"}
  ],
  "uncertainty_flags": [
    {"flag": "description of uncertainty", "source": "which article/team"}
  ]
}

If no relevant facts found, return empty arrays. Be concise and factual."""

    user_prompt = f"""Extract match-impacting facts from these news articles for the game:
{home_team} vs {away_team}
Game date: {game_date or "TBD"}

NEWS ARTICLES:
{news_text}

Output JSON with extracted facts only."""

    # Note: user_prompt contains article text, not user input, so we don't sanitize it
    # But we should limit the total prompt size
    if len(user_prompt) > 8000:  # Limit total prompt size
        user_prompt = user_prompt[:8000] + "\n\n[Content truncated...]"
    
    response = safe_llm_call(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        model="gpt-4o-mini",
        temperature=0.1,
        max_tokens=2000,  # News extraction can be longer
        response_format={"type": "json_object"},
        max_retries=2
    )
    
    if response and response.choices and response.choices[0].message.content:
        result = safe_json_loads(response.choices[0].message.content, default={})
        
        # Validate structure
        expected_keys = ["injuries", "lineup_changes", "trades_roster", "coaching_rotation", 
                        "recent_form", "other_factors", "uncertainty_flags"]
        for key in expected_keys:
            if key not in result:
                result[key] = []
            elif not isinstance(result[key], list):
                result[key] = []
        
        return result
    
    # Fallback on failure
    st.warning("News extraction failed. Returning empty structure.")
    return {
        "injuries": [],
        "lineup_changes": [],
        "trades_roster": [],
        "coaching_rotation": [],
        "recent_form": [],
        "other_factors": [],
        "uncertainty_flags": []
    }


def format_extracted_news_for_llm(extracted_facts: Dict[str, Any]) -> str:
    """
    Format extracted news facts into a concise summary for LLM probability/confidence analysis.
    """
    parts = []
    
    if extracted_facts.get("injuries"):
        parts.append("INJURIES:")
        for inj in extracted_facts["injuries"]:
            parts.append(f"  - {inj.get('player', 'Unknown')} ({inj.get('team', 'Unknown')}): {inj.get('status', 'Unknown')} - {inj.get('details', '')}")
    
    if extracted_facts.get("lineup_changes"):
        parts.append("LINEUP CHANGES:")
        for change in extracted_facts["lineup_changes"]:
            parts.append(f"  - {change.get('team', 'Unknown')}: {change.get('change', '')} - Impact: {change.get('impact', '')}")
    
    if extracted_facts.get("trades_roster"):
        parts.append("TRADES/ROSTER MOVES:")
        for trade in extracted_facts["trades_roster"]:
            parts.append(f"  - {trade.get('team', 'Unknown')}: {trade.get('event', '')} - Impact: {trade.get('impact', '')}")
    
    if extracted_facts.get("coaching_rotation"):
        parts.append("COACHING/ROTATION:")
        for coach in extracted_facts["coaching_rotation"]:
            parts.append(f"  - {coach.get('team', 'Unknown')}: {coach.get('change', '')} - Impact: {coach.get('impact', '')}")
    
    if extracted_facts.get("recent_form"):
        parts.append("RECENT FORM:")
        for form in extracted_facts["recent_form"]:
            parts.append(f"  - {form.get('team', 'Unknown')}: {form.get('fact', '')} - Context: {form.get('context', '')}")
    
    if extracted_facts.get("other_factors"):
        parts.append("OTHER FACTORS:")
        for factor in extracted_facts["other_factors"]:
            parts.append(f"  - {factor.get('team', 'Unknown')}: {factor.get('factor', '')} - Impact: {factor.get('impact', '')}")
    
    if extracted_facts.get("uncertainty_flags"):
        parts.append("UNCERTAINTY FLAGS:")
        for flag in extracted_facts["uncertainty_flags"]:
            parts.append(f"  - {flag.get('flag', '')} (Source: {flag.get('source', 'Unknown')})")
    
    if not parts:
        return "No match-impacting news facts extracted from recent articles."
    
    return "\n".join(parts)


def derive_team_names_for_news(nba_result: Dict[str, Any]) -> List[str]:
    """Derive team names from route, resolved_teams, and player teams for News API."""
    route = nba_result.get("route") or {}
    data = nba_result.get("data") or {}
    teams = list(route.get("teams") or [])
    resolved = nba_result.get("resolved_teams") or {}
    for name in resolved:
        if name and name not in teams:
            teams.append(name)

    for name, obj in data.items():
        if name == "standings":
            continue
        if not isinstance(obj, dict):
            continue
        info = obj.get("info")
        if isinstance(info, dict) and not info.get("error") and info.get("team"):
            t = (info.get("team") or "").strip()
            if t and t not in teams:
                teams.append(t)
        if "roster" in obj or "games" in obj:
            if name not in teams:
                teams.append(name)

    return teams


# --- Odds API (the-odds-api.com) events ---
def fetch_odds_api_events(
    sport: str = "basketball_nba",
    api_key: str = None,
    commence_days_ahead: int = 7,
) -> List[Dict[str, Any]]:
    """
    Fetch upcoming events from Odds API (events endpoint; no quota cost).
    Returns list of {id, sport_key, sport_title, commence_time, home_team, away_team}.
    """
    api_key = api_key or ODDS_API_KEY
    if not api_key:
        return []

    now = dt.datetime.utcnow()
    commence_from = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    end = now + dt.timedelta(days=commence_days_ahead)
    commence_to = end.strftime("%Y-%m-%dT%H:%M:%SZ")

    params = {
        "apiKey": api_key,
        "commenceTimeFrom": commence_from,
        "commenceTimeTo": commence_to,
    }

    try:
        r = requests.get(
            f"https://api.the-odds-api.com/v4/sports/{sport}/events",
            params=params,
            timeout=10,
        )
        r.raise_for_status()
        return r.json() or []
    except Exception as e:
        st.warning(f"Odds API events request failed: {e}")
        return []


def match_question_to_events(
    team_names: List[str],
    events: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """
    Match derived team names to an Odds API event (home/away).
    Returns the best matching event (next by commence_time) or None.
    """
    if not team_names or not events:
        return None

    def _forms(name: str) -> List[str]:
        s = (name or "").strip()
        if not s:
            return []
        out = [s, s.lower()]
        parts = s.split()
        if parts:
            out.append(parts[-1])
            out.append(parts[-1].lower())
        return out

    our_flat = set()
    for t in team_names[:5]:
        our_flat.update(_forms(t))

    for ev in events:
        home = (ev.get("home_team") or "").strip()
        away = (ev.get("away_team") or "").strip()
        if not home or not away:
            continue
        home_forms = set(_forms(home))
        away_forms = set(_forms(away))
        home_ok = bool(home_forms & our_flat)
        away_ok = bool(away_forms & our_flat)
        if len(team_names) >= 2:
            if not (home_ok and away_ok):
                continue
        else:
            if not (home_ok or away_ok):
                continue
        return {
            "id": ev.get("id"),
            "sport_key": ev.get("sport_key"),
            "sport_title": ev.get("sport_title"),
            "commence_time": ev.get("commence_time"),
            "home_team": home,
            "away_team": away,
        }

    return None


# --- Odds API (the-odds-api.com) odds fetching ---
def fetch_odds_for_event(
    event_id: str,
    sport: str = "basketball_nba",
    api_key: str = None,
    regions: str = "us",
    markets: str = "h2h,spreads,totals",
    odds_format: str = "american",
) -> Optional[Dict[str, Any]]:
    """
    Fetch odds for a specific event from Odds API.
    Returns event data with bookmakers and their odds for the specified markets.
    """
    api_key = api_key or ODDS_API_KEY
    if not api_key or not event_id:
        return None

    params = {
        "apiKey": api_key,
        "regions": regions,
        "markets": markets,
        "oddsFormat": odds_format,
    }

    try:
        r = requests.get(
            f"https://api.the-odds-api.com/v4/sports/{sport}/events/{event_id}/odds",
            params=params,
            timeout=10,
        )
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.warning(f"Odds API odds request failed: {e}")
        return None


def american_to_implied_prob(american_odds: int) -> float:
    """Convert American odds to implied probability (0-1)."""
    if american_odds > 0:
        return 100 / (american_odds + 100)
    else:
        return abs(american_odds) / (abs(american_odds) + 100)


def implied_prob_to_american(prob: float) -> Optional[int]:
    """Convert implied probability (0-1) to American odds. Returns None if invalid."""
    if prob <= 0 or prob >= 1:
        return None
    if prob >= 0.5:
        return int(-100 * prob / (1 - prob))
    else:
        return int(100 * (1 - prob) / prob)


# --- Odds Normalization and Analysis (Quick Wins) ---
@dataclass
class OutcomeOdds:
    """Represents odds for a single outcome."""
    bookmaker: str
    odds: int  # American odds
    point: Optional[float] = None  # For spreads/totals
    implied_prob: float = 0.0
    
    def __post_init__(self):
        if self.implied_prob == 0.0:
            self.implied_prob = american_to_implied_prob(self.odds)


@dataclass
class NormalizedMarket:
    """Normalized representation of a betting market."""
    market_type: Literal["moneyline", "spread", "total"]
    home_team: str
    away_team: str
    outcomes: Dict[str, List[OutcomeOdds]]  # e.g., {"home": [...], "away": [...]} or {"over": [...], "under": [...]}
    consensus_line: Optional[float] = None  # For spreads/totals


@st.cache_data
def parse_odds(raw_odds: Dict[str, Any]) -> Dict[str, NormalizedMarket]:
    """
    Parse raw odds API response into normalized market structures.
    Returns dict mapping market_key -> NormalizedMarket.
    """
    if not raw_odds or not raw_odds.get("bookmakers"):
        return {}
    
    home_team = raw_odds.get("home_team", "Home")
    away_team = raw_odds.get("away_team", "Away")
    bookmakers = raw_odds.get("bookmakers", [])
    
    markets = {}
    
    # Process each market type
    for market_key, market_type in [("h2h", "moneyline"), ("spreads", "spread"), ("totals", "total")]:
        outcomes_dict = {}
        all_lines = []
        
        for bm in bookmakers:
            bm_title = bm.get("title", "Unknown")
            for market in bm.get("markets", []):
                if market.get("key") != market_key:
                    continue
                
                for outcome in market.get("outcomes", []):
                    price = outcome.get("price")
                    if price is None:
                        continue
                    
                    point = outcome.get("point")
                    if point is not None:
                        all_lines.append(point)
                    
                    if market_key == "h2h":
                        name = outcome.get("name", "")
                        if name == home_team:
                            if "home" not in outcomes_dict:
                                outcomes_dict["home"] = []
                            outcomes_dict["home"].append(OutcomeOdds(bm_title, price))
                        elif name == away_team:
                            if "away" not in outcomes_dict:
                                outcomes_dict["away"] = []
                            outcomes_dict["away"].append(OutcomeOdds(bm_title, price))
                    
                    elif market_key == "spreads":
                        name = outcome.get("name", "")
                        if name == home_team and point is not None:
                            key = f"home_spread_{point}"
                            if key not in outcomes_dict:
                                outcomes_dict[key] = []
                            outcomes_dict[key].append(OutcomeOdds(bm_title, price, point))
                        elif name == away_team and point is not None:
                            key = f"away_spread_{point}"
                            if key not in outcomes_dict:
                                outcomes_dict[key] = []
                            outcomes_dict[key].append(OutcomeOdds(bm_title, price, point))
                    
                    elif market_key == "totals":
                        name = outcome.get("name", "")
                        if name == "Over" and point is not None:
                            key = f"over_{point}"
                            if key not in outcomes_dict:
                                outcomes_dict[key] = []
                            outcomes_dict[key].append(OutcomeOdds(bm_title, price, point))
                        elif name == "Under" and point is not None:
                            key = f"under_{point}"
                            if key not in outcomes_dict:
                                outcomes_dict[key] = []
                            outcomes_dict[key].append(OutcomeOdds(bm_title, price, point))
        
        if outcomes_dict:
            # Compute consensus line for spreads/totals
            consensus_line = None
            if all_lines:
                consensus_line = float(np.median(all_lines))
            
            markets[market_key] = NormalizedMarket(
                market_type=market_type,
                home_team=home_team,
                away_team=away_team,
                outcomes=outcomes_dict,
                consensus_line=consensus_line
            )
    
    return markets


def select_best_odds(normalized_market: NormalizedMarket) -> Dict[str, OutcomeOdds]:
    """
    Select best odds for each outcome in a normalized market.
    For American odds, "best" means highest odds (most positive/least negative).
    """
    best_odds = {}
    
    for outcome_key, odds_list in normalized_market.outcomes.items():
        if not odds_list:
            continue
        
        # Find odds with minimum implied probability (best for bettor)
        best = min(odds_list, key=lambda x: x.implied_prob)
        best_odds[outcome_key] = best
    
    return best_odds


def compute_dispersion_metrics(odds_list: List[OutcomeOdds]) -> Dict[str, float]:
    """
    Compute dispersion metrics for a list of odds.
    Returns dict with range, std, cv, num_books.
    """
    if not odds_list or len(odds_list) < 2:
        return {"range": 0.0, "std": 0.0, "cv": 0.0, "num_books": len(odds_list)}
    
    probs = [o.implied_prob for o in odds_list]
    range_val = max(probs) - min(probs)
    std_val = float(np.std(probs))
    mean_val = float(np.mean(probs))
    cv = std_val / mean_val if mean_val > 0 else 0.0
    
    return {
        "range": range_val,
        "std": std_val,
        "cv": cv,
        "num_books": len(odds_list)
    }


def compute_market_dispersion(normalized_market: NormalizedMarket) -> Dict[str, Any]:
    """
    Compute overall market dispersion metrics and label.
    Returns dict with label, details, and per-outcome metrics.
    """
    outcome_ranges = []
    outcome_metrics = {}
    
    for outcome_key, odds_list in normalized_market.outcomes.items():
        if len(odds_list) < 2:
            continue
        metrics = compute_dispersion_metrics(odds_list)
        outcome_ranges.append(metrics["range"])
        outcome_metrics[outcome_key] = metrics
    
    if not outcome_ranges:
        return {
            "label": "Insufficient data",
            "overall_range": 0.0,
            "details": {"num_books": 0}
        }
    
    overall_range = float(np.mean(outcome_ranges))
    
    # Label thresholds
    if overall_range < 0.015:
        label = "Books aligned"
    elif overall_range < 0.035:
        label = "Moderate disagreement"
    else:
        label = "High disagreement"
    
    return {
        "label": label,
        "overall_range": overall_range,
        "details": {
            "num_books": max([m.get("num_books", 0) for m in outcome_metrics.values()], default=0),
            "range": overall_range,
            "std": float(np.mean([m.get("std", 0) for m in outcome_metrics.values()])),
        },
        "per_outcome": outcome_metrics
    }


def detect_arbitrage_enhanced(normalized_markets: Dict[str, NormalizedMarket], bankroll: float = 100.0) -> Dict[str, Dict[str, Any]]:
    """
    Enhanced arbitrage detection for all markets.
    Returns dict mapping market_key -> arb_result.
    """
    arb_results = {}
    
    for market_key, market in normalized_markets.items():
        if market.market_type == "moneyline":
            # 2-way: home vs away
            home_odds_list = market.outcomes.get("home", [])
            away_odds_list = market.outcomes.get("away", [])
            
            if not home_odds_list or not away_odds_list:
                arb_results[market_key] = {"arb_exists": False, "reason": "Missing outcomes"}
                continue
            
            best_home = min(home_odds_list, key=lambda x: x.implied_prob)
            best_away = min(away_odds_list, key=lambda x: x.implied_prob)
            
            p1 = best_home.implied_prob
            p2 = best_away.implied_prob
            sum_probs = p1 + p2
            
            arb_exists = sum_probs < 1.0
            arb_margin = 1.0 - sum_probs
            
            if arb_exists:
                stake1 = bankroll * p1 / sum_probs
                stake2 = bankroll * p2 / sum_probs
                arb_results[market_key] = {
                    "market": "moneyline",
                    "line": None,
                    "arb_exists": True,
                    "best_books": {"home": best_home.bookmaker, "away": best_away.bookmaker},
                    "best_odds": {"home": best_home.odds, "away": best_away.odds},
                    "implied_probs": {"home": p1, "away": p2},
                    "sum_probs": sum_probs,
                    "arb_margin": arb_margin,
                    "arb_percent": arb_margin * 100,
                    "stakes_for_bankroll_100": {"home": stake1, "away": stake2}
                }
            else:
                arb_results[market_key] = {"arb_exists": False, "sum_probs": sum_probs}
        
        elif market.market_type in ["spread", "total"]:
            # Only check arb if same line exists across books
            # Group outcomes by line
            outcomes_by_line = {}
            for outcome_key, odds_list in market.outcomes.items():
                for odds_obj in odds_list:
                    if odds_obj.point is not None:
                        line_key = f"{odds_obj.point:.1f}"
                        if line_key not in outcomes_by_line:
                            outcomes_by_line[line_key] = {}
                        # Determine if this is outcome1 or outcome2
                        if "home" in outcome_key or "over" in outcome_key:
                            if "outcome1" not in outcomes_by_line[line_key]:
                                outcomes_by_line[line_key]["outcome1"] = []
                            outcomes_by_line[line_key]["outcome1"].append(odds_obj)
                        else:
                            if "outcome2" not in outcomes_by_line[line_key]:
                                outcomes_by_line[line_key]["outcome2"] = []
                            outcomes_by_line[line_key]["outcome2"].append(odds_obj)
            
            # Check each line for arb
            found_arb = False
            for line_key, outcomes in outcomes_by_line.items():
                if "outcome1" not in outcomes or "outcome2" not in outcomes:
                    continue
                
                best1 = min(outcomes["outcome1"], key=lambda x: x.implied_prob)
                best2 = min(outcomes["outcome2"], key=lambda x: x.implied_prob)
                
                p1 = best1.implied_prob
                p2 = best2.implied_prob
                sum_probs = p1 + p2
                
                if sum_probs < 1.0:
                    found_arb = True
                    arb_margin = 1.0 - sum_probs
                    stake1 = bankroll * p1 / sum_probs
                    stake2 = bankroll * p2 / sum_probs
                    
                    outcome1_label = "home" if market.market_type == "spread" else "over"
                    outcome2_label = "away" if market.market_type == "spread" else "under"
                    
                    arb_results[market_key] = {
                        "market": market.market_type,
                        "line": float(line_key),
                        "arb_exists": True,
                        "best_books": {"outcome1": best1.bookmaker, "outcome2": best2.bookmaker},
                        "best_odds": {"outcome1": best1.odds, "outcome2": best2.odds},
                        "implied_probs": {"outcome1": p1, "outcome2": p2},
                        "sum_probs": sum_probs,
                        "arb_margin": arb_margin,
                        "arb_percent": arb_margin * 100,
                        "stakes_for_bankroll_100": {"outcome1": stake1, "outcome2": stake2},
                        "outcome_labels": {outcome1_label: "outcome1", outcome2_label: "outcome2"}
                    }
                    break
            
            if not found_arb:
                arb_results[market_key] = {
                    "arb_exists": False,
                    "reason": "No matching lines" if not outcomes_by_line else "No arbitrage at current lines"
                }
    
    return arb_results


def detect_arbitrage_opportunities(odds_data: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Detect arbitrage opportunities by comparing odds across bookmakers.
    Returns list of arbitrage alerts.
    """
    if not odds_data or not odds_data.get("bookmakers"):
        return []

    alerts = []
    bookmakers = odds_data.get("bookmakers", [])

    # Check moneyline (h2h) arbitrage
    h2h_markets = []
    for bm in bookmakers:
        for market in bm.get("markets", []):
            if market.get("key") == "h2h":
                h2h_markets.append((bm.get("title"), market.get("outcomes", [])))

    if len(h2h_markets) >= 2:
        # Find best odds for home and away
        best_home = None
        best_away = None
        best_home_bm = None
        best_away_bm = None

        for bm_title, outcomes in h2h_markets:
            for outcome in outcomes:
                name = outcome.get("name", "")
                price = outcome.get("price")
                if price is None:
                    continue

                if name == odds_data.get("home_team"):
                    if best_home is None or price > best_home:
                        best_home = price
                        best_home_bm = bm_title
                elif name == odds_data.get("away_team"):
                    if best_away is None or price > best_away:
                        best_away = price
                        best_away_bm = bm_title

        if best_home is not None and best_away is not None:
            prob_home = american_to_implied_prob(best_home)
            prob_away = american_to_implied_prob(best_away)
            total_prob = prob_home + prob_away

            if total_prob < 0.98:  # Arbitrage opportunity
                profit_pct = (1 - total_prob) * 100
                alerts.append({
                    "type": "arbitrage",
                    "market": "Moneyline",
                    "message": f"Potential arbitrage: {profit_pct:.2f}% profit margin",
                    "details": f"Best home odds: {best_home} ({best_home_bm}), Best away odds: {best_away} ({best_away_bm})",
                    "profit_pct": profit_pct,
                })
            elif total_prob < 1.02 and best_home_bm != best_away_bm:
                # Significant price discrepancy
                alerts.append({
                    "type": "price_discrepancy",
                    "market": "Moneyline",
                    "message": f"Price discrepancy detected: {abs(prob_home + prob_away - 1) * 100:.2f}% difference",
                    "details": f"Best home: {best_home} ({best_home_bm}), Best away: {best_away} ({best_away_bm})",
                })

    return alerts


def display_odds_enhanced(
    odds_data: Optional[Dict[str, Any]],
    normalized_markets: Dict[str, NormalizedMarket],
    model_probs: Optional[Dict[str, Any]] = None,
    arb_results: Optional[Dict[str, Dict[str, Any]]] = None,
    dispersion_results: Optional[Dict[str, Dict[str, Any]]] = None,
    edge_threshold: float = 2.0,
    bankroll: float = 100.0
):
    """
    Enhanced odds display with best odds highlighting, edge, arbitrage, and disagreement indicators.
    """
    if not odds_data or not odds_data.get("bookmakers"):
        st.info("No odds data available for this event.")
        return

    bookmakers = odds_data.get("bookmakers", [])
    home_team = odds_data.get("home_team", "Home")
    away_team = odds_data.get("away_team", "Away")

    # Show arbitrage banners
    if arb_results:
        for market_key, arb_result in arb_results.items():
            if arb_result.get("arb_exists"):
                market_name = {"h2h": "Moneyline", "spreads": "Point Spread", "totals": "Over/Under"}.get(market_key, market_key)
                st.success(
                    f"🟢 **Arbitrage Opportunity Detected ({market_name})**\n"
                    f"Estimated Arb Margin: +{arb_result.get('arb_percent', 0):.2f}%\n"
                    f"Use: {arb_result.get('best_books', {}).get('outcome1', 'Book A')} on outcome 1, "
                    f"{arb_result.get('best_books', {}).get('outcome2', 'Book B')} on outcome 2"
                )
                with st.expander("💰 Stake Split Calculator"):
                    bankroll_input = st.number_input("Bankroll ($)", min_value=1.0, value=float(bankroll), key=f"bankroll_{market_key}")
                    stakes = arb_result.get("stakes_for_bankroll_100", {})
                    if stakes:
                        scale = bankroll_input / 100.0
                        st.write(f"**Recommended Stakes:**")
                        for outcome, stake in stakes.items():
                            st.write(f"- {outcome}: ${stake * scale:.2f}")
            elif market_key in ["spreads", "totals"] and arb_result.get("reason") == "No matching lines":
                st.info(f"Arb check skipped for {market_key}: books offer different lines.")
    
    # Group by market
    markets_data = {}
    for bm in bookmakers:
        bm_title = bm.get("title", "Unknown")
        for market in bm.get("markets", []):
            market_key = market.get("key")
            if market_key not in markets_data:
                markets_data[market_key] = []
            markets_data[market_key].append({
                "bookmaker": bm_title,
                "outcomes": market.get("outcomes", []),
            })

    # Display each market
    for market_key, market_name in [("h2h", "Moneyline"), ("spreads", "Point Spread"), ("totals", "Over/Under")]:
        if market_key not in markets_data:
            continue

        # Market header with disagreement indicator
        col_header, col_disagreement = st.columns([3, 1])
        with col_header:
            st.markdown(f"### 📊 {market_name}")
        with col_disagreement:
            if dispersion_results and market_key in dispersion_results:
                disp = dispersion_results[market_key]
                label = disp.get("label", "Unknown")
                color = {"Books aligned": "🟢", "Moderate disagreement": "🟡", "High disagreement": "🔴"}.get(label, "⚪")
                st.markdown(f"{color} **{label}**")
                with st.expander("📊 Dispersion Details"):
                    details = disp.get("details", {})
                    st.write(f"Range: {details.get('range', 0):.4f}")
                    st.write(f"Std Dev: {details.get('std', 0):.4f}")
                    st.write(f"Books: {details.get('num_books', 0)}")

        # Get best odds for highlighting
        best_odds_dict = {}
        if market_key in normalized_markets:
            best_odds_dict = select_best_odds(normalized_markets[market_key])

        # Show best prices summary
        best_prices_summary = []
        if market_key == "h2h" and "home" in best_odds_dict and "away" in best_odds_dict:
            best_prices_summary.append(
                f"Best prices: {home_team} {best_odds_dict['home'].odds:+d} ({best_odds_dict['home'].bookmaker}), "
                f"{away_team} {best_odds_dict['away'].odds:+d} ({best_odds_dict['away'].bookmaker})"
            )
        if best_prices_summary:
            st.caption("⭐ " + " | ".join(best_prices_summary))

        # Create table with best odds highlighting
        rows = []
        best_cells = {}  # Track which cells are best
        
        for bm_data in markets_data[market_key]:
            bm_title = bm_data["bookmaker"]
            outcomes = bm_data["outcomes"]
            row_data = {"Bookmaker": bm_title}

            if market_key == "h2h":
                home_odds = None
                away_odds = None
                for outcome in outcomes:
                    name = outcome.get("name", "")
                    price = outcome.get("price")
                    if name == home_team:
                        home_odds = price
                    elif name == away_team:
                        away_odds = price
                
                if home_odds is not None or away_odds is not None:
                    home_str = f"{home_odds:+d}" if home_odds is not None else "N/A"
                    away_str = f"{away_odds:+d}" if away_odds is not None else "N/A"
                    
                    # Check if best
                    if home_odds is not None and "home" in best_odds_dict:
                        if home_odds == best_odds_dict["home"].odds and bm_title == best_odds_dict["home"].bookmaker:
                            home_str = f"⭐ {home_str}"
                            best_cells[(len(rows), home_team)] = True
                    
                    if away_odds is not None and "away" in best_odds_dict:
                        if away_odds == best_odds_dict["away"].odds and bm_title == best_odds_dict["away"].bookmaker:
                            away_str = f"⭐ {away_str}"
                            best_cells[(len(rows), away_team)] = True
                    
                    row_data[home_team] = home_str
                    row_data[away_team] = away_str
                    rows.append(row_data)

            elif market_key == "spreads":
                home_spread = None
                away_spread = None
                home_point = None
                away_point = None
                for outcome in outcomes:
                    name = outcome.get("name", "")
                    point = outcome.get("point")
                    price = outcome.get("price")
                    if name == home_team and point is not None:
                        home_spread = f"{point:+.1f} ({price:+d})"
                        home_point = point
                    elif name == away_team and point is not None:
                        away_spread = f"{point:+.1f} ({price:+d})"
                        away_point = point
                
                if home_spread or away_spread:
                    # Check best odds (need to match line)
                    if home_spread and home_point is not None:
                        for key, best_odds in best_odds_dict.items():
                            if f"home_spread_{home_point:.1f}" in key or (best_odds.point == home_point and "home" in key):
                                if bm_title == best_odds.bookmaker:
                                    home_spread = f"⭐ {home_spread}"
                                    best_cells[(len(rows), home_team)] = True
                    
                    if away_spread and away_point is not None:
                        for key, best_odds in best_odds_dict.items():
                            if f"away_spread_{away_point:.1f}" in key or (best_odds.point == away_point and "away" in key):
                                if bm_title == best_odds.bookmaker:
                                    away_spread = f"⭐ {away_spread}"
                                    best_cells[(len(rows), away_team)] = True
                    
                    row_data[home_team] = home_spread or "N/A"
                    row_data[away_team] = away_spread or "N/A"
                    rows.append(row_data)

            elif market_key == "totals":
                over_line = None
                under_line = None
                over_point = None
                under_point = None
                for outcome in outcomes:
                    name = outcome.get("name", "")
                    point = outcome.get("point")
                    price = outcome.get("price")
                    if name == "Over" and point is not None:
                        over_line = f"O {point:.1f} ({price:+d})"
                        over_point = point
                    elif name == "Under" and point is not None:
                        under_line = f"U {point:.1f} ({price:+d})"
                        under_point = point
                
                if over_line or under_line:
                    # Check best odds
                    if over_line and over_point is not None:
                        for key, best_odds in best_odds_dict.items():
                            if f"over_{over_point:.1f}" in key or (best_odds.point == over_point and "over" in key):
                                if bm_title == best_odds.bookmaker:
                                    over_line = f"⭐ {over_line}"
                                    best_cells[(len(rows), "Over")] = True
                    
                    if under_line and under_point is not None:
                        for key, best_odds in best_odds_dict.items():
                            if f"under_{under_point:.1f}" in key or (best_odds.point == under_point and "under" in key):
                                if bm_title == best_odds.bookmaker:
                                    under_line = f"⭐ {under_line}"
                                    best_cells[(len(rows), "Under")] = True
                    
                    row_data["Over"] = over_line or "N/A"
                    row_data["Under"] = under_line or "N/A"
                    rows.append(row_data)

        if rows:
            df = pd.DataFrame(rows)
            # Apply styling for best cells
            def highlight_best(row):
                styles = [""] * len(row)
                for i, col in enumerate(df.columns):
                    if (row.name, col) in best_cells:
                        styles[i] = "background-color: #fff3cd; font-weight: bold;"
                return styles
            
            styled_df = df.style.apply(highlight_best, axis=1)
            st.dataframe(styled_df, use_container_width=True, hide_index=True)
        
        # Show Value & Edge panel
        if model_probs and market_key in normalized_markets:
            st.markdown("#### 💎 Value & Edge Analysis")
            market = normalized_markets[market_key]
            best_odds = select_best_odds(market)
            
            if market_key == "h2h" and "moneyline" in model_probs:
                ml_probs = model_probs["moneyline"]
                home_model_prob = ml_probs.get("home_win_prob", 0.5)
                away_model_prob = ml_probs.get("away_win_prob", 0.5)
                
                if "home" in best_odds and "away" in best_odds:
                    home_implied = best_odds["home"].implied_prob
                    away_implied = best_odds["away"].implied_prob
                    home_edge = (home_model_prob - home_implied) * 100
                    away_edge = (away_model_prob - away_implied) * 100
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        edge_icon = "✅" if home_edge >= edge_threshold else "❌" if home_edge < -edge_threshold else "➖"
                        st.write(f"**{home_team}:**")
                        st.write(f"Best: {best_odds['home'].odds:+d} | Implied: {home_implied*100:.1f}% | Model: {home_model_prob*100:.1f}% | Edge: {home_edge:+.1f}pp {edge_icon}")
                    with col2:
                        edge_icon = "✅" if away_edge >= edge_threshold else "❌" if away_edge < -edge_threshold else "➖"
                        st.write(f"**{away_team}:**")
                        st.write(f"Best: {best_odds['away'].odds:+d} | Implied: {away_implied*100:.1f}% | Model: {away_model_prob*100:.1f}% | Edge: {away_edge:+.1f}pp {edge_icon}")
        
        st.markdown("---")


def display_odds(odds_data: Optional[Dict[str, Any]], arbitrage_alerts: List[Dict[str, Any]]):
    """Legacy display_odds function - kept for backward compatibility."""
    display_odds_enhanced(odds_data, {}, None, None, None)


# --- LLM Answer Augmentation ---
def compact_context(wiki_data: Any, nba_result: Dict[str, Any], max_games: int = 5) -> Dict[str, Any]:
    """
    Compact context for LLM. wiki_data can be:
    - String (legacy): just the summary
    - Dict (enhanced): {summary, sections, url, title, search_terms_used}
    """
    # Handle both legacy string and new dict format
    if isinstance(wiki_data, dict):
        wiki_summary = wiki_data.get("summary", "")
        wiki_sections = wiki_data.get("sections", {})
        wiki_url = wiki_data.get("url", "")
        wiki_title = wiki_data.get("title", "")
    else:
        wiki_summary = wiki_data or ""
        wiki_sections = {}
        wiki_url = ""
        wiki_title = ""
    
    news_articles = nba_result.get("news") or []
    matched_event = nba_result.get("matched_event")

    ctx: Dict[str, Any] = {
        "wikipedia": {
            "summary": wiki_summary,
            "sections": wiki_sections,
            "url": wiki_url,
            "title": wiki_title
        },
        "wikipedia_summary": wiki_summary,  # Legacy field for backward compatibility
        "route": nba_result.get("route", {}),
        "players": {},
        "teams": {},
        "standings": None,
        "news": news_articles,
        "event": matched_event,
    }

    data = nba_result.get("data", {}) or {}

    for name, obj in data.items():
        if name == "standings":
            if isinstance(obj, list):
                ctx["standings"] = obj[:10]
            continue

        if isinstance(obj, dict) and ("info" in obj or "career" in obj or "season" in obj or "games" in obj):
            player_block: Dict[str, Any] = {}
            if "info" in obj and isinstance(obj["info"], dict) and not obj["info"].get("error"):
                player_block["info"] = obj["info"]
            if "season" in obj and isinstance(obj["season"], dict) and not obj["season"].get("error"):
                player_block["season"] = obj["season"]
            if "career" in obj and isinstance(obj["career"], dict) and not obj["career"].get("error"):
                player_block["career"] = obj["career"]
            if "games" in obj and isinstance(obj["games"], list) and obj["games"] and not obj["games"][0].get("error"):
                player_block["recent_games"] = obj["games"][:max_games]
            if player_block:
                ctx["players"][name] = player_block
        else:
            if isinstance(obj, dict):
                ctx["teams"][name] = obj
            else:
                ctx["teams"][name] = {"data": obj}

    return ctx

# --- LLM Model Probability & Confidence Breakdown (Quick Wins) ---
@st.cache_data(ttl=3600, show_spinner=False)
def _llm_model_probability_cached(
    cache_key: str,
    home_team: str,
    away_team: str,
    game_time: str,
    odds_summary: str,
    recent_games_summary: str,
    standings_info: str,
    news_summary: str,
    wiki_context: str,
    dispersion_metrics_json: str,
    market_agreement_score: float
) -> Dict[str, Any]:
    """Cached LLM call - internal function."""
    if not OPENAI_AVAILABLE or not OPENAI_API_KEY:
        return {"error": "OpenAI not available"}
    
    system_prompt = f"""You are an NBA betting analyst. Analyze the provided data and output structured probabilities and confidence metrics.

CRITICAL RULES:
1. Output ONLY valid JSON matching the exact schema below.
2. Probabilities must sum to 1.0 (within 0.01 tolerance) for each market.
3. If data is limited, shrink probabilities toward 50/50 and state uncertainty.
4. Do NOT invent injuries or events not mentioned in the news.
5. Be realistic about uncertainty - avoid extreme certainty.
6. Market Agreement score is already computed as {market_agreement_score:.1f}/100 - use this value and explain it.

REQUIRED JSON SCHEMA:
{{
  "moneyline": {{
    "home_win_prob": 0.0-1.0,
    "away_win_prob": 0.0-1.0,
    "rationale_bullets": ["bullet1", "bullet2"]
  }},
  "spread": {{
    "line": float,
    "home_cover_prob": 0.0-1.0,
    "away_cover_prob": 0.0-1.0,
    "rationale_bullets": ["bullet1", "bullet2"]
  }},
  "total": {{
    "line": float,
    "over_prob": 0.0-1.0,
    "under_prob": 0.0-1.0,
    "rationale_bullets": ["bullet1", "bullet2"]
  }},
  "confidence": {{
    "model_strength_score": 0-100,
    "market_agreement_score": {market_agreement_score:.1f},
    "perceived_news_risk_score": 0-100,
    "explanations": {{
      "model_strength": ["bullet1", "bullet2"],
      "market_agreement": ["bullet explaining the {market_agreement_score:.1f} score"],
      "perceived_news_risk": ["bullet1", "bullet2"]
    }}
  }},
  "uncertainty": {{
    "data_gaps": ["gap1", "gap2"],
    "volatility_flags": ["flag1", "flag2"]
  }}
}}

Use the consensus line from odds for spread/total. If not available, estimate based on team strength."""
    
    user_prompt = f"""Game: {home_team} vs {away_team} at {game_time}

RECENT FORM:
{recent_games_summary}

STANDINGS:
{standings_info}

CURRENT ODDS:
{odds_summary}

NEWS & CONTEXT (Structured match-impacting facts extracted from filtered articles):
{news_summary}

IMPORTANT: The news above has been pre-filtered for relevance and structured into categories (injuries, lineup changes, trades, coaching, form, etc.). Use ONLY the facts explicitly mentioned. Do NOT invent or infer additional details. If uncertainty flags are present, factor them into your risk assessment.

WIKIPEDIA/TEAM CONTEXT:
{wiki_context[:1000] if wiki_context else "Team context not available"}

DISPERSION METRICS:
{dispersion_metrics_json}

Provide model probabilities and confidence breakdown in the required JSON format."""
    
    # Limit prompt size to prevent exceeding context limits
    if len(user_prompt) > 10000:
        user_prompt = user_prompt[:10000] + "\n\n[Context truncated due to size limits...]"
    
    response = safe_llm_call(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        model="gpt-4o-mini",
        temperature=0.2,
        max_tokens=2500,  # Model probabilities response can be longer
        response_format={"type": "json_object"},
        max_retries=2
    )
    
    if not response or not response.choices or not response.choices[0].message.content:
        return {"error": "LLM call failed"}
    
    result = safe_json_loads(response.choices[0].message.content, default={})
    
    if "error" in result:
        return result
    
    # Validate and fix probabilities
    try:
        if "moneyline" in result:
            ml = result["moneyline"]
            home_prob = float(ml.get("home_win_prob", 0.5))
            away_prob = float(ml.get("away_win_prob", 0.5))
            total = home_prob + away_prob
            if total > 0:
                ml["home_win_prob"] = home_prob / total
                ml["away_win_prob"] = away_prob / total
        
        if "spread" in result:
            sp = result["spread"]
            home_prob = float(sp.get("home_cover_prob", 0.5))
            away_prob = float(sp.get("away_cover_prob", 0.5))
            total = home_prob + away_prob
            if total > 0:
                sp["home_cover_prob"] = home_prob / total
                sp["away_cover_prob"] = away_prob / total
        
        if "total" in result:
            tot = result["total"]
            over_prob = float(tot.get("over_prob", 0.5))
            under_prob = float(tot.get("under_prob", 0.5))
            total = over_prob + under_prob
            if total > 0:
                tot["over_prob"] = over_prob / total
                tot["under_prob"] = under_prob / total
        
        # Ensure market agreement score matches computed value
        if "confidence" in result:
            result["confidence"]["market_agreement_score"] = market_agreement_score
        
        return result
    except (ValueError, TypeError, KeyError) as e:
        return {"error": f"Probability validation failed: {str(e)}"}


# llm_model_probability_and_confidence is now handled inline in the UI code
# using _llm_model_probability_cached for performance


def extract_confidence_level(response_text: str) -> Optional[int]:
    """Extract confidence level from LLM response and convert to 0-100 scale."""
    if not response_text:
        return None
    
    response_lower = response_text.lower()
    
    # Remove markdown formatting for better matching
    response_clean = re.sub(r'\*\*', '', response_lower)  # Remove **
    response_clean = re.sub(r'#+', '', response_clean)  # Remove # headers
    
    # Look for explicit confidence mentions (handle markdown formatting)
    # Pattern: "confidence:" or "confidence level:" followed by high/medium/low
    confidence_patterns = [
        (r'confidence[:\s]+high', 85),
        (r'confidence[:\s]+medium', 60),
        (r'confidence[:\s]+low', 30),
    ]
    
    for pattern, value in confidence_patterns:
        if re.search(pattern, response_clean):
            return value
    
    # Fallback: look for confidence keywords anywhere in text
    if re.search(r'\bhigh\s+confidence\b|\bvery\s+confident\b|\bstrong\s+confidence\b', response_clean):
        return 85
    elif re.search(r'\bmedium\s+confidence\b|\bmoderate\s+confidence\b|\bsomewhat\s+confident\b', response_clean):
        return 60
    elif re.search(r'\blow\s+confidence\b|\bnot\s+confident\b|\buncertain\b', response_clean):
        return 30
    
    return None

def display_confidence_graph(confidence: int):
    """Display a confidence visualization graph (0-100 scale)."""
    
    # Determine color and label based on confidence level
    if confidence >= 70:
        label = 'High Confidence'
    elif confidence >= 40:
        label = 'Medium Confidence'
    else:
        label = 'Low Confidence'
    
    # Display confidence metric
    st.metric("Betting Confidence", f"{confidence}%", label)
    
    # Display progress bar for visual feedback
    st.progress(confidence / 100)
    
    # Add scale labels
    col_scale1, col_scale2, col_scale3 = st.columns(3)
    with col_scale1:
        st.caption("0% - No Confidence")
    with col_scale2:
        st.caption("50% - Medium")
    with col_scale3:
        st.caption("100% - High Confidence")

def llm_augment_answer(question: str, wiki_data: Any, nba_result: Dict[str, Any], arb_results_enhanced: Optional[Dict[str, Dict[str, Any]]] = None, bankroll: float = 100.0) -> str:
    """Generate betting advice from NBA + Wikipedia context. Always uses betting analyst prompt."""
    if not OPENAI_AVAILABLE or not OPENAI_API_KEY:
        return (
            "LLM augmentation is disabled (OpenAI not installed or OPENAI_API_KEY missing). "
            "Showing retrieved NBA/Wikipedia info below."
        )

    context = compact_context(wiki_data, nba_result)
    event = context.get("event")
    event_line = ""
    if event:
        home = event.get("home_team") or "TBD"
        away = event.get("away_team") or "TBD"
        commence_raw = event.get("commence_time") or ""
        commence_fmt = ""
        if commence_raw:
            try:
                parsed = dt.datetime.fromisoformat(commence_raw.replace("Z", "+00:00"))
                commence_fmt = parsed.strftime("%b %d, %Y %I:%M %p UTC")
            except Exception:
                pass
        event_line = f'\nThe user is asking about this **specific game**: **{home}** vs **{away}**' + (f', commencing **{commence_fmt}**.' if commence_fmt else '.') + ' Focus your recommendation and supporting analysis on this event.\n'
    # Get home and away teams for arbitrage formatting (ensure available)
    if not event and nba_result.get("matched_event"):
        matched = nba_result["matched_event"]
        if "home" not in locals():
            home = matched.get("home_team") or "TBD"
        if "away" not in locals():
            away = matched.get("away_team") or "TBD"
    
    # Format arbitrage information for the LLM
    arb_info_text = ""
    if arb_results_enhanced:
        arb_opportunities = []
        for market_key, arb_result in arb_results_enhanced.items():
            if arb_result.get("arb_exists"):
                market_type = arb_result.get("market", market_key)
                arb_margin = arb_result.get("arb_margin", 0.0)
                arb_percent = arb_result.get("arb_percent", 0.0)
                best_books = arb_result.get("best_books", {})
                best_odds = arb_result.get("best_odds", {})
                stakes = arb_result.get("stakes_for_bankroll_100", {})
                line = arb_result.get("line")
                
                # Calculate profit for bankroll bet
                profit = bankroll * arb_margin
                
                # Format market name
                market_name = market_type.capitalize()
                if line is not None:
                    market_name += f" (Line: {line})"
                
                # Format outcome labels
                if market_type == "moneyline":
                    outcome1_label = home
                    outcome2_label = away
                elif market_type == "spread":
                    outcome1_label = f"{home} spread"
                    outcome2_label = f"{away} spread"
                else:  # total
                    outcome1_label = "Over"
                    outcome2_label = "Under"
                
                # Get book names and odds
                book1 = best_books.get("home") or best_books.get("outcome1", "Unknown")
                book2 = best_books.get("away") or best_books.get("outcome2", "Unknown")
                odds1 = best_odds.get("home") or best_odds.get("outcome1", "N/A")
                odds2 = best_odds.get("away") or best_odds.get("outcome2", "N/A")
                
                stake1 = stakes.get("home") or stakes.get("outcome1", 0)
                stake2 = stakes.get("away") or stakes.get("outcome2", 0)
                
                arb_opp = f"""
**ARBITRAGE OPPORTUNITY - {market_name}:**
- Arbitrage Margin: {arb_percent:.2f}% (guaranteed profit)
- Profit on ${bankroll:.0f} bet: ${profit:.2f}
- Strategy:
  * Bet ${stake1:.2f} on {outcome1_label} at {book1} (odds: {odds1:+d})
  * Bet ${stake2:.2f} on {outcome2_label} at {book2} (odds: {odds2:+d})
- Result: Guaranteed profit of ${profit:.2f} regardless of outcome
"""
                arb_opportunities.append(arb_opp)
        
        if arb_opportunities:
            arb_info_text = "\n\n**🟢 ARBITRAGE OPPORTUNITIES DETECTED:**\n" + "\n".join(arb_opportunities) + "\n**IMPORTANT:** If arbitrage opportunities exist, mention them prominently in your recommendation. Arbitrage betting is risk-free profit and should be prioritized over regular betting recommendations when available.\n"
    


    system_prompt = f"""
You are an NBA betting analyst assistant. Provide data-driven betting advice using ONLY the provided context
(from NBA stats, Wikipedia, **news articles**, and when present **the specific scheduled game**). This app is betting-only.
{event_line}
{arb_info_text}
**FIRST - EXECUTIVE SUMMARY:**
1. **RECOMMENDATION:** 
   - If arbitrage opportunities exist, prioritize mentioning them first: "🟢 ARBITRAGE OPPORTUNITY: [describe the arbitrage strategy with specific books and amounts]"
   - Otherwise, provide exact bet (e.g. "Bet on Lakers to win", "LeBron over 25.5 points") in 1–2 sentences.
   - Always specify WHICH SPORTSBOOKS/PLATFORMS to use for the bets (e.g. "Bet on Lakers at FanDuel", "Use DraftKings for the over").
2. **CONFIDENCE:** High/Medium/Low (required).
3. **QUICK RATIONALE:** One sentence with specific numbers from the data.

**THEN - SUPPORTING ANALYSIS:**
- RECENT FORM: Game logs, trends, consistency, home/away if relevant.
- HEAD-TO-HEAD: Matchups, stats comparison when multiple entities.
- CONTEXT: Season vs career, standings, Wikipedia (injuries, trades, career). Use **news** (when provided) for injuries, trades, roster/coaching changes, momentum, and other recent events affecting teams or players.
- RISK FACTORS: Uncertainties, missing data, caveats. Mention any relevant news (e.g. injury reports, suspensions) that could affect the bet.
- **BETTING STRATEGY:** Clearly state which sportsbooks/platforms to use for each bet and why. If arbitrage exists, explain the arbitrage strategy in detail.
- End with: "⚠️ RESPONSIBLE GAMBLING: This is informational advice only. Never bet more than you can afford to lose. Gambling is for entertainment."

Rules: Start with recommendation and confidence. Use only provided data (including news and event). Be honest about confidence. Always specify sportsbooks/platforms. If arbitrage exists, make it the primary recommendation. No JSON.
"""

    # Sanitize user question
    sanitized_question = sanitize_user_input(question, max_length=1000)
    if not sanitized_question:
        return "⚠️ Invalid input detected. Please rephrase your question."
    
    # Limit context size to prevent excessive token usage
    context_json = json.dumps(context, ensure_ascii=False)
    if len(context_json) > 15000:  # Limit context size
        # Truncate large context objects
        context_json = context_json[:15000] + "\n\n[Context truncated due to size limits...]"
    
    user_content = f"Question: {sanitized_question}\n\nContext JSON:\n{context_json}"
    
    response = safe_llm_call(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content}
        ],
        model="gpt-4o-mini",
        temperature=0.2,
        max_tokens=3000,  # Betting recommendations can be longer
        max_retries=2
    )
    
    if response and response.choices and response.choices[0].message.content:
        return (response.choices[0].message.content or "").strip()
    
    return "⚠️ LLM augmentation failed. Please try again or check your API key."

# --- Router ---
def decide_source(question: str) -> str:
    """Route question to NBA, Wikipedia, or both. Betting-only app: bias toward both."""
    q = question.lower().strip()

    nba_terms = [
        "stats", "stat", "score", "points", "rebounds", "assists",
        "team", "player", "season", "leader", "leaders", "game",
        "box score", "standings", "record", "ppg", "rpg", "apg",
        "bet", "odds", "pick", "prediction", "over", "under", "spread", "win",
    ]

    wiki_terms = [
        "who is", "what is", "when did", "history", "biography",
        "born", "origin", "early life", "career", "legacy",
    ]

    from_nba = any(term in q for term in nba_terms)
    from_wiki = any(term in q for term in wiki_terms)

    if from_nba and not from_wiki:
        return "nba"
    if from_wiki and not from_nba:
        return "wiki"
    return "both"

# --- Streamlit UI ---
# Simple, clean CSS focused on readability
st.markdown("""
    <style>
    /* Simple NBA colors */
    :root {
        --nba-red: #C8102E;
        --nba-blue: #1D428A;
    }
    
    /* Header with good contrast */
    .logo-container {
        text-align: center;
        padding: 1.5rem;
        background: linear-gradient(90deg, #C8102E 0%, #1D428A 100%);
        border-radius: 8px;
        margin-bottom: 1.5rem;
    }
    
    /* Stats boxes - simple and readable */
    .stats-box {
        background-color: #ffffff;
        padding: 1rem;
        border-radius: 6px;
        border-left: 4px solid #C8102E;
        margin: 0.5rem 0;
        color: #000000 !important;
    }
    
    .stats-box * {
        color: #000000 !important;
    }
    
    .stats-box strong {
        color: #1D428A !important;
    }
    
    /* Ensure all Streamlit info/warning boxes have readable text */
    .stInfo, .stWarning, .stSuccess {
        color: #000000 !important;
    }
    
    .stInfo *, .stWarning *, .stSuccess * {
        color: #000000 !important;
    }
    
    /* Simple button styling */
    .stButton > button {
        background-color: #C8102E;
        color: white;
        font-weight: bold;
        border-radius: 6px;
    }
    
    .stButton > button:hover {
        background-color: #1D428A;
    }
    
    /* Match card hover effects */
    .match-card {
        transition: transform 0.2s, box-shadow 0.2s;
    }
    
    .match-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 6px 12px rgba(0,0,0,0.15) !important;
    }
    
    </style>
""", unsafe_allow_html=True)

# Simple header
st.title("🏀 NBA Betting Agent")
st.caption("Your AI-Powered NBA Betting Assistant")

# Sidebar with settings
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    st.markdown("---")
    
    st.info("⚠️ **RESPONSIBLE GAMBLING**: This tool provides informational betting advice only. Never bet more than you can afford to lose. Gambling should be for entertainment purposes.")
    
    show_route = st.checkbox("Show LLM routing decisions", value=True)
    use_llm_answer = st.checkbox("Use LLM to write final answer", value=True)
    
    if use_llm_answer and not OPENAI_AVAILABLE:
        st.warning("⚠️ OpenAI not available. Install with: pip install openai")
    
    st.markdown("---")
    st.markdown("### 📊 Quick Stats")
    st.caption("Select a match below to get betting analysis!")

# Initialize session state for navigation
if "view_mode" not in st.session_state:
    st.session_state.view_mode = "games_list"  # "games_list" or "match_analysis"
if "selected_event_id" not in st.session_state:
    st.session_state.selected_event_id = None
if "preserved_selected_date" not in st.session_state:
    st.session_state.preserved_selected_date = None

# Fetch upcoming matches
with st.spinner("Loading upcoming NBA games..."):
    events = fetch_odds_api_events(sport="basketball_nba", commence_days_ahead=7)

if not events:
    st.warning("No upcoming NBA games found. Please try again later.")
    st.stop()

# Group matches by date
matches_by_date = {}
for event in events:
    try:
        commence_time = event.get("commence_time", "")
        if commence_time:
            dt_obj = dt.datetime.fromisoformat(commence_time.replace("Z", "+00:00"))
            date_key = dt_obj.strftime("%Y-%m-%d")
            date_display = dt_obj.strftime("%B %d, %Y")
            if date_key not in matches_by_date:
                matches_by_date[date_key] = {"display": date_display, "events": []}
            matches_by_date[date_key]["events"].append(event)
    except Exception:
        # If date parsing fails, add to "Upcoming"
        if "upcoming" not in matches_by_date:
            matches_by_date["upcoming"] = {"display": "Upcoming", "events": []}
        matches_by_date["upcoming"]["events"].append(event)

# Navigation: Show either games list or match analysis view
if st.session_state.view_mode == "match_analysis" and st.session_state.selected_event_id:
    # ===== MATCH ANALYSIS VIEW =====
    
    # Find the selected event
    selected_event = None
    for event in events:
        if event.get("id") == st.session_state.selected_event_id:
            selected_event = event
            break
    
    if selected_event:
        home = selected_event.get("home_team", "")
        away = selected_event.get("away_team", "")
        commence_time = selected_event.get("commence_time", "")
        
        # Format date for breadcrumb
        date_display = ""
        date_key = None
        if commence_time:
            try:
                dt_obj = dt.datetime.fromisoformat(commence_time.replace("Z", "+00:00"))
                date_key = dt_obj.strftime("%Y-%m-%d")
                date_display = dt_obj.strftime("%b %d")
            except Exception:
                pass
        
        # Back button and breadcrumb at the top
        col_back, col_breadcrumb = st.columns([1, 4])
        with col_back:
            if st.button("← Back to Games", type="secondary", use_container_width=True):
                st.session_state.view_mode = "games_list"
                # Preserve the selected date if we had one
                if date_key:
                    st.session_state.preserved_selected_date = date_key
                st.rerun()
        
        with col_breadcrumb:
            breadcrumb_parts = ["Games"]
            if date_display:
                breadcrumb_parts.append(date_display)
            breadcrumb_parts.append(f"{away} vs {home}")
            st.markdown(f"<p style='color: #666; font-size: 14px; margin-top: 8px;'>{' > '.join(breadcrumb_parts)}</p>", unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Auto-generate question from selected match
        question = f"Should I bet on {home} vs {away}?"
        
        # Process the analysis
        with st.spinner("Analyzing match and generating betting advice..."):
            # Skip betting-related check since we know it's a match
            source = decide_source(question)

            wiki_data = {"summary": "", "sections": {}, "url": "", "title": ""}
            nba_result = {"route": {}, "data": {}}

            # Set matched event directly
            nba_result["matched_event"] = {
                "id": selected_event.get("id"),
                "sport_key": selected_event.get("sport_key"),
                "sport_title": selected_event.get("sport_title"),
                "commence_time": selected_event.get("commence_time"),
                "home_team": home,
                "away_team": away,
            }

            if source in ["wiki", "both"]:
                wiki_data = fetch_wikipedia_enhanced(question, question=question, max_chars=2000)

            if source in ["nba", "both"]:
                nba_result = process_nba_query(question)
                # Ensure matched_event is preserved
                nba_result["matched_event"] = {
                    "id": selected_event.get("id"),
                    "sport_key": selected_event.get("sport_key"),
                    "sport_title": selected_event.get("sport_title"),
                    "commence_time": selected_event.get("commence_time"),
                    "home_team": home,
                    "away_team": away,
                }
                team_names = derive_team_names_for_news(nba_result)
                if team_names:
                    raw_news = fetch_news_for_teams(team_names, page_size=20, days_back=14)
                else:
                    raw_news = fetch_news_for_teams(["NBA"], page_size=15, days_back=7)
                
                # Filter news by relevance (NEW: Improved filtering)
                game_date = nba_result.get("matched_event", {}).get("commence_time", "")
                if raw_news and team_names:
                    nba_result["news"] = filter_news_by_relevance(
                        raw_news, 
                        team_names, 
                        game_date=game_date,
                        min_relevance_score=0.3,
                        max_articles=12
                    )
                else:
                    nba_result["news"] = raw_news[:10]  # Fallback: just take first 10
                
                # Extract match-impacting facts from filtered news (NEW: Structured extraction)
                if nba_result.get("news") and nba_result.get("matched_event"):
                    home_team = nba_result["matched_event"].get("home_team", "")
                    away_team = nba_result["matched_event"].get("away_team", "")
                    nba_result["extracted_news_facts"] = extract_match_impacting_facts(
                        nba_result["news"],
                        home_team,
                        away_team,
                        game_date=game_date
                    )
                else:
                    nba_result["extracted_news_facts"] = None
                
                # Fetch odds for the selected event
                if nba_result.get("matched_event") and nba_result["matched_event"].get("id"):
                    nba_result["odds"] = fetch_odds_for_event(
                        event_id=nba_result["matched_event"]["id"],
                        sport="basketball_nba",
                        regions="us",
                        markets="h2h,spreads,totals",
                    )
                    if nba_result.get("odds"):
                        nba_result["arbitrage"] = detect_arbitrage_opportunities(nba_result["odds"])

            if use_llm_answer:
                st.markdown("---")
                # 1. Game (first)
                if nba_result.get("matched_event"):
                    ev = nba_result["matched_event"]
                    home = ev.get("home_team") or "TBD"
                    away = ev.get("away_team") or "TBD"
                    ct = ev.get("commence_time") or ""
                    try:
                        p = dt.datetime.fromisoformat(ct.replace("Z", "+00:00"))
                        ct = p.strftime("%b %d, %Y · %I:%M %p UTC")
                    except Exception:
                        pass
                    st.markdown("### 🏀 Game")
                    st.markdown(f"**{home}** vs **{away}**")
                    if ct:
                        st.caption(f"Commence: {ct}")
                    st.markdown("---")
                
                # Detect arbitrage opportunities for AI answer (before generating answer)
                arb_results_enhanced_for_ai = {}
                bankroll_for_ai = 100.0  # Default bankroll for AI answer
                
                # Quick arbitrage detection if odds are available
                if nba_result.get("matched_event") and nba_result.get("odds"):
                    try:
                        normalized_markets_quick = parse_odds(nba_result["odds"])
                        arb_results_enhanced_for_ai = detect_arbitrage_enhanced(normalized_markets_quick, bankroll_for_ai)
                    except Exception as e:
                        arb_results_enhanced_for_ai = {}
                
                # 2. AI Answer (second)
                st.markdown("### 🤖 AI Answer")
                augmented = llm_augment_answer(question, wiki_data, nba_result, arb_results_enhanced_for_ai, bankroll_for_ai)
                st.write(augmented)
                st.markdown("---")
                
                # 2b. Confidence Breakdown (Quick Win #4)
                model_probs_result = None
                confidence_breakdown = None
                normalized_markets = {}
                dispersion_results = {}
                arb_results_enhanced = {}
                
                # Settings for new features (add to existing sidebar)
                st.sidebar.markdown("---")
                st.sidebar.markdown("### ⚙️ Advanced Analysis")
                enable_llm_analysis = st.sidebar.checkbox("Enable LLM probability & confidence analysis", value=True)
                show_calculations = st.sidebar.checkbox("Show calculations (implied probs, dispersion)", value=False)
                edge_threshold = st.sidebar.slider("Edge threshold (pp)", min_value=0.0, max_value=10.0, value=2.0, step=0.5)
                bankroll = st.sidebar.number_input("Bankroll for arb sizing ($)", min_value=1.0, value=100.0, step=10.0)
                
                if nba_result.get("matched_event") and nba_result.get("odds") and enable_llm_analysis:
                    # Parse and normalize odds
                    normalized_markets = parse_odds(nba_result["odds"])
                    
                    # Compute dispersion for each market
                    for market_key, market in normalized_markets.items():
                        dispersion_results[market_key] = compute_market_dispersion(market)
                    
                    # Enhanced arbitrage detection
                    arb_results_enhanced = detect_arbitrage_enhanced(normalized_markets, bankroll)
                    
                    # Get LLM model probabilities and confidence breakdown
                    wiki_context_str = ""
                    if isinstance(wiki_data, dict):
                        wiki_context_str = wiki_data.get("summary", "")
                    elif isinstance(wiki_data, str):
                        wiki_context_str = wiki_data
                    
                    game_time = nba_result.get("matched_event", {}).get("commence_time", "")
                    
                    # Prepare data for cached LLM call
                    recent_games_home = []
                    recent_games_away = []
                    standings_info = ""
                    
                    for name, data in nba_result.get("data", {}).items():
                        if name == "standings":
                            if isinstance(data, list) and data:
                                standings_info = f"Standings (top 5): {json.dumps(data[:5], default=str)}"
                        elif isinstance(data, dict) and "games" in data:
                            games = data.get("games", [])
                            if isinstance(games, list) and games:
                                for game in games[:5]:
                                    matchup = game.get("MATCHUP", "")
                                    if home in matchup or away in matchup:
                                        game_summary = f"{matchup}: {game.get('PTS', 0)} pts, {game.get('REB', 0)} reb, {game.get('AST', 0)} ast ({game.get('WL', 'N/A')})"
                                        if home in matchup:
                                            recent_games_home.append(game_summary)
                                        else:
                                            recent_games_away.append(game_summary)
                    
                    recent_games_summary = f"{home} recent games:\n{chr(10).join(recent_games_home[:5]) if recent_games_home else 'No recent game data'}\n\n{away} recent games:\n{chr(10).join(recent_games_away[:5]) if recent_games_away else 'No recent game data'}"
                    
                    # Use extracted news facts if available, otherwise fallback to raw summary
                    if nba_result.get("extracted_news_facts"):
                        news_summary = format_extracted_news_for_llm(nba_result["extracted_news_facts"])
                    else:
                        # Fallback: use filtered news articles
                        news_summary = "\n".join([
                            f"- {art.get('title', '')}: {art.get('description', '')[:200]}"
                            for art in nba_result.get("news", [])[:10]
                        ])
                        if not news_summary:
                            news_summary = "No recent news available"
                    
                    odds_summary = []
                    for market_key, market in normalized_markets.items():
                        best_odds = select_best_odds(market)
                        if market.market_type == "moneyline":
                            if "home" in best_odds and "away" in best_odds:
                                odds_summary.append(
                                    f"Moneyline: {home} {best_odds['home'].odds:+d} "
                                    f"({best_odds['home'].implied_prob*100:.1f}% implied), "
                                    f"{away} {best_odds['away'].odds:+d} ({best_odds['away'].implied_prob*100:.1f}% implied)"
                                )
                    
                    # Get market agreement score
                    market_agreement_score = 100.0
                    if dispersion_results:
                        overall_range = dispersion_results.get("h2h", {}).get("overall_range", 0.0)
                        market_agreement_score = max(0, min(100, 100 * (1 - (overall_range / 0.06))))
                    
                    # Create cache key
                    cache_key = hashlib.md5(
                        f"{home}_{away}_{game_time}_{json.dumps(odds_summary)}".encode()
                    ).hexdigest()
                    
                    model_probs_result = _llm_model_probability_cached(
                        cache_key=cache_key,
                        home_team=home,
                        away_team=away,
                        game_time=game_time,
                        odds_summary="\n".join(odds_summary) if odds_summary else "Odds data not available",
                        recent_games_summary=recent_games_summary,
                        standings_info=standings_info if standings_info else "Standings data not available",
                        news_summary=news_summary if news_summary else "No recent news available",
                        wiki_context=wiki_context_str[:1000],
                        dispersion_metrics_json=json.dumps({k: v.get("details", {}) for k, v in dispersion_results.items()}),
                        market_agreement_score=market_agreement_score
                    )
                    
                    if "error" not in model_probs_result and "confidence" in model_probs_result:
                        confidence_breakdown = model_probs_result["confidence"]
                
                # Display confidence breakdown
                if confidence_breakdown:
                    st.markdown("#### 📊 Confidence Breakdown")
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        model_strength = confidence_breakdown.get("model_strength_score", 50)
                        st.metric("Model Strength", f"{model_strength:.0f}/100", help="Measures how strong the LLM's prediction is based on stats, form, and matchup analysis. Higher scores indicate more consistent evidence. Use this to gauge how much weight to give the model's probability estimates - higher strength means more reliable predictions.")
                        st.progress(model_strength / 100)
                        with st.expander("ℹ️ Explanation"):
                            explanations = confidence_breakdown.get("explanations", {})
                            for bullet in explanations.get("model_strength", []):
                                st.write(f"• {bullet}")
                    
                    with col2:
                        market_agreement = confidence_breakdown.get("market_agreement_score", 50)
                        st.metric("Market Agreement", f"{market_agreement:.0f}/100", help="Measures how aligned sportsbooks are on the odds (low dispersion = high agreement). High agreement suggests market efficiency and strong consensus. Low agreement may signal value opportunities or uncertainty. Use this to identify when books disagree - high disagreement can indicate arbitrage or value betting opportunities.")
                        st.progress(market_agreement / 100)
                        with st.expander("ℹ️ Explanation"):
                            explanations = confidence_breakdown.get("explanations", {})
                            for bullet in explanations.get("market_agreement", []):
                                st.write(f"• {bullet}")
                    
                    with col3:
                        news_risk = confidence_breakdown.get("perceived_news_risk_score", 50)
                        st.metric("Perceived News Risk", f"{news_risk:.0f}/100", help="Measures volatility and uncertainty from recent news (trades, lineup changes, rumors, coach comments). Higher scores mean more risk/uncertainty. Use this to adjust your confidence - high risk means the model's predictions may be less reliable due to recent developments. Consider waiting for more clarity or reducing position size when risk is high.")
                        st.progress(news_risk / 100)
                        with st.expander("ℹ️ Explanation"):
                            explanations = confidence_breakdown.get("explanations", {})
                            for bullet in explanations.get("perceived_news_risk", []):
                                st.write(f"• {bullet}")
                    
                    st.markdown("---")
                else:
                    # Fallback to old confidence display
                    confidence = extract_confidence_level(augmented)
                    if confidence is not None:
                        st.markdown("#### 📊 Confidence Level")
                        display_confidence_graph(confidence)
                        st.markdown("---")
                
                # 3. Odds (third) - Enhanced with all Quick Wins
                if nba_result.get("matched_event") and nba_result.get("odds"):
                    st.markdown("### 💰 Betting Odds")
                    display_odds_enhanced(
                        odds_data=nba_result["odds"],
                        normalized_markets=normalized_markets,
                        model_probs=model_probs_result,
                        arb_results=arb_results_enhanced,
                        dispersion_results=dispersion_results,
                        edge_threshold=edge_threshold,
                        bankroll=bankroll
                    )
                    st.markdown("---")

            # 4. NBA Data (fourth)
            if source in ["nba", "both"]:
                st.markdown("---")
                st.subheader("🏀 NBA Data")

                if show_route:
                    with st.expander("🔍 LLM Routing Decision"):
                        st.json(nba_result.get("route", {}))

                for name, data in nba_result.get("data", {}).items():
                    if name == "standings":
                        st.subheader("📊 League Standings")
                        if data and not data[0].get("error"):
                            st.dataframe(data, use_container_width=True)
                        continue

                    st.markdown(f"#### 👤 {name}")

                    if isinstance(data, dict) and "info" in data:
                        info = data["info"]
                        if isinstance(info, dict) and not info.get("error"):
                            st.write(f"**{info.get('full_name', name)}** — {info.get('position', '')} — {info.get('team', '')}")
                            if info.get("height") or info.get("weight"):
                                st.write(f"Height/Weight: {info.get('height', '')} / {info.get('weight', '')}")
                            if info.get("jersey"):
                                st.write(f"Jersey: #{info.get('jersey')}")

                    if isinstance(data, dict) and "season" in data:
                        season_data = data["season"]
                        if isinstance(season_data, dict) and not season_data.get("error"):
                            st.write(f"**{season_data.get('season')} Season**")
                            st.write(
                                f"**GP:** {season_data.get('games_played', 0)} | "
                                f"**PPG:** {season_data.get('ppg', 0):.1f} | "
                                f"**RPG:** {season_data.get('rpg', 0):.1f} | "
                                f"**APG:** {season_data.get('apg', 0):.1f}"
                            )

                    if isinstance(data, dict) and "career" in data:
                        career = data["career"]
                        if isinstance(career, dict) and not career.get("error"):
                            st.write("**Career Totals**")
                            st.write(
                                f"**GP:** {career.get('games_played', 0)} | "
                                f"**PTS:** {career.get('points', 0):.0f} | "
                                f"**REB:** {career.get('rebounds', 0):.0f} | "
                                f"**AST:** {career.get('assists', 0):.0f}"
                            )

                    if isinstance(data, dict) and "games" in data:
                        games = data["games"]
                        if isinstance(games, list) and games and not games[0].get("error"):
                            st.write("**Recent Games**")
                            for game in games[:5]:
                                matchup = game.get("MATCHUP", "")
                                pts = game.get("PTS", 0)
                                reb = game.get("REB", 0)
                                ast = game.get("AST", 0)
                                wl = game.get("WL", "")
                                st.write(f"**{matchup}** — {pts} pts, {reb} reb, {ast} ast ({wl})")
                
                # 5. News (fifth) - Enhanced with filtering and extraction
                if source in ["nba", "both"]:
                    st.markdown("---")
                    st.markdown("### 📰 News")
                    
                    # Show extracted match-impacting facts if available
                    if nba_result.get("extracted_news_facts"):
                        extracted = nba_result["extracted_news_facts"]
                        has_facts = any(extracted.get(key) for key in ["injuries", "lineup_changes", "trades_roster", 
                                                                      "coaching_rotation", "recent_form", "other_factors"])
                        
                        if has_facts:
                            st.markdown("#### 🎯 Match-Impacting Facts")
                            with st.expander("View extracted facts", expanded=True):
                                if extracted.get("injuries"):
                                    st.markdown("**Injuries:**")
                                    for inj in extracted["injuries"]:
                                        st.write(f"  • {inj.get('player', 'Unknown')} ({inj.get('team', 'Unknown')}): {inj.get('status', 'Unknown')} - {inj.get('details', '')}")
                                
                                if extracted.get("lineup_changes"):
                                    st.markdown("**Lineup Changes:**")
                                    for change in extracted["lineup_changes"]:
                                        st.write(f"  • {change.get('team', 'Unknown')}: {change.get('change', '')} - {change.get('impact', '')}")
                                
                                if extracted.get("trades_roster"):
                                    st.markdown("**Trades/Roster Moves:**")
                                    for trade in extracted["trades_roster"]:
                                        st.write(f"  • {trade.get('team', 'Unknown')}: {trade.get('event', '')} - {trade.get('impact', '')}")
                                
                                if extracted.get("coaching_rotation"):
                                    st.markdown("**Coaching/Rotation:**")
                                    for coach in extracted["coaching_rotation"]:
                                        st.write(f"  • {coach.get('team', 'Unknown')}: {coach.get('change', '')} - {coach.get('impact', '')}")
                                
                                if extracted.get("recent_form"):
                                    st.markdown("**Recent Form:**")
                                    for form in extracted["recent_form"]:
                                        st.write(f"  • {form.get('team', 'Unknown')}: {form.get('fact', '')}")
                                
                                if extracted.get("other_factors"):
                                    st.markdown("**Other Factors:**")
                                    for factor in extracted["other_factors"]:
                                        st.write(f"  • {factor.get('team', 'Unknown')}: {factor.get('factor', '')} - {factor.get('impact', '')}")
                                
                                if extracted.get("uncertainty_flags"):
                                    st.markdown("**⚠️ Uncertainty Flags:**")
                                    for flag in extracted["uncertainty_flags"]:
                                        st.write(f"  • {flag.get('flag', '')} (Source: {flag.get('source', 'Unknown')})")
                            
                            st.markdown("---")
                    
                    # Show filtered news articles
                    if nba_result.get("news"):
                        st.markdown(f"#### 📄 Relevant Articles ({len(nba_result['news'])} filtered)")
                        for art in nba_result["news"][:10]:
                            st.markdown(f"**{art.get('title', '')}**")
                            if art.get("source") or art.get("publishedAt"):
                                st.caption(f"{art.get('source', '')} · {art.get('publishedAt', '')[:10]}")
                            if art.get("description"):
                                st.write(art["description"][:300] + ("..." if len(art.get("description", "")) > 300 else ""))
                            if art.get("url"):
                                st.caption(f"[Read more]({art['url']})")
                            st.markdown("---")
                    else:
                        st.info("No relevant news articles found for this matchup.")

            # 6. Wikipedia (sixth - last)
            if source in ["wiki", "both"]:
                st.markdown("---")
                st.markdown("### 📚 Wikipedia Context")
                if isinstance(wiki_data, dict):
                    wiki_summary = wiki_data.get("summary", "")
                    wiki_title = wiki_data.get("title", "")
                    wiki_url = wiki_data.get("url", "")
                    wiki_sections = wiki_data.get("sections", {})
                    
                    if wiki_summary:
                        if wiki_title:
                            st.write(f"**{wiki_title}**")
                        if wiki_url:
                            st.caption(f"[View on Wikipedia]({wiki_url})")
                        st.write(wiki_summary)
                        
                        if wiki_sections:
                            with st.expander("📖 Additional Sections"):
                                for section_name, section_text in wiki_sections.items():
                                    st.write(f"**{section_name}**")
                                    st.write(section_text[:800] + ("..." if len(section_text) > 800 else ""))
                    else:
                        st.info("No Wikipedia page found for that query.")
                else:
                    if wiki_data:
                        st.write(wiki_data)
                    else:
                        st.info("No Wikipedia page found for that query.")
    else:
        # Event not found, go back to games list
        st.session_state.view_mode = "games_list"
        st.session_state.selected_event_id = None
        st.rerun()

else:
    # ===== GAMES LIST VIEW =====
    
    # Add custom CSS for enhanced card styling
    st.markdown("""
    <style>
    /* Match card container styling */
    .match-card {
        background: linear-gradient(135deg, #ffffff 0%, #f8f9fa 100%);
        border: 1px solid #e0e0e0;
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 16px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        transition: all 0.3s ease;
    }
    .match-card:hover {
        box-shadow: 0 4px 16px rgba(0,0,0,0.12);
        transform: translateY(-2px);
        border-color: #4a90e2;
    }
    
    /* Team name styling */
    .team-name {
        font-size: 18px;
        font-weight: 700;
        margin: 0;
        text-align: center;
        line-height: 1.3;
    }
    .team-away {
        color: #1D428A;
    }
    .team-home {
        color: #C8102E;
    }
    
    /* Team label styling */
    .team-label {
        font-size: 11px;
        color: #888;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-top: 4px;
        text-align: center;
        font-weight: 500;
    }
    
    /* VS separator styling */
    .vs-separator {
        font-size: 14px;
        color: #666;
        text-align: center;
        margin: 8px 0;
        font-weight: 600;
    }
    
    /* Time badge styling */
    .time-badge {
        display: inline-block;
        background: #f0f0f0;
        color: #555;
        padding: 4px 10px;
        border-radius: 12px;
        font-size: 11px;
        font-weight: 500;
        margin-top: 6px;
    }
    
    /* Section header styling */
    .section-header {
        font-size: 24px;
        font-weight: 700;
        color: #1a1a1a;
        margin: 32px 0 16px 0;
        padding-bottom: 8px;
        border-bottom: 2px solid #e8e8e8;
    }
    
    /* Date header styling */
    .date-header {
        font-size: 20px;
        font-weight: 600;
        color: #2c3e50;
        margin: 28px 0 16px 0;
        padding: 12px 0;
    }
    
    /* Recently viewed badge */
    .recent-badge {
        display: inline-block;
        background: linear-gradient(135deg, #fff3cd 0%, #ffe69c 100%);
        color: #856404;
        padding: 4px 12px;
        border-radius: 16px;
        font-size: 11px;
        font-weight: 600;
        margin-left: 12px;
        border: 1px solid #ffc107;
    }
    
    /* Subtitle styling */
    .subtitle-text {
        font-size: 15px;
        color: #666;
        margin-bottom: 24px;
        line-height: 1.6;
    }
    </style>
    """, unsafe_allow_html=True)
    
    # Main header with improved typography
    st.markdown('<h2 class="section-header">🎯 Select a Game for Betting Analysis</h2>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle-text">Click on any game below to get AI-powered betting advice with odds, arbitrage opportunities, and confidence breakdowns.</p>', unsafe_allow_html=True)

    # Sort dates
    sorted_dates = sorted([k for k in matches_by_date.keys() if k != "upcoming"]) + (["upcoming"] if "upcoming" in matches_by_date else [])

    # If we have a preserved date, try to scroll to it (we'll highlight it instead)
    highlighted_date = st.session_state.preserved_selected_date if st.session_state.preserved_selected_date else None
    if highlighted_date and highlighted_date not in matches_by_date:
        highlighted_date = None  # Date no longer available

    for date_key in sorted_dates:
        date_info = matches_by_date[date_key]
        is_highlighted = highlighted_date == date_key
        
        # Enhanced date header with better styling
        if is_highlighted:
            st.markdown(
                f'<div class="date-header">📅 {date_info["display"]} <span class="recent-badge">Recently viewed</span></div>',
                unsafe_allow_html=True
            )
        else:
            st.markdown(f'<div class="date-header">📅 {date_info["display"]}</div>', unsafe_allow_html=True)
        
        # Display matches in a grid (2 columns) with enhanced card styling
        for i in range(0, len(date_info["events"]), 2):
            cols = st.columns(2, gap="medium")
            for j, col in enumerate(cols):
                if i + j < len(date_info["events"]):
                    event = date_info["events"][i + j]
                    with col:
                        home = event.get("home_team", "TBD")
                        away = event.get("away_team", "TBD")
                        commence_time = event.get("commence_time", "")
                        
                        # Format time with better formatting
                        time_display = ""
                        if commence_time:
                            try:
                                dt_obj = dt.datetime.fromisoformat(commence_time.replace("Z", "+00:00"))
                                time_display = dt_obj.strftime("%I:%M %p")
                            except Exception:
                                pass
                        
                        # Create clickable match card
                        event_id = event.get("id", "")
                        
                        # Enhanced match card with card-like styling
                        st.markdown('<div class="match-card">', unsafe_allow_html=True)
                        
                        # Team names with improved typography
                        col1, col2, col3 = st.columns([2.2, 1.2, 2.2], gap="small")
                        
                        with col1:
                            st.markdown(
                                f'<p class="team-name team-away">{away}</p>',
                                unsafe_allow_html=True
                            )
                            st.markdown('<p class="team-label">Away</p>', unsafe_allow_html=True)
                        
                        with col2:
                            st.markdown('<p class="vs-separator">VS</p>', unsafe_allow_html=True)
                            if time_display:
                                st.markdown(
                                    f'<div style="text-align: center;"><span class="time-badge">⏰ {time_display}</span></div>',
                                    unsafe_allow_html=True
                                )
                        
                        with col3:
                            st.markdown(
                                f'<p class="team-name team-home">{home}</p>',
                                unsafe_allow_html=True
                            )
                            st.markdown('<p class="team-label">Home</p>', unsafe_allow_html=True)
                        
                        st.markdown('</div>', unsafe_allow_html=True)
                        
                        # Button to navigate to match analysis with better spacing
                        button_text = f"🎯 Analyze Match"
                        if st.button(button_text, key=f"match_{event_id}", use_container_width=True, type="primary"):
                            st.session_state.selected_event_id = event_id
                            st.session_state.view_mode = "match_analysis"
                            # Preserve the date for when we come back
                            st.session_state.preserved_selected_date = date_key
                            st.rerun()
        
        # Subtle separator between date groups
        if date_key != sorted_dates[-1]:  # Don't add separator after last date
            st.markdown('<div style="margin: 24px 0; border-top: 1px solid #e8e8e8;"></div>', unsafe_allow_html=True)
    
    # Clear preserved date after displaying (so it only highlights once)
    if highlighted_date:
        st.session_state.preserved_selected_date = None