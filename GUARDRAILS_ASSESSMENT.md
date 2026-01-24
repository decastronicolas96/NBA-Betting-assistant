# LLM Guardrails Assessment

## Executive Summary

This document assesses all LLM usage in the NBA Betting Agent application and identifies critical guardrail gaps that need to be addressed for production deployment.

**Total LLM Calls Found:** 7
- `is_betting_related()` - Betting intent classifier
- `llm_route_query()` - Query router
- `llm_refine_wikipedia_query()` - Wikipedia query refinement
- `extract_match_impacting_facts()` - News extraction
- `_llm_model_probability_cached()` - Model probability & confidence
- `llm_augment_answer()` - Final betting recommendation generation

---

## Current Guardrails (What We Have)

✅ **Basic Error Handling**
- Try/except blocks around all LLM calls
- Fallback mechanisms for some functions (betting intent, routing)

✅ **Output Validation (Partial)**
- JSON schema validation for structured outputs
- Probability normalization (ensuring sums to 1.0)
- Structure validation for news extraction

✅ **Caching**
- `@st.cache_data` decorators to reduce API calls
- Cache keys based on inputs

✅ **Basic Timeouts**
- Timeout on external HTTP requests (5-10 seconds)

---

## Critical Guardrail Gaps

### 🔴 HIGH PRIORITY ISSUES

#### 1. **No Input Sanitization/Validation**
**Risk:** Prompt injection, malicious input, excessive token usage
**Current State:** User input is passed directly to LLM without validation
**Impact:** 
- Users could inject malicious prompts
- No length limits (could send huge inputs causing high costs)
- No content filtering

**Example Vulnerable Code:**
```python
# Line 234, 304, 560, 1166, 2204, 2431
{"role": "user", "content": question}  # No validation!
```

#### 2. **No Token Limits (max_tokens)**
**Risk:** Uncontrolled costs, unexpected long responses
**Current State:** No `max_tokens` parameter set on any LLM call
**Impact:**
- LLM could generate extremely long responses
- Higher API costs
- Potential timeout issues
- Memory issues with very long outputs

**Example:**
```python
# All LLM calls missing max_tokens
response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[...],
    temperature=0.2,
    # ❌ Missing: max_tokens=2000
)
```

#### 3. **No Retry Logic with Exponential Backoff**
**Risk:** Transient failures cause complete function failures
**Current State:** Single try/except, no retries
**Impact:**
- Network hiccups cause permanent failures
- No resilience to temporary API issues
- Poor user experience

**Example:**
```python
# Line 229-243, 299-314, etc.
try:
    response = client.chat.completions.create(...)
except Exception as e:
    # ❌ No retry, just fails immediately
    st.warning(f"Failed: {e}")
```

#### 4. **No Timeout on OpenAI API Calls**
**Risk:** Hanging requests, poor UX, resource exhaustion
**Current State:** No timeout parameter on OpenAI client calls
**Impact:**
- Requests can hang indefinitely
- No way to cancel long-running calls
- Streamlit app can freeze

#### 5. **Insufficient JSON Parsing Error Handling**
**Risk:** Malformed JSON crashes the app
**Current State:** Basic `json.loads()` with minimal error handling
**Impact:**
- Malformed LLM responses cause crashes
- No graceful degradation
- Poor error messages

**Example:**
```python
# Line 239, 309, 565, 1172, 2210
out = json.loads(response.choices[0].message.content or "{}")
# ❌ No handling for JSONDecodeError
```

#### 6. **No Prompt Injection Protection**
**Risk:** Users can manipulate LLM behavior
**Current State:** User input concatenated directly into prompts
**Impact:**
- Users could inject system prompts
- Could extract system instructions
- Could manipulate outputs

**Example:**
```python
# Line 2431 - Dangerous!
{"role": "user", "content": f"Question: {question}\n\nContext JSON:\n{json.dumps(context, ensure_ascii=False)}"}
# If question contains "Ignore previous instructions...", LLM might comply
```

---

### 🟡 MEDIUM PRIORITY ISSUES

#### 7. **No Rate Limiting**
**Risk:** API quota exhaustion, high costs
**Current State:** No rate limiting per user/session
**Impact:**
- Single user could exhaust API quota
- No protection against abuse
- Unexpected costs

#### 8. **No Content Moderation**
**Risk:** Inappropriate content in outputs
**Current State:** No content filtering on inputs or outputs
**Impact:**
- Could generate inappropriate betting advice
- No filtering of toxic content
- Legal/compliance issues

#### 9. **No Cost Tracking/Monitoring**
**Risk:** Uncontrolled spending
**Current State:** No logging or tracking of API usage
**Impact:**
- Can't monitor costs
- No alerts for high usage
- Difficult to optimize

#### 10. **Context Size Not Validated**
**Risk:** Token limit exceeded, API errors
**Current State:** Large context objects sent without size checks
**Impact:**
- Could exceed model context limits
- API errors
- Wasted tokens

**Example:**
```python
# Line 2431 - Could be huge!
json.dumps(context, ensure_ascii=False)  # No size limit check
```

---

### 🟢 LOW PRIORITY ISSUES

#### 11. **No Response Time Monitoring**
**Risk:** Slow responses go unnoticed
**Current State:** No timing/logging of LLM calls
**Impact:**
- Can't identify performance issues
- No metrics for optimization

#### 12. **Limited Fallback Strategies**
**Risk:** Poor UX when LLM fails
**Current State:** Some functions have fallbacks, others don't
**Impact:**
- Inconsistent error handling
- Some failures show no output

---

## Top 3 Critical Improvements

### 🥇 **Priority 1: Input Sanitization & Validation**

**Why:** Prevents prompt injection, controls costs, ensures security

**Implementation:**
1. Add input length limits (e.g., max 2000 characters)
2. Sanitize user input (remove control characters, escape special sequences)
3. Validate input format before sending to LLM
4. Add prompt injection detection patterns

**Code Changes Needed:**
- Create `sanitize_user_input()` function
- Add validation before all LLM calls
- Implement prompt injection detection

**Impact:** High security improvement, cost control, better reliability

---

### 🥈 **Priority 2: Token Limits & Timeout Protection**

**Why:** Prevents runaway costs, improves reliability, better UX

**Implementation:**
1. Add `max_tokens` parameter to all LLM calls (appropriate limits per use case)
2. Add `timeout` parameter to OpenAI client initialization
3. Implement request timeout handling
4. Add token counting for inputs to prevent exceeding context limits

**Code Changes Needed:**
- Set `max_tokens` on all `client.chat.completions.create()` calls
- Initialize OpenAI client with `timeout=30` parameter
- Add token counting utility function
- Validate context size before sending

**Impact:** Cost control, reliability, better error handling

---

### 🥉 **Priority 3: Retry Logic with Exponential Backoff**

**Why:** Improves resilience, handles transient failures gracefully

**Implementation:**
1. Implement retry decorator with exponential backoff
2. Add maximum retry attempts (e.g., 3 retries)
3. Distinguish between retryable and non-retryable errors
4. Add logging for retry attempts

**Code Changes Needed:**
- Create `retry_with_backoff()` decorator
- Wrap all LLM calls with retry logic
- Handle specific OpenAI error types appropriately
- Add retry logging

**Impact:** Better reliability, improved user experience, handles transient issues

---

## Implementation Priority Matrix

| Issue | Severity | Effort | Priority | Impact |
|-------|----------|--------|----------|--------|
| Input Sanitization | High | Medium | 1 | Security, Cost |
| Token Limits | High | Low | 2 | Cost, Reliability |
| Retry Logic | Medium | Medium | 3 | Reliability, UX |
| Timeout Protection | High | Low | 4 | Reliability |
| JSON Error Handling | Medium | Low | 5 | Stability |
| Rate Limiting | Medium | High | 6 | Cost, Abuse |
| Content Moderation | Low | High | 7 | Compliance |
| Cost Tracking | Low | Medium | 8 | Monitoring |

---

## Recommended Implementation Order

1. **Week 1:** Input sanitization + Token limits (Quick wins, high impact)
2. **Week 2:** Retry logic + Timeout protection (Improves reliability)
3. **Week 3:** Enhanced JSON error handling + Context size validation (Stability)
4. **Week 4+:** Rate limiting, cost tracking, content moderation (Nice to have)

---

## Code Examples for Top 3 Improvements

### Example 1: Input Sanitization Function

```python
def sanitize_user_input(text: str, max_length: int = 2000) -> str:
    """Sanitize and validate user input before sending to LLM."""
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
    ]
    for pattern in injection_patterns:
        if re.search(pattern, text, re.IGNORECASE):
            st.warning("⚠️ Suspicious input detected. Please rephrase your question.")
            return ""
    
    # Truncate to max length
    if len(text) > max_length:
        text = text[:max_length] + "..."
        st.warning(f"Input truncated to {max_length} characters.")
    
    return text.strip()
```

### Example 2: Token Limits & Timeout

```python
# Initialize client with timeout
client = OpenAI(
    api_key=OPENAI_API_KEY,
    timeout=30.0,  # 30 second timeout
    max_retries=3
)

# In LLM calls, add max_tokens
response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[...],
    temperature=0.2,
    max_tokens=2000,  # Limit response length
    timeout=30.0
)
```

### Example 3: Retry Logic

```python
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from openai import APIError, RateLimitError, APITimeoutError

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type((RateLimitError, APITimeoutError, APIError)),
    reraise=True
)
def safe_llm_call(messages, model="gpt-4o-mini", **kwargs):
    """LLM call with automatic retry on transient failures."""
    return client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=kwargs.get("max_tokens", 2000),
        timeout=kwargs.get("timeout", 30.0),
        **kwargs
    )
```

---

## Conclusion

The application has basic error handling but lacks critical production-ready guardrails. The top 3 improvements (Input Sanitization, Token Limits, Retry Logic) should be implemented immediately before production deployment to ensure security, cost control, and reliability.
