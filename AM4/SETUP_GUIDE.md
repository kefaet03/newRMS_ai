# Step-by-Step Setup Guide

This guide explains how to set up and run the **Review Analyzer** from scratch.

---

## 🔧 LLM API Used

| Property | Value |
|----------|-------|
| **Provider** | Google Gemini |
| **Model** | `gemini-1.5-flash` |
| **API Endpoint** | `https://generativelanguage.googleapis.com/` |
| **Python Library** | `google-generativeai` (official) |
| **Cost** | **FREE** (15 requests/minute, 1500 requests/day) |

Get your **FREE API key** at: https://aistudio.google.com/app/apikey

---

## 📋 Step-by-Step Setup

### Step 1: Open Terminal in VS Code

Press `` Ctrl+` `` or go to `Terminal > New Terminal`.

---

### Step 2: Navigate to the AM4 folder

```powershell
cd "e:\He_is_enough03 X UniqoXTech X Dreams\Click_here\Academic\CSE 4100\AM4"
```

---

### Step 3: Create a Virtual Environment

```powershell
python -m venv venv
```

This creates a folder called `venv` with an isolated Python environment.

---

### Step 4: Activate the Virtual Environment

```powershell
.\venv\Scripts\Activate
```

You should see `(venv)` at the start of your terminal prompt.

---

### Step 5: Install Required Packages

```powershell
pip install -r requirements.txt
```

This installs:
- `google-generativeai` - for calling the Gemini API (FREE)
- `pydantic` - for data validation

---

### Step 6: Get Your FREE Gemini API Key

1. Go to: https://aistudio.google.com/app/apikey
2. Click **"Create API Key"**
3. Copy the key (starts with `AIza...`)

---

### Step 7: Set Your Gemini API Key

```powershell
$env:GEMINI_API_KEY = "AIza-your-actual-api-key-here"
```

Replace `AIza-your-actual-api-key-here` with your real API key.

> ⚠️ **Important**: This only lasts for the current terminal session. You'll need to set it again if you close the terminal.

---

### Step 8: Run the Demo

```powershell
python run_demo.py
```

---

## ✅ Expected Output

You should see something like:

```
============================================================
RESTAURANT REVIEW ANALYZER - DEMO
============================================================

📝 INPUT: 30 reviews

Sample reviews:
  1. ok
  2. Nice
  3. The burger was cold and fries were too salty.
  4. Loved the ambience and staff were friendly!
  5. Pizza was burnt on the edges and tasted bland.
  ... and 25 more

------------------------------------------------------------
🔄 Processing...
------------------------------------------------------------

📊 RESULT:

{
  "total_reviews": 30,
  "kept_reviews": 18,
  "ignored_reviews": 12,
  "complaints": [
    {
      "item": "burger",
      "issue": "cold",
      "category": "temperature"
    },
    {
      "item": "fries",
      "issue": "too salty",
      "category": "taste"
    },
    ...
  ],
  "debug": {
    "prefilter_reasons": {
      "too_short": 5,
      "no_negative_keywords": 7
    }
  }
}

============================================================
SUMMARY
============================================================
Total reviews:   30
Kept (analyzed): 18
Ignored:         12
Complaints found: 15

🔴 COMPLAINTS EXTRACTED:
  • burger: cold [temperature]
  • fries: too salty [taste]
  • pizza: burnt [cooking]
  ...
```

---

## 📁 Project Structure

```
AM4/
├── run_demo.py          # ← Run this file!
├── requirements.txt     # Dependencies
├── SETUP_GUIDE.md       # This guide
└── src/
    ├── __init__.py
    ├── models.py        # Data models (Complaint, AnalyzeResponse)
    ├── prefilter.py     # Pre-filter rules (skip short/generic reviews)
    ├── llm_client.py    # Gemini API integration (FREE)
    └── analyzer.py      # Main analysis function
```

---

## 🔄 How It Works

### 1. Pre-Filter (No LLM, saves cost)

Before calling the LLM, reviews are filtered:

| Rule | Example | Action |
|------|---------|--------|
| Too short (< 10 chars) | `"ok"`, `"nice"` | Skip |
| Generic praise | `"good"`, `"awesome"` | Skip |
| No negative keywords | `"Loved the place!"` | Skip |

### 2. LLM Extraction

Remaining reviews are sent to **Google Gemini** (FREE) with this prompt:

```
You are a restaurant review analyzer.
Extract ONLY complaints about food items.
Ignore positive feedback.
Output a JSON list with: item, issue, category
```

### 3. Output

Returns structured JSON with:
- Each food item mentioned
- The specific issue
- Category (temperature/taste/cooking/service/hygiene/other)

---

## ❓ Troubleshooting

### "GEMINI_API_KEY not set"

Make sure you ran:
```powershell
$env:GEMINI_API_KEY = "your-key-here"
```

### "ModuleNotFoundError: No module named 'google.generativeai'"

Run:
```powershell
pip install -r requirements.txt
```

### "ResourceExhausted" or "Quota exceeded"

You've hit the free tier limit. Wait a minute and try again, or wait until tomorrow (1500 requests/day).

---

## 💰 Cost

**FREE!** Using `gemini-1.5-flash`:
- 15 requests per minute
- 1,500 requests per day
- No credit card required

For 30 reviews: **$0.00** per analysis run.
