# AM4 - Restaurant Review Complaint

## Model
- **LLM**: `gemini-2.5-flash` (Google Gemini FREE tier)
- **Prefilter**: Skips reviews < 10 characters, Basic NLP tasks

## Input Format
```python
list[str]  # List of review strings
```

## Output Format
### JSON Output (`complaints_output.json`)
```json
{
  "summary": {
    "total_reviews": 50,
    "kept_reviews": 30,
    "ignored_reviews": 20,
    "total_complaints": 15,
    "processing_time_seconds": 2.34
  },
  "complaints_grouped": {
    "burger": {
      "cold": {
        "count": 4, 
        "category": "temperature"
        }
    }
  },
  "complaints_raw": [
    {"item": "burger", "issue": "cold", "category": "temperature"}
  ]
}
```

### Complaint Categories
`temperature` | `taste` | `quality` | `cooking` | `service` | `hygiene` | `other`

## Inference Time
~37.5 seconds for 50 reviews

## IDE
VS Code

