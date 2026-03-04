# AM42 - Food Review Sentiment Classification

## Model
**Logistic Regression** (sklearn)
- max_iter: 1000
- random_state: 42

## Task
3-class sentiment classification on Bangladeshi food reviews.
| Label | Class    | Original Rating |
|-------|----------|-----------------|
| 0     | Negative | 1-2             |
| 1     | Neutral  | 3               |
| 2     | Positive | 4-5             |

## Workflow
Called when a new review is submitted. The sentiment prediction is stored in the database along with the review.

## Input Format
- **Triggered on:** Review creation (before storing to database)
- **Type:** String (review comment text)
- **Vectorization:** TF-IDF (max_features=5000)
- **Example:** `"Biryani ta oshadharon chilo!"`

## Output Format (stored to Database)
- **sentiment_label:** Integer (0, 1, or 2)
- **sentiment_scores:** Array of 3 floats (Negative, Neutral, Positive)

**Fields to add to Review table:**
```sql
sentiment_label INT,
sentiment_score_negative FLOAT,
sentiment_score_neutral FLOAT,
sentiment_score_positive FLOAT
```

## IDE
VS Code
