# DistilBERT Rating Prediction Model

## Model Overview

This model predicts customer review ratings (1-5 stars) from preprocessed review text. It is a fine-tuned DistilBERT model trained on the Food Review Dataset of Bangladesh.

## Model Files

The saved model contains the following files:

| File | Description |
|------|-------------|
| `config.json` | Model configuration |
| `model.safetensors` | Model weights |
| `tokenizer_config.json` | Tokenizer configuration |
| `vocab.txt` | Vocabulary file |
| `special_tokens_map.json` | Special tokens mapping |
| `label_mapping.json` | Output label to rating mapping |

---

## Input Format

### Text Input
- **Type**: String
- **Content**: Preprocessed customer review text
- **Language**: English/Bengali (mixed)
- **Max Length**: 256 tokens (longer texts will be truncated)

### Preprocessing Requirements
The input text should be preprocessed (lowercased, cleaned). Raw review text can also work but may have slightly reduced accuracy.

### Example Input
```
"food was amazing loved the biryani great taste"
```

---

## Output Format

### Model Raw Output
- **Type**: Tensor of shape `[1, 5]`
- **Content**: Logits for each class (indices 0-4)

### Predicted Class
- **Type**: Integer (0-4)
- **Mapping to Rating**:

| Model Output | Rating |
|--------------|--------|
| 0 | 1 star |
| 1 | 2 stars |
| 2 | 3 stars |
| 3 | 4 stars |
| 4 | 5 stars |

### Example Output
```python
# Raw logits: tensor([[-1.2, -0.5, 0.1, 0.8, 2.3]])
# Predicted class: 4
# Final rating: 5 stars
```

---

## Usage Example

```python
import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification

# Load model and tokenizer
model_path = "distilbert_rating_model"
tokenizer = DistilBertTokenizer.from_pretrained(model_path)
model = DistilBertForSequenceClassification.from_pretrained(model_path)
model.eval()

# Prepare input
text = "food was amazing loved the biryani great taste"
inputs = tokenizer(
    text,
    add_special_tokens=True,
    max_length=256,
    padding='max_length',
    truncation=True,
    return_tensors='pt'
)

# Predict
with torch.no_grad():
    outputs = model(**inputs)
    logits = outputs.logits
    predicted_class = torch.argmax(logits, dim=1).item()

# Convert to rating (1-5)
rating = predicted_class + 1
print(f"Predicted Rating: {rating} stars")
```

---

## Batch Inference Example

```python
import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification

model_path = "distilbert_rating_model"
tokenizer = DistilBertTokenizer.from_pretrained(model_path)
model = DistilBertForSequenceClassification.from_pretrained(model_path)
model.eval()

# Multiple reviews
reviews = [
    "terrible food never going back",
    "average experience nothing special",
    "excellent service and delicious food highly recommend"
]

# Tokenize batch
inputs = tokenizer(
    reviews,
    add_special_tokens=True,
    max_length=256,
    padding='max_length',
    truncation=True,
    return_tensors='pt'
)

# Predict batch
with torch.no_grad():
    outputs = model(**inputs)
    predictions = torch.argmax(outputs.logits, dim=1).tolist()

# Convert to ratings
ratings = [p + 1 for p in predictions]
for review, rating in zip(reviews, ratings):
    print(f"Review: {review[:50]}... -> {rating} stars")
```

---

## API Integration Example

```python
from flask import Flask, request, jsonify
import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification

app = Flask(__name__)

# Load model once at startup
model_path = "distilbert_rating_model"
tokenizer = DistilBertTokenizer.from_pretrained(model_path)
model = DistilBertForSequenceClassification.from_pretrained(model_path)
model.eval()

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    text = data.get('review', '')
    
    inputs = tokenizer(
        text,
        add_special_tokens=True,
        max_length=256,
        padding='max_length',
        truncation=True,
        return_tensors='pt'
    )
    
    with torch.no_grad():
        outputs = model(**inputs)
        predicted_class = torch.argmax(outputs.logits, dim=1).item()
    
    rating = predicted_class + 1
    
    return jsonify({
        'review': text,
        'predicted_rating': rating,
        'confidence': torch.softmax(outputs.logits, dim=1).max().item()
    })
```

### API Request/Response

**Request:**
```json
POST /predict
Content-Type: application/json

{
    "review": "food was amazing loved the biryani great taste"
}
```

**Response:**
```json
{
    "review": "food was amazing loved the biryani great taste",
    "predicted_rating": 5,
    "confidence": 0.87
}
```

---

## Model Training Details

| Parameter | Value |
|-----------|-------|
| Base Model | distilbert-base-uncased |
| Max Sequence Length | 256 |
| Batch Size | 16 |
| Epochs | 3 |
| Learning Rate | 2e-5 |
| Train/Test Split | 75% / 25% |
| Dataset Balancing | Ratings 1 and 5 limited to 5000 samples each |

---

## Requirements

```
torch>=2.0.0
transformers>=4.30.0
```

---

## Notes

1. The model expects preprocessed text but can handle raw text with slightly reduced accuracy
2. GPU is recommended for batch inference but CPU works for single predictions
3. The model outputs 5 classes (0-4) which map to ratings 1-5
4. Check `label_mapping.json` for the exact mapping used during training
