"""
DistilBERT Fine-tuning for Food Review Rating Prediction
Target: ratings_int (1-5)
Input: preprocessed_text
Train/Test Split: 75% / 25%
Dataset: Balanced (ratings 1 and 5 limited to 5000 each)
"""

import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification, get_linear_schedule_with_warmup
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import warnings
warnings.filterwarnings('ignore')

# Configuration
MODEL_NAME = 'distilbert-base-uncased'
MAX_LENGTH = 256
BATCH_SIZE = 16
EPOCHS = 3
LEARNING_RATE = 2e-5
SAVE_DIR = 'distilbert_rating_model'

# Check device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Load Dataset
print("\nLoading dataset...")
df = pd.read_excel(r'E:\He_is_enough03 X UniqoXTech X Dreams\Click_here\Academic\CSE 4100\AM42\Food Review Dataset of Bangladesh.xlsx')

print(f"Original dataset shape: {df.shape}")

# Balance dataset: Limit ratings 1 and 5 to 5000 samples each
print("\nBalancing dataset...")
df_rating_1 = df[df['ratings_int'] == 1].sample(n=5000, random_state=42)
df_rating_5 = df[df['ratings_int'] == 5].sample(n=5000, random_state=42)
df_other = df[df['ratings_int'].isin([2, 3, 4])]

df_balanced = pd.concat([df_rating_1, df_other, df_rating_5], ignore_index=True)
print(f"Balanced dataset shape: {df_balanced.shape}")
print(f"Balanced target distribution:\n{df_balanced['ratings_int'].value_counts().sort_index()}")

# Prepare data
X = df_balanced['preprocessed_text'].fillna('').tolist()
y = df_balanced['ratings_int'].tolist()

# Convert labels to 0-indexed (1-5 -> 0-4)
y = [label - 1 for label in y]
NUM_CLASSES = 5

# Train-Test Split (75% train, 25% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
print(f"\nTrain size: {len(X_train)}, Test size: {len(X_test)}")

# Load tokenizer
print(f"\nLoading tokenizer: {MODEL_NAME}")
tokenizer = DistilBertTokenizer.from_pretrained(MODEL_NAME)

# Custom Dataset class
class ReviewDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'label': torch.tensor(label, dtype=torch.long)
        }

# Create datasets and dataloaders
train_dataset = ReviewDataset(X_train, y_train, tokenizer, MAX_LENGTH)
test_dataset = ReviewDataset(X_test, y_test, tokenizer, MAX_LENGTH)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# Load model
print(f"\nLoading model: {MODEL_NAME}")
model = DistilBertForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=NUM_CLASSES
)
model.to(device)

# Optimizer and scheduler
optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)
total_steps = len(train_loader) * EPOCHS
scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=0,
    num_training_steps=total_steps
)

# Training function
def train_epoch(model, dataloader, optimizer, scheduler, device):
    model.train()
    total_loss = 0
    predictions = []
    true_labels = []
    
    for batch in dataloader:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['label'].to(device)
        
        optimizer.zero_grad()
        
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )
        
        loss = outputs.loss
        total_loss += loss.item()
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        
        preds = torch.argmax(outputs.logits, dim=1)
        predictions.extend(preds.cpu().numpy())
        true_labels.extend(labels.cpu().numpy())
    
    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(true_labels, predictions)
    
    return avg_loss, accuracy

# Evaluation function
def evaluate(model, dataloader, device):
    model.eval()
    total_loss = 0
    predictions = []
    true_labels = []
    
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)
            
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            
            total_loss += outputs.loss.item()
            
            preds = torch.argmax(outputs.logits, dim=1)
            predictions.extend(preds.cpu().numpy())
            true_labels.extend(labels.cpu().numpy())
    
    avg_loss = total_loss / len(dataloader)
    
    return avg_loss, predictions, true_labels

# Training loop
print("\n" + "="*60)
print("TRAINING DISTILBERT MODEL")
print("="*60)

for epoch in range(EPOCHS):
    print(f"\nEpoch {epoch + 1}/{EPOCHS}")
    print("-" * 30)
    
    train_loss, train_acc = train_epoch(model, train_loader, optimizer, scheduler, device)
    print(f"Train Loss: {train_loss:.4f}, Train Accuracy: {train_acc:.4f}")
    
    val_loss, val_preds, val_labels = evaluate(model, test_loader, device)
    val_acc = accuracy_score(val_labels, val_preds)
    print(f"Val Loss: {val_loss:.4f}, Val Accuracy: {val_acc:.4f}")

# Final evaluation
print("\n" + "="*60)
print("FINAL EVALUATION")
print("="*60)

test_loss, test_preds, test_labels = evaluate(model, test_loader, device)

# Convert back to 1-5 scale for reporting
test_preds_orig = [p + 1 for p in test_preds]
test_labels_orig = [l + 1 for l in test_labels]

accuracy = accuracy_score(test_labels, test_preds)
precision = precision_score(test_labels, test_preds, average='weighted', zero_division=0)
recall = recall_score(test_labels, test_preds, average='weighted', zero_division=0)
f1 = f1_score(test_labels, test_preds, average='weighted', zero_division=0)

print(f"\nAccuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-Score:  {f1:.4f}")

print("\nClassification Report:")
print(classification_report(test_labels_orig, test_preds_orig, zero_division=0))

# Save model and tokenizer
print("\n" + "="*60)
print(f"SAVING MODEL TO: {SAVE_DIR}")
print("="*60)

os.makedirs(SAVE_DIR, exist_ok=True)
model.save_pretrained(SAVE_DIR)
tokenizer.save_pretrained(SAVE_DIR)

# Save label mapping
label_mapping = {
    0: 1,
    1: 2,
    2: 3,
    3: 4,
    4: 5
}

import json
with open(os.path.join(SAVE_DIR, 'label_mapping.json'), 'w') as f:
    json.dump({
        'model_output_to_rating': label_mapping,
        'rating_to_model_output': {v: k for k, v in label_mapping.items()}
    }, f, indent=2)

print(f"\nModel saved successfully!")
print(f"Files in {SAVE_DIR}:")
for file in os.listdir(SAVE_DIR):
    print(f"  - {file}")

print("\n" + "="*60)
print("TRAINING COMPLETE")
print("="*60)
