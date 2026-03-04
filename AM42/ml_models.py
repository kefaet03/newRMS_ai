"""
Machine Learning Models for Food Review Rating Prediction
Target: ratings_int
Input: preprocessed_text
Train/Test Split: 75% / 25%
"""

import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix

# Models
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier

# Load Dataset
print("Loading dataset...")
df = pd.read_excel(r'E:\He_is_enough03 X UniqoXTech X Dreams\Click_here\Academic\CSE 4100\AM42\Food Review Dataset of Bangladesh.xlsx')

# Prepare data
X = df['preprocessed_text'].fillna('')  # Input: preprocessed review text
y_original = df['ratings_int']  # Original ratings (1-5)

# Convert 5-class to 3-class sentiment
# 1-2 -> 0 (Negative)
# 3   -> 1 (Neutral)
# 4-5 -> 2 (Positive)
def map_rating_to_sentiment(rating):
    if rating in [1, 2]:
        return 0  # Negative
    elif rating == 3:
        return 1  # Neutral
    else:  # 4 or 5
        return 2  # Positive

y = y_original.apply(map_rating_to_sentiment)

# Create label mapping for display
label_names = {0: 'Negative', 1: 'Neutral', 2: 'Positive'}

print(f"Dataset shape: {df.shape}")
print(f"\nOriginal 5-class distribution:\n{y_original.value_counts().sort_index()}")
print(f"\nConverted 3-class distribution:")
for label, name in label_names.items():
    count = (y == label).sum()
    print(f"  {label} ({name}): {count}")

# Train-Test Split (75% train, 25% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
print(f"\nTrain size: {len(X_train)}, Test size: {len(X_test)}")

# Vectorize text using TF-IDF
print("\nVectorizing text with TF-IDF...")
vectorizer = TfidfVectorizer(max_features=5000)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Create models directory
models_dir = os.path.join(os.path.dirname(__file__), 'saved_models')
os.makedirs(models_dir, exist_ok=True)

# Save vectorizer
vectorizer_path = os.path.join(models_dir, 'tfidf_vectorizer.pkl')
joblib.dump(vectorizer, vectorizer_path)
print(f"Saved TF-IDF vectorizer to: {vectorizer_path}")

# Define models
models = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    # "SVM (Linear)": SVC(kernel='linear', random_state=42),
    # "Decision Tree": DecisionTreeClassifier(random_state=42),
    # "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    # "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
    # "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42)
}

# Store results
results = []

print("\n" + "="*80)
print("TRAINING AND EVALUATING MODELS")
print("="*80)

for name, model in models.items():
    print(f"\n{'='*40}")
    print(f"Model: {name}")
    print('='*40)
    
    # Train
    model.fit(X_train_tfidf, y_train)
    
    # Save model as .pkl
    model_filename = name.replace(' ', '_').replace('(', '').replace(')', '').lower() + '.pkl'
    model_path = os.path.join(models_dir, model_filename)
    joblib.dump(model, model_path)
    print(f"Saved model to: {model_path}")
    
    # Predict
    y_pred = model.predict(X_test_tfidf)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    
    # Store results
    results.append({
        'Model': name,
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1
    })
    
    # Print metrics
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Negative', 'Neutral', 'Positive'], zero_division=0))
    
    print("Confusion Matrix:")
    print("           Predicted")
    print("           Neg  Neu  Pos")
    cm = confusion_matrix(y_test, y_pred)
    print(f"Actual Neg {cm[0]}")
    print(f"       Neu {cm[1]}")
    print(f"       Pos {cm[2]}")

# Summary comparison table
print("\n" + "="*80)
print("RESULTS SUMMARY - MODEL COMPARISON")
print("="*80)

results_df = pd.DataFrame(results)
results_df = results_df.sort_values(by='F1-Score', ascending=False)
results_df.index = range(1, len(results_df) + 1)

# Format percentages
for col in ['Accuracy', 'Precision', 'Recall', 'F1-Score']:
    results_df[col] = results_df[col].apply(lambda x: f"{x:.4f}")

print(results_df.to_string())

# Best model
best_model = results_df.iloc[0]['Model']
print(f"\n{'='*80}")
print(f"BEST MODEL: {best_model}")
print("="*80)
