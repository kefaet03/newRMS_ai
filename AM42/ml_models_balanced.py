"""
Machine Learning Models for Food Review Rating Prediction (BALANCED DATASET)
Target: ratings_int
Input: preprocessed_text
Train/Test Split: 75% / 25%

Balancing: Limit ratings 1 and 5 to 5000 samples each
"""

import pandas as pd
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

print(f"Original dataset shape: {df.shape}")
print(f"Original target distribution:\n{df['ratings_int'].value_counts().sort_index()}")

# Balance dataset: Limit ratings 1 and 5 to 5000 samples each
print("\n" + "="*50)
print("BALANCING DATASET")
print("="*50)

df_rating_1 = df[df['ratings_int'] == 1].sample(n=5000, random_state=42)
df_rating_5 = df[df['ratings_int'] == 5].sample(n=5000, random_state=42)
df_other = df[df['ratings_int'].isin([2, 3, 4])]

# Combine balanced dataframes
df_balanced = pd.concat([df_rating_1, df_other, df_rating_5], ignore_index=True)

print(f"\nBalanced dataset shape: {df_balanced.shape}")
print(f"Balanced target distribution:\n{df_balanced['ratings_int'].value_counts().sort_index()}")

# Prepare data
X = df_balanced['preprocessed_text'].fillna('')  # Input: preprocessed review text
y = df_balanced['ratings_int']  # Target: ratings

# Train-Test Split (75% train, 25% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
print(f"\nTrain size: {len(X_train)}, Test size: {len(X_test)}")

# Vectorize text using TF-IDF
print("\nVectorizing text with TF-IDF...")
vectorizer = TfidfVectorizer(max_features=5000)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Define models
models = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "SVM (Linear)": SVC(kernel='linear', random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42)
}

# Store results
results = []

print("\n" + "="*80)
print("TRAINING AND EVALUATING MODELS (BALANCED DATASET)")
print("="*80)

for name, model in models.items():
    print(f"\n{'='*40}")
    print(f"Model: {name}")
    print('='*40)
    
    # Train
    model.fit(X_train_tfidf, y_train)
    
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
    print(classification_report(y_test, y_pred, zero_division=0))
    
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

# Summary comparison table
print("\n" + "="*80)
print("RESULTS SUMMARY - MODEL COMPARISON (BALANCED DATASET)")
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
