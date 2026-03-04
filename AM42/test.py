"""
Test script to load Logistic Regression model and make predictions
"""

import joblib
import os

# Paths
models_dir = os.path.join(os.path.dirname(__file__), 'saved_models')
lr_model_path = os.path.join(models_dir, 'logistic_regression.pkl')
vectorizer_path = os.path.join(models_dir, 'tfidf_vectorizer.pkl')

# Label mapping
label_names = {0: 'Negative', 1: 'Neutral', 2: 'Positive'}

# Load model and vectorizer
print("Loading Logistic Regression model...")
lr_model = joblib.load(lr_model_path)
print("Loading TF-IDF vectorizer...")
vectorizer = joblib.load(vectorizer_path)

print("\n" + "="*50)
print("MODEL LOADED SUCCESSFULLY!")
print("="*50)

# Test with random inputs
test_reviews = [
    "Place ta onek noisy, properly kotha bola jay na.",
    "Pani puri ekdom fresh, pani ta darun.",
    "Set menu price onek beshi, value for money na.",
    "Ilish maach ta fresh chilo na, ektu gondho chilo.",
    "Khichuri ta ekdom home made feel, khub valo.",
    "Staff ra helpful, but order ektu vul niye asche.",
    "Cold coffee ta beshi misti, sugar kom dile valo hoto."
]

print("\n" + "="*50)
print("TESTING WITH SAMPLE REVIEWS")
print("="*50)

for review in test_reviews:
    # Transform the review using the vectorizer
    review_tfidf = vectorizer.transform([review])
    
    # Predict
    prediction = lr_model.predict(review_tfidf)[0]
    
    # Get prediction probabilities if available
    if hasattr(lr_model, 'predict_proba'):
        probabilities = lr_model.predict_proba(review_tfidf)[0]
        prob_str = f" (Neg: {probabilities[0]:.2f}, Neu: {probabilities[1]:.2f}, Pos: {probabilities[2]:.2f})"
    else:
        prob_str = ""
    
    print(f"\nReview: \"{review[:50]}...\"" if len(review) > 50 else f"\nReview: \"{review}\"")
    print(f"Prediction: {label_names[prediction]}{prob_str}")

print("\n" + "="*50)
print("TEST COMPLETE!")
print("="*50)
