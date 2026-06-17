import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib
import time
import numpy as np

print("=" * 70)
print("ALGORITHM COMPARISON AND ANALYSIS")
print("=" * 70)

# Load dataset
print("\nLoading dataset...")
df = pd.read_csv("data/spam.csv")

# Prepare data
X = df['message']
y = df['label'].apply(lambda x: 1 if x == 'spam' else 0)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Vectorize text
print("Extracting TF-IDF features...")
vectorizer = TfidfVectorizer(max_features=5000, stop_words='english', ngram_range=(1, 2))
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

n_features = X_train_tfidf.shape[1]
print(f"Features extracted: {n_features}")

# Dictionary to store comparison data
comparison_results = {}

# 1. MULTINOMIAL NAIVE BAYES
print(f"\n{'='*70}")
print("MULTINOMIAL NAIVE BAYES")
print(f"{'='*70}")

start_train = time.time()
model_nb = MultinomialNB()
model_nb.fit(X_train_tfidf, y_train)
train_time_nb = time.time() - start_train

start_pred = time.time()
y_pred_nb = model_nb.predict(X_test_tfidf)
pred_time_nb = time.time() - start_pred

acc_nb = accuracy_score(y_test, y_pred_nb)
prec_nb = precision_score(y_test, y_pred_nb)
rec_nb = recall_score(y_test, y_pred_nb)
f1_nb = f1_score(y_test, y_pred_nb)

print(f"Accuracy:           {acc_nb:.4f}")
print(f"Precision:          {prec_nb:.4f}")
print(f"Recall:             {rec_nb:.4f}")
print(f"F1-Score:           {f1_nb:.4f}")
print(f"Training Time:      {train_time_nb:.6f} seconds")
print(f"Prediction Time:    {pred_time_nb:.6f} seconds")
print(f"Time Complexity:    O(n*d)")
print(f"Space Complexity:   Low")
print(f"Advantages:         Fast, probabilistic, good with text, interpretable")
print(f"Disadvantages:      Assumes feature independence, may underfit complex patterns")

comparison_results['Multinomial Naive Bayes'] = {
    'accuracy': round(acc_nb, 4),
    'precision': round(prec_nb, 4),
    'recall': round(rec_nb, 4),
    'f1_score': round(f1_nb, 4),
    'training_time': round(train_time_nb, 6),
    'prediction_time': round(pred_time_nb, 6),
    'time_complexity': 'O(n*d)',
    'space_complexity': 'Low',
    'advantages': 'Fast, probabilistic, good with text, interpretable',
    'disadvantages': 'Assumes feature independence, may underfit complex patterns'
}

# 2. LOGISTIC REGRESSION
print(f"\n{'='*70}")
print("LOGISTIC REGRESSION")
print(f"{'='*70}")

start_train = time.time()
model_lr = LogisticRegression(max_iter=1000, random_state=42)
model_lr.fit(X_train_tfidf, y_train)
train_time_lr = time.time() - start_train

start_pred = time.time()
y_pred_lr = model_lr.predict(X_test_tfidf)
pred_time_lr = time.time() - start_pred

acc_lr = accuracy_score(y_test, y_pred_lr)
prec_lr = precision_score(y_test, y_pred_lr)
rec_lr = recall_score(y_test, y_pred_lr)
f1_lr = f1_score(y_test, y_pred_lr)

print(f"Accuracy:           {acc_lr:.4f}")
print(f"Precision:          {prec_lr:.4f}")
print(f"Recall:             {rec_lr:.4f}")
print(f"F1-Score:           {f1_lr:.4f}")
print(f"Training Time:      {train_time_lr:.6f} seconds")
print(f"Prediction Time:    {pred_time_lr:.6f} seconds")
print(f"Time Complexity:    O(i*n*d)")
print(f"Space Complexity:   Moderate")
print(f"Advantages:         Excellent balance, interpretable, fast prediction, probabilistic")
print(f"Disadvantages:      Sensitive to feature scaling, may need regularization tuning")

comparison_results['Logistic Regression'] = {
    'accuracy': round(acc_lr, 4),
    'precision': round(prec_lr, 4),
    'recall': round(rec_lr, 4),
    'f1_score': round(f1_lr, 4),
    'training_time': round(train_time_lr, 6),
    'prediction_time': round(pred_time_lr, 6),
    'time_complexity': 'O(i*n*d)',
    'space_complexity': 'Moderate',
    'advantages': 'Excellent balance, interpretable, fast prediction, probabilistic',
    'disadvantages': 'Sensitive to feature scaling, may need regularization tuning'
}

# 3. LINEAR SVM
print(f"\n{'='*70}")
print("LINEAR SVM")
print(f"{'='*70}")

start_train = time.time()
model_svm = LinearSVC(max_iter=2000, random_state=42)
model_svm.fit(X_train_tfidf, y_train)
train_time_svm = time.time() - start_train

start_pred = time.time()
y_pred_svm = model_svm.predict(X_test_tfidf)
pred_time_svm = time.time() - start_pred

acc_svm = accuracy_score(y_test, y_pred_svm)
prec_svm = precision_score(y_test, y_pred_svm)
rec_svm = recall_score(y_test, y_pred_svm)
f1_svm = f1_score(y_test, y_pred_svm)

print(f"Accuracy:           {acc_svm:.4f}")
print(f"Precision:          {prec_svm:.4f}")
print(f"Recall:             {rec_svm:.4f}")
print(f"F1-Score:           {f1_svm:.4f}")
print(f"Training Time:      {train_time_svm:.6f} seconds")
print(f"Prediction Time:    {pred_time_svm:.6f} seconds")
print(f"Time Complexity:    O(i*n*d)")
print(f"Space Complexity:   Moderate to High")
print(f"Advantages:         High accuracy, effective in high dimensions, memory efficient")
print(f"Disadvantages:      Less interpretable, slower for large datasets, hard to tune")

comparison_results['Linear SVM'] = {
    'accuracy': round(acc_svm, 4),
    'precision': round(prec_svm, 4),
    'recall': round(rec_svm, 4),
    'f1_score': round(f1_svm, 4),
    'training_time': round(train_time_svm, 6),
    'prediction_time': round(pred_time_svm, 6),
    'time_complexity': 'O(i*n*d)',
    'space_complexity': 'Moderate to High',
    'advantages': 'High accuracy, effective in high dimensions, memory efficient',
    'disadvantages': 'Less interpretable, slower for large datasets, hard to tune'
}

# Find best model
print(f"\n{'='*70}")
print("SUMMARY AND RECOMMENDATION")
print(f"{'='*70}")

best_f1 = max(comparison_results.items(), key=lambda x: x[1]['f1_score'])
print(f"\nBest F1-Score: {best_f1[0]} ({best_f1[1]['f1_score']})")

best_accuracy = max(comparison_results.items(), key=lambda x: x[1]['accuracy'])
print(f"Best Accuracy: {best_accuracy[0]} ({best_accuracy[1]['accuracy']})")

fastest = min(comparison_results.items(), key=lambda x: x[1]['training_time'])
print(f"Fastest Training: {fastest[0]} ({fastest[1]['training_time']:.6f}s)")

print(f"\n{'RECOMMENDATION':-^70}")
print("""
For this SPAM DETECTION project, we recommend:

✓ LOGISTIC REGRESSION (Primary)
  - Excellent balance of accuracy and speed
  - Interpretable results for understanding spam patterns
  - Fast prediction time for real-time detection
  - Probabilistic output for confidence scoring

✓ MULTINOMIAL NAIVE BAYES (Alternative)
  - Fastest training and prediction
  - Good for quick deployment
  - Very interpretable
  - Excellent for text classification

⚠ LINEAR SVM (Backup)
  - Highest accuracy in some cases
  - More complex tuning required
  - Slower training time
  - Consider for production after benchmarking
""")

# Save comparison data
with open("comparison_data.txt", "w") as f:
    f.write(str(comparison_results))

print(f"\n✓ Comparison data saved to: comparison_data.txt")
print(f"{'='*70}")
print("Ready to launch web application!")
print("Run: uvicorn app:app --reload")
print(f"{'='*70}")
