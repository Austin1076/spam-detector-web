import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib
import time

print("=" * 60)
print("SPAM DETECTION MODEL TRAINING")
print("=" * 60)

# Load dataset
print("\nLoading dataset...")
df = pd.read_csv("data/spam.csv")
print(f"Dataset loaded: {len(df)} messages")
print(f"  - Label distribution:\n{df['label'].value_counts()}")

# Prepare data
X = df['message']
y = df['label'].apply(lambda x: 1 if x == 'spam' else 0)

print(f"\nPreparing data...")
print(f"  - Total samples: {len(X)}")
print(f"  - Spam messages: {sum(y)}")
print(f"  - Ham messages: {len(y) - sum(y)}")

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nSplit data:")
print(f"  - Training set: {len(X_train)} messages")
print(f"  - Test set: {len(X_test)} messages")

# Vectorize text
print(f"\nExtracting TF-IDF features...")
vectorizer = TfidfVectorizer(max_features=5000, stop_words='english', ngram_range=(1, 2))
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)
print(f"  - Features extracted: {X_train_tfidf.shape[1]}")

# Train Multinomial Naive Bayes
print(f"\n{'='*60}")
print("TRAINING: Multinomial Naive Bayes")
print(f"{'='*60}")
start_time = time.time()
model_nb = MultinomialNB()
model_nb.fit(X_train_tfidf, y_train)
train_time_nb = time.time() - start_time

y_pred_nb = model_nb.predict(X_test_tfidf)
acc_nb = accuracy_score(y_test, y_pred_nb)
prec_nb = precision_score(y_test, y_pred_nb)
rec_nb = recall_score(y_test, y_pred_nb)
f1_nb = f1_score(y_test, y_pred_nb)

print(f"Training time: {train_time_nb:.4f} seconds")
print(f"Accuracy:  {acc_nb:.4f}")
print(f"Precision: {prec_nb:.4f}")
print(f"Recall:    {rec_nb:.4f}")
print(f"F1-Score:  {f1_nb:.4f}")

# Train Logistic Regression
print(f"\n{'='*60}")
print("TRAINING: Logistic Regression")
print(f"{'='*60}")
start_time = time.time()
model_lr = LogisticRegression(max_iter=1000, random_state=42)
model_lr.fit(X_train_tfidf, y_train)
train_time_lr = time.time() - start_time

y_pred_lr = model_lr.predict(X_test_tfidf)
acc_lr = accuracy_score(y_test, y_pred_lr)
prec_lr = precision_score(y_test, y_pred_lr)
rec_lr = recall_score(y_test, y_pred_lr)
f1_lr = f1_score(y_test, y_pred_lr)

print(f"Training time: {train_time_lr:.4f} seconds")
print(f"Accuracy:  {acc_lr:.4f}")
print(f"Precision: {prec_lr:.4f}")
print(f"Recall:    {rec_lr:.4f}")
print(f"F1-Score:  {f1_lr:.4f}")

# Train Linear SVM
print(f"\n{'='*60}")
print("TRAINING: Linear SVM")
print(f"{'='*60}")
start_time = time.time()
model_svm = LinearSVC(max_iter=2000, random_state=42)
model_svm.fit(X_train_tfidf, y_train)
train_time_svm = time.time() - start_time

y_pred_svm = model_svm.predict(X_test_tfidf)
acc_svm = accuracy_score(y_test, y_pred_svm)
prec_svm = precision_score(y_test, y_pred_svm)
rec_svm = recall_score(y_test, y_pred_svm)
f1_svm = f1_score(y_test, y_pred_svm)

print(f"Training time: {train_time_svm:.4f} seconds")
print(f"Accuracy:  {acc_svm:.4f}")
print(f"Precision: {prec_svm:.4f}")
print(f"Recall:    {rec_svm:.4f}")
print(f"F1-Score:  {f1_svm:.4f}")

# Save models
print(f"\n{'='*60}")
print("SAVING MODELS")
print(f"{'='*60}")
joblib.dump(vectorizer, "vectorizer.pkl")
print("✓ Vectorizer saved: vectorizer.pkl")

joblib.dump(model_nb, "spam_model_nb.pkl")
print("✓ Naive Bayes model saved: spam_model_nb.pkl")

joblib.dump(model_lr, "spam_model_lr.pkl")
print("✓ Logistic Regression model saved: spam_model_lr.pkl")

joblib.dump(model_svm, "spam_model_svm.pkl")
print("✓ Linear SVM model saved: spam_model_svm.pkl")

print(f"\n{'='*60}")
print("TRAINING COMPLETE")
print(f"{'='*60}")
print("\nNext step: Run 'python compare_models.py' to generate comparison report")
