# Spam Detector Web

A FastAPI-based spam detection web app that combines machine learning models with rule-based filtering to classify messages as spam or ham. The project includes model training, algorithm comparison, a web dashboard, and customizable spam keyword rules. [file:48][file:49][file:50]

## Features

- Spam/ham prediction through a FastAPI web interface. [file:48]
- Machine learning pipeline using TF-IDF with Multinomial Naive Bayes, Logistic Regression, and Linear SVM. [file:49][file:50]
- Rule-based spam scoring using suspicious URLs, keywords, digits, uppercase text, and punctuation. [file:48]
- SQLite storage for message logs and spam keywords. [file:48]
- Dashboard for viewing prediction history and basic statistics. [file:48]
- Model comparison script for evaluating algorithm performance. [file:49]

## Project Structure

```text
spam_detector_web/
├── app.py
├── train_model.py
├── compare_models.py
├── data/
│   └── spam.csv
├── static/
│   ├── script.js
│   └── style.css
├── templates/
│   ├── base.html
│   ├── comparison.html
│   ├── dashboard.html
│   ├── index.html
│   └── rules.html
```

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/Austin1076/spam-detector-web.git
   cd spam-detector-web
   ```

2. Create a virtual environment:
   ```bash
   python -m venv venv
   ```

3. Activate the virtual environment:
   - Windows:
     ```bash
     venv\Scripts\activate
     ```
   - Mac/Linux:
     ```bash
     source venv/bin/activate
     ```

4. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### 1. Train the models

```bash
python train_model.py
```

This script loads `data/spam.csv`, prepares TF-IDF features, trains three classifiers, evaluates them, and saves the trained vectorizer and model files. [file:50]

### 2. Compare algorithms

```bash
python compare_models.py
```

This script compares Multinomial Naive Bayes, Logistic Regression, and Linear SVM on the dataset and writes the results to `comparison_data.txt`. [file:49]

### 3. Run the web app

```bash
uvicorn app:app --reload
```

Then open:
```text
http://127.0.0.1:8000
```

The FastAPI app serves the main interface, dashboard, and spam rule management pages. [file:48]

## Tech Stack

- FastAPI for the backend web framework. [file:48]
- Jinja2 templates for server-rendered HTML pages. [file:48]
- scikit-learn for machine learning models and TF-IDF vectorization. [file:49][file:50]
- pandas and NumPy for data handling and numeric operations. [file:48][file:49][file:50]
- SQLite for storing message logs and spam keyword rules. [file:48]

## Notes

- The app expects trained files like `vectorizer.pkl`, `spam_model_nb.pkl`, `spam_model_lr.pkl`, and `spam_model_svm.pkl` to exist before prediction. [file:48][file:50]
- The local database file is `spam_rules.db`. [file:48]
- Generated files such as `.pkl`, `__pycache__`, `comparison_data.txt`, and `spam_rules.db` should usually be ignored in Git. [file:48][file:49][file:50]
