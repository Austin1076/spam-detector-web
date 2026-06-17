import ast
import os
import re
import sqlite3
from fastapi import FastAPI, Request, Form, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import joblib
import numpy as np


app = FastAPI()

if os.path.exists("static"):
    app.mount("/static", StaticFiles(directory="static"), name="static")

templates = Jinja2Templates(directory="templates")

DATABASE = "spam_rules.db"


def init_db():
    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS message_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            message TEXT NOT NULL,
            prediction TEXT NOT NULL,
            confidence REAL NOT NULL,
            algorithm TEXT NOT NULL,
            rule_score REAL NOT NULL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS spam_rules (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            keyword TEXT UNIQUE NOT NULL
        )
    """)

    cursor.execute("SELECT COUNT(*) FROM spam_rules")
    if cursor.fetchone()[0] == 0:
        default_keywords = [
            "free", "win", "winner", "cash", "prize", "bonus", "urgent",
            "click", "click here", "click now", "act now", "limited time",
            "offer", "deal", "discount", "sale", "buy now", "order now",
            "lottery", "congratulations", "claim", "verify", "confirm",
            "update", "alert", "unauthorized", "immediate", "password"
        ]
        cursor.executemany(
            "INSERT OR IGNORE INTO spam_rules (keyword) VALUES (?)",
            [(keyword,) for keyword in default_keywords]
        )

    conn.commit()
    conn.close()


def get_spam_rules():
    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()
    cursor.execute("SELECT keyword FROM spam_rules ORDER BY keyword")
    keywords = [row[0] for row in cursor.fetchall()]
    conn.close()
    return keywords


def load_models():
    try:
        vectorizer = joblib.load("vectorizer.pkl")
        model_nb = joblib.load("spam_model_nb.pkl")
        model_lr = joblib.load("spam_model_lr.pkl")
        model_svm = joblib.load("spam_model_svm.pkl")
        return vectorizer, model_nb, model_lr, model_svm
    except FileNotFoundError:
        raise HTTPException(
            status_code=500,
            detail="Models not found. Run train_model.py first."
        )


def pattern_matching_score(message: str) -> float:
    score = 0.0
    message_lower = message.lower()

    if re.search(r"http[s]?://|www\.", message_lower):
        score += 0.3

    spam_keywords = get_spam_rules()
    for keyword in spam_keywords:
        if keyword in message_lower:
            score += 0.1

    digit_ratio = sum(1 for c in message if c.isdigit()) / max(len(message), 1)
    if digit_ratio > 0.2:
        score += 0.15

    upper_ratio = sum(1 for c in message if c.isupper()) / max(len(message), 1)
    if upper_ratio > 0.5:
        score += 0.15

    suspicious_punct = message.count("!") + message.count("$") + message.count("*")
    if suspicious_punct >= 3:
        score += 0.2

    return min(score, 1.0)


def detect_spam_reasons(message: str, prediction: str):
    reasons = []
    message_lower = message.lower()

    if re.search(r"http[s]?://|www\.", message_lower):
        reasons.append("Contains suspicious URL")

    spam_keywords = get_spam_rules()
    found_keywords = [kw for kw in spam_keywords if kw in message_lower]
    if found_keywords:
        reasons.append(f"Contains spam keywords: {', '.join(found_keywords[:3])}")

    digit_ratio = sum(1 for c in message if c.isdigit()) / max(len(message), 1)
    if digit_ratio > 0.2:
        reasons.append("Contains excessive digits")

    upper_ratio = sum(1 for c in message if c.isupper()) / max(len(message), 1)
    if upper_ratio > 0.5:
        reasons.append("Contains excessive uppercase letters")

    suspicious_punct = message.count("!") + message.count("$") + message.count("*")
    if suspicious_punct >= 3:
        reasons.append("Contains suspicious punctuation")

    if not reasons and prediction == "spam":
        reasons.append("Flagged by machine learning model")

    if not reasons:
        reasons.append("Message appears legitimate")

    return reasons


def predict_message(message: str):
    vectorizer, model_nb, model_lr, model_svm = load_models()
    rule_score = pattern_matching_score(message)
    X = vectorizer.transform([message])

    pred_nb = model_nb.predict(X)[0]
    prob_nb = model_nb.predict_proba(X)[0]
    confidence_nb = float(np.max(prob_nb))

    pred_lr = model_lr.predict(X)[0]
    prob_lr = model_lr.predict_proba(X)[0]
    confidence_lr = float(np.max(prob_lr))

    pred_svm = model_svm.predict(X)[0]
    decision_svm = float(model_svm.decision_function(X)[0])
    confidence_svm = float(1 / (1 + np.exp(-decision_svm)))

    votes = [pred_nb, pred_lr, pred_svm]
    spam_count = sum(1 for vote in votes if vote == 1)

    confidences = [confidence_nb, confidence_lr, confidence_svm]
    algorithms = [
        "Multinomial Naive Bayes",
        "Logistic Regression",
        "Linear SVM"
    ]

    best_idx = int(np.argmax(confidences))
    selected_algorithm = algorithms[best_idx]
    selected_confidence = confidences[best_idx]

    ensemble_score = (rule_score + selected_confidence) / 2

    if spam_count >= 2 or (rule_score > 0.5 and selected_confidence > 0.3):
        final_prediction = "spam"
        final_confidence = min(ensemble_score, 1.0)
    elif selected_confidence > 0.7:
        final_prediction = "spam"
        final_confidence = selected_confidence
    else:
        final_prediction = "ham"
        final_confidence = 1 - selected_confidence

    return {
        "prediction": final_prediction,
        "confidence": round(final_confidence, 4),
        "rule_score": round(rule_score, 4),
        "algorithm": selected_algorithm,
        "reasons": detect_spam_reasons(message, final_prediction)
    }


def save_prediction(message, prediction, confidence, algorithm, rule_score):
    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO message_logs (message, prediction, confidence, algorithm, rule_score)
        VALUES (?, ?, ?, ?, ?)
    """, (message, prediction, confidence, algorithm, rule_score))
    conn.commit()
    conn.close()


def get_statistics():
    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()

    cursor.execute("SELECT COUNT(*) FROM message_logs")
    total = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM message_logs WHERE prediction = 'spam'")
    spam_count = cursor.fetchone()[0]

    ham_count = total - spam_count

    conn.close()
    return {
        "total": total,
        "spam": spam_count,
        "ham": ham_count
    }


def get_recent_messages(limit=10):
    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()
    cursor.execute("""
        SELECT message, prediction, confidence, algorithm, timestamp
        FROM message_logs
        ORDER BY timestamp DESC
        LIMIT ?
    """, (limit,))
    rows = cursor.fetchall()
    conn.close()
    return rows


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    stats = get_statistics()
    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "stats": stats
        }
    )


@app.post("/predict")
async def predict(message: str = Form(...)):
    if not message.strip():
        return JSONResponse(
            content={"error": "Message cannot be empty"},
            status_code=400
        )

    result = predict_message(message)
    save_prediction(
        message,
        result["prediction"],
        result["confidence"],
        result["algorithm"],
        result["rule_score"]
    )
    return JSONResponse(content=result)


@app.get("/dashboard", response_class=HTMLResponse)
async def dashboard(request: Request):
    stats = get_statistics()
    recent = get_recent_messages(20)
    return templates.TemplateResponse(
        "dashboard.html",
        {
            "request": request,
            "stats": stats,
            "recent_messages": recent
        }
    )


@app.get("/rules", response_class=HTMLResponse)
async def rules_page(request: Request):
    keywords = get_spam_rules()
    return templates.TemplateResponse(
        "rules.html",
        {
            "request": request,
            "keywords": keywords
        }
    )


@app.post("/add-rule")
async def add_rule(keyword: str = Form(...)):
    keyword = keyword.strip().lower()

    if not keyword:
        return JSONResponse(
            content={"error": "Keyword cannot be empty"},
            status_code=400
        )

    try:
        conn = sqlite3.connect(DATABASE)
        cursor = conn.cursor()
        cursor.execute("INSERT INTO spam_rules (keyword) VALUES (?)", (keyword,))
        conn.commit()
        conn.close()
        return JSONResponse(
            content={"success": True, "message": "Keyword added successfully"}
        )
    except sqlite3.IntegrityError:
        return JSONResponse(
            content={"error": "Keyword already exists"},
            status_code=400
        )


@app.post("/delete-rule")
async def delete_rule(keyword: str = Form(...)):
    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM spam_rules WHERE keyword = ?", (keyword,))
    conn.commit()
    conn.close()
    return JSONResponse(
        content={"success": True, "message": "Keyword deleted successfully"}
    )


@app.get("/comparison", response_class=HTMLResponse)
async def comparison(request: Request):
    comparison_data = None

    if os.path.exists("comparison_data.txt"):
        try:
            with open("comparison_data.txt", "r", encoding="utf-8") as file:
                comparison_data = ast.literal_eval(file.read())
        except (ValueError, SyntaxError):
            comparison_data = None

    return templates.TemplateResponse(
        "comparison.html",
        {
            "request": request,
            "comparison_data": comparison_data
        }
    )


init_db()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
