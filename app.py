# -----------------------------------------------------------
# AIML PROJECT - Department Prediction (All Models)
# -----------------------------------------------------------

import pandas as pd
import re
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report
import pickle

import joblib
from flask import Flask, request, jsonify
import numpy as np
import os
import traceback

app = Flask(__name__)

# ===========================
# LOAD MODELS CORRECTLY
# ===========================

# Department Classification (Model A)
dept_vectorizer = joblib.load("tfidf_bigram_svm.pkl")
department_model = joblib.load("model_bigram.joblib")
dept_encoder = joblib.load("department_label_encoder.joblib")

# Severity Classification (Model B)
severity_vectorizer = joblib.load("model_b_vectorizer.joblib")
severity_model = joblib.load("model_b_severity.joblib")

# Urgency Regression (Model C)
urgency_vectorizer = joblib.load("model_c_vectorizer.pkl")
urgency_model = joblib.load("model_c_urgency.joblib")


# ===========================================================
# 1) LOAD DATASET
# ===========================================================
df = pd.read_csv(r"C:\Users\SHIVA\Desktop\aiml project\dataset.csv")


# ===========================================================
# 2) TEXT CLEANING FUNCTION
# ===========================================================
def clean_text(s):
    if pd.isna(s):
        return ""
    s = s.lower()
    s = re.sub(r"http\S+", " ", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


df["clean_text"] = df["Complaint_Text"].apply(clean_text)

# ===========================================================
# 3) LABEL ENCODING
# ===========================================================
le_dept = LabelEncoder()
df["dept_encoded"] = le_dept.fit_transform(df["Department"])

joblib.dump(le_dept, "department_label_encoder.joblib")


# ===========================================================
# 4) TRAIN-TEST SPLIT
# ===========================================================
X = df["clean_text"].values
y = df["dept_encoded"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)


# ===========================================================
# ✅ MODEL 1: BASELINE LOGISTIC REGRESSION (UNIGRAM TF-IDF)
# ===========================================================
print("\n==============================")
print("✅ MODEL 1: BASELINE LOGISTIC REGRESSION")
print("==============================")

vectorizer1 = TfidfVectorizer(max_features=5000)
X_train_tfidf1 = vectorizer1.fit_transform(X_train)
X_test_tfidf1 = vectorizer1.transform(X_test)

model1 = LogisticRegression(max_iter=300)
model1.fit(X_train_tfidf1, y_train)

y_pred1 = model1.predict(X_test_tfidf1)

print("Accuracy:", accuracy_score(y_test, y_pred1))
print("\nClassification Report:\n",
      classification_report(y_test, y_pred1, target_names=le_dept.classes_))

joblib.dump(vectorizer1, "tfidf_unigram.pkl")
joblib.dump(model1, "model_baseline_unigram.joblib")


# ===========================================================
# ✅ MODEL 2: LOGISTIC REGRESSION (BIGRAM TF-IDF)
# ===========================================================
print("\n==============================")
print("✅ MODEL 2: LOGISTIC REGRESSION + BIGRAM TF-IDF")
print("==============================")

vectorizer2 = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
X_train_tfidf2 = vectorizer2.fit_transform(X_train)
X_test_tfidf2 = vectorizer2.transform(X_test)

model2 = LogisticRegression(max_iter=300)
model2.fit(X_train_tfidf2, y_train)

y_pred2 = model2.predict(X_test_tfidf2)

print("Accuracy:", accuracy_score(y_test, y_pred2))
print("\nClassification Report:\n",
      classification_report(y_test, y_pred2, target_names=le_dept.classes_))

joblib.dump(vectorizer2, "tfidf_bigram.joblib")
joblib.dump(model2, "model_bigram.joblib")


# ===========================================================
# ✅ MODEL 3: SVM + BIGRAM TF-IDF (BEST MODEL)
# ===========================================================
print("\n==============================")
print("✅ MODEL 3: SVM + BIGRAM TF-IDF (BEST MODEL)")
print("==============================")

vectorizer3 = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
X_train_tfidf3 = vectorizer3.fit_transform(X_train)
X_test_tfidf3 = vectorizer3.transform(X_test)

model3 = LinearSVC()
model3.fit(X_train_tfidf3, y_train)

y_pred3 = model3.predict(X_test_tfidf3)

print("Accuracy:", accuracy_score(y_test, y_pred3))
print("\nClassification Report:\n",
      classification_report(y_test, y_pred3, target_names=le_dept.classes_))

joblib.dump(vectorizer3, "tfidf_bigram_svm.pkl")
joblib.dump(model3, "model_svm_bigram.joblib")


# ===========================================================
# DONE ✅
# ===========================================================
print("\n✅ ALL MODELS TRAINED & SAVED SUCCESSFULLY!")
print("Saved files:")
print(" - department_label_encoder.joblib")
print(" - tfidf_unigram.joblib")
print(" - model_baseline_unigram.joblib")
print(" - tfidf_bigram.joblib")
print(" - model_bigram.joblib")
print(" - tfidf_bigram_svm.joblib")
print(" - model_svm_bigram.joblib")
# ============================================
# ✅ MODEL B — URGENCY PREDICTION (High/Medium/Low)
# Models Used: MultinomialNB, Logistic Regression, SVM
# ============================================

print("\n======================")
print("✅ MODEL B — Urgency Prediction")
print("======================\n")

from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

# ------------------------------
# 1) Features and labels
# ------------------------------
X_b = df["Complaint_Text"]
y_b = df["Urgency"]

# ------------------------------
# 2) Train-test split
# ------------------------------
X_train_b, X_test_b, y_train_b, y_test_b = train_test_split(
    X_b, y_b, test_size=0.15, random_state=42
)

# ------------------------------
# ✅ Common TF-IDF Vectorizer (bigrams)
# ------------------------------
tfidf_b = TfidfVectorizer(ngram_range=(1,2), stop_words="english")
X_train_b_tfidf = tfidf_b.fit_transform(X_train_b)
X_test_b_tfidf  = tfidf_b.transform(X_test_b)


# ------------------------------------------
# ✅ MODEL B1: Naive Bayes (Multinomial NB)
# ------------------------------------------
print("\n✅ Model B1: Multinomial Naive Bayes")

model_b1 = MultinomialNB()
model_b1.fit(X_train_b_tfidf, y_train_b)

pred_b1 = model_b1.predict(X_test_b_tfidf)

print("Accuracy:", accuracy_score(y_test_b, pred_b1))
print("\nClassification Report:\n", classification_report(y_test_b, pred_b1))


# ------------------------------------------
# ✅ MODEL B2: Logistic Regression
# ------------------------------------------
print("\n✅ Model B2: Logistic Regression")

model_b2 = LogisticRegression(max_iter=400)
model_b2.fit(X_train_b_tfidf, y_train_b)

pred_b2 = model_b2.predict(X_test_b_tfidf)

print("Accuracy:", accuracy_score(y_test_b, pred_b2))
print("\nClassification Report:\n", classification_report(y_test_b, pred_b2))


# ------------------------------------------
# ✅ MODEL B3: SVM (LinearSVC) — BEST
# ------------------------------------------
print("\n✅ Model B3: SVM (LinearSVC)")

model_b3 = LinearSVC()
model_b3.fit(X_train_b_tfidf, y_train_b)

pred_b3 = model_b3.predict(X_test_b_tfidf)

print("Accuracy:", accuracy_score(y_test_b, pred_b3))
print("\nClassification Report:\n", classification_report(y_test_b, pred_b3))

print("\n✅ Model B3 — Improved SVM (Balanced + Trigrams + Cleaned Text)")

joblib.dump(tfidf_b, "model_b-.pkl")
joblib.dump(model_b3, "model_b_severity.joblib")

# ------------------------------
# Improved text cleaning
# ------------------------------
import re

def clean_urgency_text(s):
    s = s.lower()
    s = re.sub(r'http\S+',' ',s)
    s = re.sub(r'[^a-z0-9\s]',' ',s)
    s = re.sub(r'\s+',' ',s).strip()
    return s

df["urgency_clean"] = df["Complaint_Text"].apply(clean_urgency_text)

X_b2 = df["urgency_clean"]
y_b2 = df["Urgency"]

# Train-test split
X_train_b2, X_test_b2, y_train_b2, y_test_b2 = train_test_split(
    X_b2, y_b2, test_size=0.15, random_state=42
)
print("\n✅ Model B5 — Random Forest Classifier")

from sklearn.ensemble import RandomForestClassifier

rf_clf = RandomForestClassifier(n_estimators=300, class_weight='balanced')

rf_clf.fit(X_train_b_tfidf, y_train_b)

rf_pred = rf_clf.predict(X_test_b_tfidf)

print("Accuracy:", accuracy_score(y_test_b, rf_pred))
print("\nClassification Report:\n", classification_report(y_test_b, rf_pred))
# ================================
# ✅ MODEL C — Resolution Time Prediction (Regression)
# ================================

import pandas as pd
import numpy as np
import re

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# -----------------------------------------
# 1) Load dataset
# -----------------------------------------
df = pd.read_csv(r"C:\Users\SHIVA\Desktop\aiml project\dataset.csv")


# -----------------------------------------
# 2) Clean text
# -----------------------------------------
def clean_text(s):
    if pd.isna(s):
        return ""
    s = s.lower()
    s = re.sub(r"http\S+", " ", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

df["clean_text"] = df["Complaint_Text"].apply(clean_text)


# -----------------------------------------
# 3) Features & Target for MODEL C
# -----------------------------------------
X = df["clean_text"]
y = df["Resolution_Time"]   # This already exists in your dataset


# -----------------------------------------
# 4) Train-test split
# -----------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.15, random_state=42
)


# -----------------------------------------
# 5) TF-IDF Vectorizer
# -----------------------------------------
tfidf = TfidfVectorizer(ngram_range=(1,2), max_features=5000)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)


# -----------------------------------------
# ✅ MODEL C1 — Linear Regression
# -----------------------------------------
lr = LinearRegression()
lr.fit(X_train_tfidf.toarray(), y_train)
pred_lr = lr.predict(X_test_tfidf.toarray())

mse_lr = mean_squared_error(y_test, pred_lr)
rmse_lr = np.sqrt(mse_lr)
mae_lr = mean_absolute_error(y_test, pred_lr)
r2_lr = r2_score(y_test, pred_lr)


# -----------------------------------------
# ✅ MODEL C2 — Decision Tree Regressor
# -----------------------------------------
dt = DecisionTreeRegressor(random_state=42)
dt.fit(X_train_tfidf, y_train)
pred_dt = dt.predict(X_test_tfidf)

mse_dt = mean_squared_error(y_test, pred_dt)
rmse_dt = np.sqrt(mse_dt)
mae_dt = mean_absolute_error(y_test, pred_dt)
r2_dt = r2_score(y_test, pred_dt)


# -----------------------------------------
# ✅ MODEL C3 — Random Forest Regressor
# -----------------------------------------
rf = RandomForestRegressor(n_estimators=200, random_state=42)
rf.fit(X_train_tfidf, y_train)
pred_rf = rf.predict(X_test_tfidf)

mse_rf = mean_squared_error(y_test, pred_rf)
rmse_rf = np.sqrt(mse_rf)
mae_rf = mean_absolute_error(y_test, pred_rf)
r2_rf = r2_score(y_test, pred_rf)


# -----------------------------------------
# ✅ PRINT RESULTS
# -----------------------------------------

print("\n==============================")
print("✅ MODEL C1 — Linear Regression")
print("==============================")
print("MAE:", mae_lr)
print("RMSE:", rmse_lr)
print("R² Score:", r2_lr)

print("\n==============================")
print("✅ MODEL C2 — Decision Tree")
print("==============================")
print("MAE:", mae_dt)
print("RMSE:", rmse_dt)
print("R² Score:", r2_dt)

print("\n==============================")
print("✅ MODEL C3 — Random Forest")
print("==============================")
print("MAE:", mae_rf)
print("RMSE:", rmse_rf)
print("R² Score:", r2_rf)
joblib.dump(tfidf, "model_c_vectorizer.pkl")
joblib.dump(rf, "model_c_urgency.joblib")   # Random Forest best

from flask import Flask, request, jsonify, render_template
import joblib
import re
import numpy as np
import os
import traceback

app = Flask(__name__, template_folder="templates")

_artifacts = {}

def try_load(name, path):
    try:
        _artifacts[name] = joblib.load(path)
        print(f"[OK] Loaded {name} from {path}")
    except Exception as e:
        _artifacts[name] = None
        print(f"[WARN] Could not load {name} from {path}: {e}")

# adjust filenames if yours are different
try_load("dept_vectorizer", "tfidf_bigram_svm.pkl")
try_load("department_model", "model_svm_bigram.joblib")
try_load("dept_encoder", "department_label_encoder.joblib")

try_load("severity_vectorizer", "model_b_vectorizer.joblib")
try_load("severity_model", "model_b_severity.joblib")

try_load("urg_vectorizer", "model_c_vectorizer.pkl")
try_load("urgency_model", "model_c_urgency.joblib")

def clean_text(s: str) -> str:
    if not s:
        return ""
    s = s.lower()
    s = re.sub(r"http\S+", " ", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def fallback_department(text: str) -> str:
    t = text.lower()
    if any(k in t for k in ("drain", "sewer", "overflow", "flood")):
        return "Public Works"
    if any(k in t for k in ("pothole", "road", "street", "traffic")):
        return "Roads & Highways"
    if any(k in t for k in ("garbage", "trash", "waste")):
        return "Sanitation"
    if any(k in t for k in ("water", "leak", "pipe")):
        return "Water Department"
    if any(k in t for k in ("electric", "power", "outage")):
        return "Electricity"
    return "General Services"

def fallback_severity(text: str) -> str:
    t = text.lower()
    if any(k in t for k in ("immediate", "danger", "life", "collapse", "injury", "fire")):
        return "High"
    if any(k in t for k in ("flood", "overflow", "leak", "blocked", "broken")):
        return "Medium"
    return "Low"

def fallback_urgency(text: str, severity: str) -> float:
    base = {"High": 8, "Medium": 5, "Low": 2}.get(severity, 3)
    score = base
    if re.search(r"\b(asap|urgent|immediately|now|emergency)\b", text, re.IGNORECASE):
        score += 2
    m = re.search(r"(\d+)\s*(day|days|week|weeks|hour|hours)", text, re.IGNORECASE)
    if m:
        num = int(m.group(1))
        unit = m.group(2).lower()
        if "week" in unit and num >= 1:
            score += 2
        elif "day" in unit and num >= 2:
            score += 1
        elif "hour" in unit and num >= 48:
            score += 1
    return float(max(1, min(10, score)))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/analyze", methods=["POST"])
def analyze():
    try:
        payload = request.get_json(force=True)
        complaint = (payload.get("complaint") or "").strip()
        print("[REQ] /analyze payload:", complaint)
        if not complaint or len(complaint) < 3:
            return jsonify(error="Please provide a valid complaint text."), 400

        text_clean = clean_text(complaint)

        # Department
        department = None
        try:
            if _artifacts.get("dept_vectorizer") is not None and _artifacts.get("department_model") is not None:
                Xd = _artifacts["dept_vectorizer"].transform([text_clean])
                pred = _artifacts["department_model"].predict(Xd)[0]
                enc = _artifacts.get("dept_encoder")
                if enc is not None:
                    try:
                        department = enc.inverse_transform([pred])[0]
                    except Exception:
                        department = str(pred)
                else:
                    department = str(pred)
        except Exception as e:
            print("[ERROR] Dept model failed:", e)

        if not department:
            department = fallback_department(complaint)

        # Severity
        severity = None
        try:
            if _artifacts.get("severity_vectorizer") is not None and _artifacts.get("severity_model") is not None:
                Xs = _artifacts["severity_vectorizer"].transform([text_clean])
                sp = _artifacts["severity_model"].predict(Xs)[0]
                severity = str(sp)
        except Exception as e:
            print("[ERROR] Severity model failed:", e)
        if not severity:
            severity = fallback_severity(complaint)

        # Urgency
        urgency_score = None
        try:
            if _artifacts.get("urg_vectorizer") is not None and _artifacts.get("urgency_model") is not None:
                Xu = _artifacts["urg_vectorizer"].transform([text_clean])
                up = _artifacts["urgency_model"].predict(Xu)[0]
                urgency_score = float(np.round(float(up), 2))
        except Exception as e:
            print("[ERROR] Urgency model failed:", e)
        if urgency_score is None:
            urgency_score = fallback_urgency(complaint, severity)

        resp = {"department": department, "severity": severity, "urgency_score": urgency_score}
        print("[RESP] /analyze ->", resp)
        return jsonify(resp)
    except Exception as ex:
        tb = traceback.format_exc()
        print("[FATAL]", tb)
        return jsonify(error="Internal server error", detail=str(ex), traceback=tb), 500

if __name__ == "__main__":
    print("Starting CivicSense AI backend on http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=True)
