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



            