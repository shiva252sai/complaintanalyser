
---

# 🧠 **Smart Complaint Analyzer**

A Machine Learning–powered system that automatically classifies and prioritizes municipal complaints for faster resolution.

---

## 📌 **Project Overview**

The **Smart Complaint Analyzer** is a **multi-task ML system** designed to instantly process citizen complaints submitted to municipal services.
Using NLP on raw complaint text, the system performs three predictions:

### ✅ **Model A — Department Routing (Classification)**

Identifies which department should handle the complaint.

### ✅ **Model B — Severity Level (Classification)**

Predicts how serious the issue is.

### ✅ **Model C — Urgency Score (Regression)**

Generates a numeric urgency score to help prioritize response.

This automated triage drastically reduces manual effort and improves service efficiency.

---

## 🚀 **Key Results at a Glance**

| Task                            | Type           | Final Model       | Metric   | Result     |
| ------------------------------- | -------------- | ----------------- | -------- | ---------- |
| **Model A: Department Routing** | Classification | LinearSVC         | Accuracy | **94.6%**  |
| **Model B: Severity Level**     | Classification | LinearSVC         | Accuracy | **82.0%**  |
| **Model C: Urgency Score**      | Regression     | Linear Regression | R² Score | **0.7517** |

All models rely on **TF-IDF Bigram features** trained on a custom 1000-row dataset.

---

## 💻 **Setup & Installation**

### **Prerequisites**

* Python **3.8+**
* All model files (`.joblib`, `.pkl`) must be present in the project root.

---

### **1️⃣ Install Dependencies**

```bash
pip install flask pandas scikit-learn joblib numpy
```

---

### **2️⃣ Run the Flask Backend**

```bash
python app.py
```

The API will be available at:

```
http://127.0.0.1:5000
```

---

## 💡 **API Usage Example**

### **Endpoint**

```
POST /analyze
```

### **Request Body**

```json
{
    "complaint": "There is a massive water pipe leak on Elm Street causing a flood in front of my house. Needs immediate attention."
}
```

### **Response**

```json
{
    "department": "Water Department",
    "severity": "High",
    "urgency_score": 8.54
}
```

---

## 🔬 **Model Development Summary**

### 🏷 **Classification Models — (Model A & B)**

* Feature Extraction: **TF-IDF Bigrams**
* Final Algorithm: **LinearSVC**
* Reason:

  * Superior decision boundaries in high-dimensional space
  * Outperformed Logistic Regression, Naive Bayes, and Random Forest
  * Stable and fast for large sparse text matrices

---

### 📈 **Regression Model — (Model C)**

* Algorithm: **Linear Regression**
* Achieved best R² score: **0.7517**
* Reason:

  * Strong linear relationship between TF-IDF features and urgency scores
  * More complex models suffered from overfitting
  * Delivered the most stable generalization performance

---

## 📂 **Project Structure**

```
Smart-Complaint-Analyzer/
│── app.py
│── model_a_department.joblib
│── model_b_severity.joblib
│── model_c_urgency.joblib
│── tfidf_vectorizer.pkl
│── requirements.txt
│── README.md
```

---

## 👨‍💻 **Authors**

**Yateeshwar**
**Shiva Sai**
DEMO LINK : https://drive.google.com/file/d/1g5m39oiKNxxu3TSwNZHjDEGWOli5q18Q/view?usp=sharing
DEMO---

