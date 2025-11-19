📌 Complaint Analyzer – AIML Project
Department Prediction | Severity Prediction | Resolution Time Prediction
Done by: Yateeshwar and Shiva Sai
🚀 Project Overview

The Complaint Analyzer is a Machine Learning system that analyzes citizen complaints and predicts:

✅ Model A – Department Prediction (Classification)

Predicts which department a complaint belongs to:

Electricity

Water Supply

Roads

Public Health

Others

✅ Model B – Severity Prediction (Classification)

Predicts severity level:

Low

Medium

High

✅ Model C – Resolution Time Prediction (Regression)

Estimates expected resolution time (in days).

📂 Project Structure
ComplaintAnalyzer/
│── data/
│   └── complaints.csv
│── models/
│   ├── department_model.pkl
│   ├── severity_model.pkl
│   └── resolution_time_model.pkl
│── src/
│   ├── preprocess.py
│   ├── train_models.py
│   └── predict.py
│── app.py
│── README.md
│── requirements.txt

⚙ Tools & Libraries Used
ML Libraries

Scikit-learn

Pandas

NumPy

NLTK / spaCy

Joblib

Matplotlib

Other Tools

Jupyter Notebook

Python 3.x

Git & GitHub

🔧 Preprocessing Steps

Text cleaning (stopwords, punctuation removal, lemmatization)

TF-IDF vectorization

Label encoding

Train-test split

Standardization (for regression)

🧠 Models Trained
🔹 1. Logistic Regression – Department Prediction

Baseline model with strong accuracy.

🔹 2. SVM – Severity Prediction

Efficient for text-based classification tasks.

🔹 3. Random Forest – Resolution Time Regression

Captured non-linear patterns and performed best in regression.

📊 Evaluation Metrics
For Classification Models (A & B):

Accuracy

Precision

Recall

F1 Score

For Regression Model (C):

MAE

MSE

RMSE

▶️ How to Run the Project
1. Install dependencies
pip install -r requirements.txt

2. Train the models
python src/train_models.py

3. Run the application
python app.py

💡 Key Features

Automated complaint category prediction

Severity-level identification

Resolution time estimation

ML models saved as .pkl files

End-to-end structured pipeline

📈 Future Enhancements

Deploy on Flask/Streamlit

Add more complaint categories

Use Transformer-based models (BERT)

Real-time complaints dashboard

👨‍💻 Authors

Yateeshwar
Shiva Sai
