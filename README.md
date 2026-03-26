# ❤️ Heart Disease Prediction System

## 📌 Overview
This project predicts whether a person is at **high risk or low risk of heart disease** using machine learning.

It takes medical inputs such as age, cholesterol, ECG results, etc., and gives an instant prediction through a web application.

---

## 🎯 Problem Statement
Heart disease is one of the leading causes of death.  
This project helps in **early risk detection** using machine learning models trained on medical data.

---

## 📊 Dataset
- UCI Heart Disease Dataset  
- Features include:
  - Age
  - Sex
  - Chest Pain Type
  - Resting Blood Pressure
  - Cholesterol
  - Maximum Heart Rate
  - Oldpeak (ST Depression)
  - ECG Results
  - Exercise Angina
  - ST Slope

---

## ⚙️ Machine Learning Pipeline

### 🔹 Data Preprocessing
- Replaced invalid values (Cholesterol = 0 → median)
- One-hot encoding for categorical variables
- Feature scaling using StandardScaler

### 🔹 Models Used
- Logistic Regression  
- Decision Tree  
- Random Forest ✅ (Best Model)  
- SVM  

### 🔹 Evaluation Metrics
- Accuracy  
- Precision, Recall, F1-score  
- Confusion Matrix  
- ROC-AUC Score  

---

## 🧠 Best Model
**Random Forest Classifier**

- Captures non-linear relationships  
- More accurate and stable  
- Performs best on this dataset  

---

## 🌐 Web Application (Streamlit)

Users can:
- Enter medical details  
- Get instant prediction  
- Understand medical terms via tooltips  

---

## 📸 Screenshots

### 🔹 Application Interface
![App UI](images/app.png)

### 🔹 Prediction Output
![Prediction Result](images/result.png)

---

## 🚀 How to Run

```bash
pip install -r requirements.txt
python -m streamlit run app/app.py