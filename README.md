# 📊 Customer Churn Prediction

An AI-powered Machine Learning application that predicts whether a customer is likely to **Churn** or **Stay** based on customer information, subscription details, and usage patterns.

## 🚀 Project Overview

Customer Churn Prediction helps businesses identify customers who may stop using their services. This project uses Machine Learning to estimate churn probability and classify customers into different risk levels.

The application provides an interactive web interface built using Streamlit, with a professional dark-themed dashboard.

## ✨ Features

- Predict whether a customer is likely to Churn or Stay.
- Calculate estimated Churn Probability.
- Categorize customers into Low, Medium, and High Risk.
- Interactive customer information form.
- Professional dark-themed user interface.
- Customer details displayed after prediction.
- Separate Customer Analytics dashboard with visualizations.

## 🛠️ Technologies Used

- Python
- Pandas
- Scikit-learn
- Streamlit
- Joblib
- Matplotlib
- Seaborn
- Jupyter Notebook

## 🤖 Machine Learning Models

The following algorithms were evaluated:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier

### Model Accuracy

| Algorithm | Accuracy |
|---|---:|
| Logistic Regression | 82.70% |
| Decision Tree | 99.64% |
| Random Forest | 99.81% |

*These are the recorded evaluation results from this project.*

## 📁 Project Structure

```text
Customer-Churn-Prediction/
│
├── app/
│   └── app.py
│
├── data/
│   └── customer_churn_dataset-testing-master.csv
│
├── models/
│   └── churn_model.pkl
│
├── notebooks/
│   ├── 01_data_analysis.ipynb
│   └── 02_machine_learning.ipynb
│
├── README.md
└── requirements.txt
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/sudharsan180511/Customer-Churn-Prediction.git
```

### 2. Navigate to the Project Folder

```bash
cd Customer-Churn-Prediction
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Application

```bash
streamlit run app/app.py
```

The application will open in your browser.

## 📈 Customer Analytics

The project also includes visualizations to explore customer data, including churn distribution and subscription patterns.

## 🎯 Project Objective

The main objective is to use Machine Learning to identify potential customer churn, understand customer behavior, and provide an estimated risk assessment through an interactive web application.


## 🚀 Live Demo

🌐 [Click Here to Test Customer Churn Prediction](https://customer-churn-prediction-j24gfabtmau3cy8wddhyal.streamlit.app/)

Try the application live and predict whether a customer is likely to churn!
## 👨‍💻 Developed By

**Sudharsan**

Customer Churn Prediction – Machine Learning Project
