# Customer Support Ticket Classification and Prioritization

## Future Interns – Machine Learning Task 2 (2026)

## 1. Project Overview

This project uses Machine Learning to automatically classify customer support tickets and predict their priority.

The system analyzes customer ticket descriptions and predicts:
- **Ticket Category:** Identifies the type of customer support issue.
- **Ticket Priority:** Classifies the ticket as Critical, High, Medium, or Low.

The goal is to help customer support teams organize tickets and identify important issues more efficiently.

## 2. Objectives

- Analyze customer support ticket descriptions.
- Automatically predict ticket categories.
- Predict ticket priority levels.
- Apply Natural Language Processing (NLP) techniques.
- Evaluate model performance using classification metrics and confusion matrices.
- Build an interactive web application using Streamlit.

## 3. Technologies Used

- Python
- Pandas
- Scikit-learn
- TF-IDF Vectorization
- Logistic Regression
- Matplotlib
- Seaborn
- Streamlit
- Joblib

## 4. Dataset

**Dataset file:** `customer_support_tickets.csv`

The dataset contains customer support ticket information, including:
- Ticket Description
- Ticket Subject
- Ticket Type
- Ticket Priority

The ticket subject and description are used as input features, while Ticket Type and Ticket Priority are the prediction targets.

## 5. Machine Learning Approach

### Data Preprocessing
- Loaded the dataset using Pandas.
- Removed missing target values.
- Combined ticket subject and description.
- Converted text to lowercase.
- Removed unnecessary characters and URLs.
- Prepared text for model training.

### Feature Extraction

TF-IDF (Term Frequency–Inverse Document Frequency) was used to convert text into numerical features.

### Model Training

Logistic Regression was used to train two separate classification models:

1. Category Classification Model
2. Priority Classification Model

The dataset was split into:
- 80% Training Data
- 20% Testing Data

## 6. Model Evaluation

The models were evaluated using:

- Accuracy
- Macro F1 Score
- Weighted F1 Score
- Classification Report
- Confusion Matrix

Confusion matrix images are saved in the `screenshots` folder.

## 7. Streamlit Application

An interactive Streamlit dashboard allows users to:

1. Enter a customer support ticket description.
2. Click the Predict Ticket button.
3. View the predicted ticket category.
4. View the predicted ticket priority.

## 8. Project Structure

```text
FutureInterns_ML_Task2/
│
├── dataset/
│   └── customer_support_tickets.csv
│
├── models/
│   ├── category_model.pkl
│   └── priority_model.pkl
│
├── screenshots/
│   ├── category_model_confusion_matrix.png
│   └── priority_model_confusion_matrix.png
│
├── train_model.py
├── confusion_matrix.py
├── app.py
├── requirements.txt
└── README.md
```

## 9. How to Run the Project

### Step 1: Install Required Libraries

```bash
pip install -r requirements.txt
```

### Step 2: Train the Models

```bash
python train_model.py
```

This generates the trained model files inside the `models` folder.

### Step 3: Generate Confusion Matrices

```bash
python confusion_matrix.py
```

This saves the confusion matrix images inside the `screenshots` folder.

### Step 4: Launch the Streamlit Application

```bash
python -m streamlit run app.py
```

Open the local URL displayed in your terminal to use the application.

## 10. Expected Output

The application displays:

- Predicted Ticket Category
- Predicted Ticket Priority

The system helps automate the initial classification and prioritization of customer support tickets.

## 11. Conclusion

This project demonstrates how Machine Learning and Natural Language Processing can be used to automate customer support ticket classification and prioritization.

By using TF-IDF and Logistic Regression, the system can analyze ticket descriptions and predict their categories and priority levels.

The Streamlit dashboard provides a simple interface for testing the trained models.

## 12. Project Information

**Program:** Future Interns  
**Task:** Machine Learning Task 2  
**Year:** 2026  
**Project:** Support Ticket Classification and Prioritization
