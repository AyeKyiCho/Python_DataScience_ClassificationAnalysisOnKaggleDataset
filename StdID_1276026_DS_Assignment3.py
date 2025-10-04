#!/usr/bin/env python
# coding: utf-8

# In[128]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import re
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay,
    roc_curve, roc_auc_score
)

# Step 1: Select a Dataset
df = pd.read_csv("my_file.csv", header=0)# Load the dataset
# Display dataset information
print("Dataset Description:")
print("This dataset contains movie rankings with financial and performance-related attributes.")
print("Classification Task: Classify movies into two groups based on their Rank (Above or Below Median).")
print("\nFirst 5 rows of the dataset:")
df.head()


# In[129]:


# Step 2.1: Clean Column Names
# Replace non-breaking spaces (\xa0) in column names with regular spaces
df.columns = df.columns.str.replace('\xa0', ' ', regex=False)
print("\nCleaned Column Names:")
print(df.columns)


# In[130]:


# Step 2.2: Clean 'Ref.' Column
# Remove special characters and standardize values in the 'Ref.' column
df["Ref."] = df["Ref."].apply(lambda x: re.sub(r"[^a-zA-Z0-9]", "", str(x)) if isinstance(x, str) or pd.notna(x) else x)
df["Ref."] = df["Ref."].replace("1516", "16").replace("d", "5")
print("\nCleaned 'Ref.' Column:")
print(df["Ref."].head())


# In[131]:


# Step 2.3: Clean Text in Specific Columns
# Remove brackets and special characters from columns like 'Actual gross', 'Adjusted gross', and 'Average gross'
def clean_text(text):
    text = re.sub(r"\[\s*.*?\s*\]", "", text)  # Remove brackets and their contents
    text = re.sub(r"[^a-zA-Z0-9]", "", text)  # Remove special characters
    return text

columns_to_clean = ["Actual gross", "Adjusted gross (in 2022 dollars)", "Average gross"]
for column in columns_to_clean:
    df[column] = df[column].apply(clean_text)
print("\nCleaned Text Columns:")
print(df[columns_to_clean].head())


# In[132]:


# Step 2.4: Handle Missing Values
# Convert numeric columns to numeric type and fill missing values with the median
numeric_cols = ["Actual gross", "Adjusted gross (in 2022 dollars)", "Average gross", 
                "Shows", "Ref.", "Peak", "All Time Peak"]
for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')  # Convert to numeric, coerce errors to NaN
df.fillna(df.median(numeric_only=True), inplace=True)  # Fill missing values with the median
print("\nHandled Missing Values:")
#print(df[numeric_cols].isnull().sum())
df[numeric_cols].isnull().sum()


# In[133]:


# Step 2.5: Normalize/Standardize Numerical Features
# Normalize numeric columns using MinMaxScaler and StandardScaler
scaler = MinMaxScaler()
df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

standard_scaler = StandardScaler()
df[numeric_cols] = standard_scaler.fit_transform(df[numeric_cols])
print("\nNormalized/Standardized Numerical Features:")
#print(df[numeric_cols].head()) 
df[numeric_cols].head()


# In[134]:


# Step 2.6: Encode Categorical Variables
# Fill missing categorical values with "Unknown" and perform one-hot encoding
categorical_cols = df.select_dtypes(include=['object']).columns
df[categorical_cols] = df[categorical_cols].fillna("Unknown")
df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
print("\nEncoded Categorical Variables:")
print("\nFirst 5 rows of the dataset:")
df.head()


# In[138]:


# Step 2.7: Define Target Variable
# Create a binary target variable based on the median rank
df['Target'] = np.where(df['Rank'] <= df['Rank'].median(), 0, 1)
print("\nTarget Variable Distribution:")
df['Target'].value_counts()


# In[139]:


# Step 3: Model Selection and Training
# Define features (X) and target (y)
X = df.drop(columns=["Rank", "Target"])
y = df["Target"]

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=True)

# Define models
models = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "SVM": make_pipeline(StandardScaler(), SVC(probability=True, kernel='linear', random_state=42)),
    "KNN": KNeighborsClassifier(n_neighbors=5)
}


# In[90]:


# Step 4: Cross-Validation
# Perform 10-fold cross-validation and report mean accuracy and standard deviation
kf = KFold(n_splits=10, shuffle=True, random_state=42)
results = {}

for name, model in models.items():
    scores = cross_validate(model, X, y, cv=kf, scoring=['accuracy', 'precision', 'recall', 'f1'])
    
    results[name] = {
        "Mean Accuracy": scores['test_accuracy'].mean(),
        "Std Accuracy": scores['test_accuracy'].std(),
        "Mean Precision": scores['test_precision'].mean(),
        "Mean Recall": scores['test_recall'].mean(),
        "Mean F1 Score": scores['test_f1'].mean()
    }

    print(f"\n{name}:")
    print(f"Mean Accuracy: {scores['test_accuracy'].mean():.2f} ± {scores['test_accuracy'].std():.2f}")
    print(f"Mean Precision: {scores['test_precision'].mean():.2f}")
    print(f"Mean Recall: {scores['test_recall'].mean():.2f}")
    print(f"Mean F1 Score: {scores['test_f1'].mean():.2f}")


# In[124]:


# Step 5: Performance Evaluation & Visualization Results
# Evaluate models using accuracy, precision, recall, F1-score, and AUC-ROC
results = {}  # Dictionary to store AUC-ROC scores
metrics = {}  # Dictionary to store all metrics for each model

# Create a figure with subplots for each model
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    # Create a figure with two subplots side by side
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))  # 1 row, 2 columns, compact size
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    ConfusionMatrixDisplay(confusion_matrix=cm).plot(ax=ax1)
    ax1.set_title(f"{name} - Confusion Matrix")
    
    # ROC Curve (if applicable)
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc = roc_auc_score(y_test, y_proba)
        ax2.plot(fpr, tpr, label=f"{name} (AUC = {auc:.2f})")
        ax2.set_xlabel("False Positive Rate")
        ax2.set_ylabel("True Positive Rate")
        ax2.set_title(f"{name} - ROC Curve")
        ax2.legend(loc="lower right")
        results[name] = auc  # Store AUC-ROC score
    
    # Adjust layout and display the figure
    plt.tight_layout()
    plt.show()
    
    # Calculate and store metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    metrics[name] = {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "AUC-ROC": auc if hasattr(model, "predict_proba") else None
    }
    
    # Print metrics
    print(f"\n{name}:")
    print(f"Accuracy: {accuracy:.2f}")
    print(f"Precision: {precision:.2f}")
    print(f"Recall: {recall:.2f}")
    print(f"F1 Score: {f1:.2f}")
    if hasattr(model, "predict_proba"):
        print(f"AUC-ROC: {auc:.2f}")

# Step 6: Select the Best Model
# Select the model with the highest AUC-ROC
best_model = max(results, key=results.get)
print(f"\nThe best model is: {best_model} with AUC-ROC: {results[best_model]:.2f}")

# Optionally, print all metrics for the best model
print("\nBest Model Metrics:")
for metric, value in metrics[best_model].items():
    print(f"{metric}: {value:.2f}")


# In[95]:


# Replace non-breaking spaces (\xa0) and special characters (like en dashes) in column names
df.columns = df.columns.str.replace('\xa0', ' ', regex=False)  # Replace non-breaking spaces
df.columns = df.columns.str.replace('–', '-', regex=False)  # Replace en dashes with hyphens
df.columns = df.columns.str.replace('[^a-zA-Z0-9 _-]', '', regex=True)  # Remove other special characters
print("\nCleaned Column Names:")
print(df.columns)

# Step 6.1: Save Cleaned Data to CSV
# Save the cleaned dataset to a CSV file with UTF-8 encoding
df.to_csv("cleaned_data.csv", index=False, encoding='utf-8')
print("\nCleaned dataset saved to 'cleaned_data.csv'.")


# In[ ]:




