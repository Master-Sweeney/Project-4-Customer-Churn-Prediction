#Import neccessary Libraris 
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.model_selection import GridSearchCV,cross_val_score,train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score

#------------------------------- PREPARE DATA -------------------------------
#Import data:
data = pd.read_csv("/Users/alanngungi/Desktop/Important/Work/Data Eng Portfolio"
                   "/User subscription model classification"
                   "/WA_Fn-UseC_-Telco-Customer-Churn.csv")

#Extract data characteristics
print(data.shape)
data.info()

#View data entries
data.head()

#Explore data:
#Convert CSV data into a data frame
df = pd.DataFrame(data)

#Extract numeric data
numerical_df = df.select_dtypes(include=['int64', 'float64'])
numerical_df = pd.get_dummies(numerical_df, columns=['SeniorCitizen'], drop_first=True)

#Extract categorical data. Seperate from numerical data.
categorical_df = df.select_dtypes(include=['object'])

#Clean input data by converting TotalCharges feature data to correct data type 
# and seperate to categorical data frame
numerical_df['TotalCharges'] = pd.to_numeric(categorical_df['TotalCharges'], errors='coerce')

#Correct SeniorCitizen feature data type and seperate to categorical data frame
#Arrange categorical data with correct features.
categorical_df['SeniorCitizen'] = numerical_df['SeniorCitizen_1']
categorical_df.drop(columns=['TotalCharges','customerID','Churn'], inplace=True)

#Clean up numerical data frame by removing SeniorCitizen feature
numerical_df.drop(columns='SeniorCitizen_1', inplace=True)

#SPLIT DATA:
#Vertically split data into Feature matrix and Target vector 
X = categorical_df
y = df['Churn']

#Horizontally split data into training and test data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)


#------------------------------- BUILD MODEL -------------------------------
#Build model pipeline using random parameters for estimator
model = make_pipeline(
    OneHotEncoder(sparse_output=False),
    RandomForestClassifier(n_estimators=150)
)

#Fit model pipeline
model.fit(X_train, y_train)

#Make predictions with test data and retirieve classification report to evaluate performance
preds = model.predict(X_test)
probs = model.predict_proba(X_test)[:, 1]

print(classification_report(y_test, preds))
print(f"Randomly selected estimator number ROC AUC Score: {roc_auc_score(y_test, probs):.4f}")

#Include separate encoder to encode input training and test data for grid search
encoder = OneHotEncoder(sparse_output=False)
X_train_encoded = encoder.fit_transform(X_train)
X_test_encoded = encoder.transform(X_test)

#Encode Target vector data for grid search 
y_train_encoded = pd.get_dummies(y_train, columns=['Churn'])
y_test_encoded = pd.get_dummies(y_test, columns=['Churn'])


#Create grid to identify which parameters to optimise using a Random Forest classifier
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [3, 5, None],
    'criterion': ['gini', 'entropy']
}

#Perform grid search to identify optimised parameters to use for RandomForest classifier model
grid_search = GridSearchCV(
    estimator=RandomForestClassifier(), 
    param_grid=param_grid, 
    cv=5, 
    scoring='accuracy', 
    n_jobs=-1  # Uses all available CPU cores in parallel
)

#Fit grid search results to encoded training data
grid_search.fit(X_train_encoded,y_train_encoded)

#------------------------------- EVALUATE -------------------------------
#Display Best hyperparameters and CV score
print("Best Hyperparameters:", grid_search.best_params_)
print("Best Cross-Validation Score:", grid_search.best_score_)

best_model_params = grid_search.best_estimator_
test_accuracy = best_model_params.score(X_test_encoded, y_test_encoded)


#Create best model using best hyperparameters
best_model = make_pipeline(
    OneHotEncoder(sparse_output=False),
    RandomForestClassifier(n_estimators=50, max_depth=5, criterion='entropy')
)
best_model.fit(X_train, y_train)

#Make predictions with best model and retrieve classification report to evaluate performance
preds = best_model.predict(X_test)
probs = best_model.predict_proba(X_test)[:, 1]

print(classification_report(y_test, preds))
print(f"Best Model ROC AUC Score: {roc_auc_score(y_test, probs):.4f}")