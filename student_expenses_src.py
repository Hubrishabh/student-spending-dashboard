#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')


# In[2]:


df=pd.read_csv("student_spending.csv")
df


# In[3]:


df.head()


# In[4]:


df.shape


# In[5]:


df.info()


# In[6]:


df.describe()


# In[7]:


df.columns


# In[8]:


df.isnull().sum()


# In[9]:


df.dtypes


# In[10]:


df.duplicated().sum()


# In[11]:


df.drop_duplicates()


# In[12]:


df['What is the amount of your monthly allowance?'] = df['What is the amount of your monthly allowance?'].fillna(method='ffill')


# In[13]:


df['Do you earn via part-time work, freelance, or internships?'] = df['Do you earn via part-time work, freelance, or internships?'].fillna(method='ffill')


# In[14]:


df['Do you spend money on entertainment and subscriptions each month? If yes, how much do you typically spend?'] = df['Do you spend money on entertainment and subscriptions each month? If yes, how much do you typically spend?'].fillna(method='ffill')


# In[15]:


df['Do you save any portion of your income or allowance regularly? If yes, how much do you save per month?'] = df['Do you save any portion of your income or allowance regularly? If yes, how much do you save per month?'].fillna(method='ffill')


# In[16]:


df['On a scale of 1 to 5, how frequently do you plan your expenses in advance before spending?'] = df['On a scale of 1 to 5, how frequently do you plan your expenses in advance before spending?'].fillna(method='ffill')


# In[17]:


df.isnull().sum()


# In[18]:


df['Age'] = pd.to_numeric(df['Age'], errors='coerce')


# In[19]:


Q1 = df['Age'].quantile(0.25)
Q3 = df['Age'].quantile(0.75)
IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

df_clean = df[(df['Age'] >= lower_bound) & (df['Age'] <= upper_bound)]


# In[20]:


# Histogram for Age
plt.figure(figsize=(6,4))
sns.histplot(df["Age"], bins=10, kde=True)
plt.title("Age Distribution of Students")
plt.show()


# In[28]:


print(df.columns.tolist())


# In[30]:


# Gender distribution
plt.figure(figsize=(5,4))
df["Gender "].value_counts().plot(kind="bar", color="skyblue")
plt.title("Gender Distribution")
plt.show()


# In[22]:


# Payment method usage
plt.figure(figsize=(6,4))
df["What is your most used payment method?"].value_counts().plot(kind="pie", autopct="%1.1f%%", startangle=90)
plt.title("Preferred Payment Methods")
plt.ylabel("")
plt.show()


# In[24]:


# 1. Histogram – Age distribution
plt.figure(figsize=(7,4))
plt.hist(df["Age"], bins=8, color="skyblue", edgecolor="black")
plt.title("Age Distribution of Respondents")
plt.xlabel("Age")
plt.ylabel("Frequency")
plt.show()


# In[32]:


num_cols = [
    "What is the amount of your monthly allowance?",
    "How much do you spend monthly on Food & Beverages?",
    "Do you spend money on entertainment and subscriptions each month? If yes, how much do you typically spend?",
    "Do you save any portion of your income or allowance regularly? If yes, how much do you save per month?"
]

# 3. Count Plot – Gender
plt.figure(figsize=(6,4))
sns.countplot(x="Gender ", data=df, palette="Set2")  # removed space
plt.title("Gender Distribution")
plt.show()


# In[52]:


# X = all features except target
X = df.drop(columns=["overspender", "total_spend"])

# y = classification target
y = df["overspender"]

# Identify numeric and categorical columns
num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
cat_cols = X.select_dtypes(include=["object"]).columns.tolist()

print("Numeric Columns:", num_cols)
print("Categorical Columns:", cat_cols)


# In[54]:


from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

# Numeric pipeline
num_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

# Categorical pipeline
cat_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

# Combine both
preprocess = ColumnTransformer(
    transformers=[
        ("num", num_transformer, num_cols),
        ("cat", cat_transformer, cat_cols)
    ]
)


# In[56]:


from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


# In[58]:


from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

logistic_model = Pipeline(steps=[
    ("preprocessor", preprocess),
    ("classifier", LogisticRegression(max_iter=1000))
])

# Train
logistic_model.fit(X_train, y_train)

# Predict
y_pred = logistic_model.predict(X_test)

# Evaluation
print("✅ Logistic Regression Results")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))


# In[60]:


from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

rf_model = Pipeline(steps=[
    ("preprocessor", preprocess),
    ("classifier", RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42
    ))
])

# Train model
rf_model.fit(X_train, y_train)

# Predictions
y_pred = rf_model.predict(X_test)

# Evaluation
print("✅ Random Forest Results")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

