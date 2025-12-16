# eda_preprocessing.py
import pandas as pd
import numpy as np

# ----------------------------------------------------------
# 1️⃣ Load the datasets
# ----------------------------------------------------------
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

print("✅ Data loaded successfully!")
print("Train shape:", train.shape)
print("Test shape:", test.shape)

# ----------------------------------------------------------
# 2️⃣ Basic info
# ----------------------------------------------------------
print("\n--- Basic Info ---")
print(train.info())

# ----------------------------------------------------------
# 3️⃣ Check for missing values
# ----------------------------------------------------------
print("\n--- Missing Values Before Handling ---")
print(train.isnull().sum())

# ----------------------------------------------------------
# 4️⃣ Handle missing values
# ----------------------------------------------------------
# Fill numerical columns with median
num_cols = train.select_dtypes(include=np.number).columns
train[num_cols] = train[num_cols].fillna(train[num_cols].median())
test[num_cols] = test[num_cols].fillna(test[num_cols].median())

# Fill categorical columns with mode (most frequent value)
cat_cols = train.select_dtypes(exclude=np.number).columns
train[cat_cols] = train[cat_cols].fillna(train[cat_cols].mode().iloc[0])
test[cat_cols] = test[cat_cols].fillna(test[cat_cols].mode().iloc[0])

print("\n--- Missing Values After Handling ---")
print(train.isnull().sum())

# ----------------------------------------------------------
# 5️⃣ Convert categorical variables to numeric (encoding)
# ----------------------------------------------------------
train = pd.get_dummies(train, drop_first=True)
test = pd.get_dummies(test, drop_first=True)

# Align columns between train and test
train, test = train.align(test, join='inner', axis=1)

print("\n✅ Categorical variables encoded successfully!")

# ----------------------------------------------------------
# 6️⃣ Save cleaned data
# ----------------------------------------------------------
train.to_csv("data/train_cleaned.csv", index=False)
test.to_csv("data/test_cleaned.csv", index=False)

print("\n✅ Cleaned datasets saved to data/train_cleaned.csv and data/test_cleaned.csv")



import matplotlib.pyplot as plt
import seaborn as sns

# Show distribution of Credit Score
plt.figure(figsize=(6,4))
sns.countplot(x='Credit_Score', data=pd.read_csv("data/train.csv"))
plt.title('Distribution of Credit Scores')
plt.show()

# Relationship between Age and Credit Score
plt.figure(figsize=(6,4))
sns.boxplot(x='Credit_Score', y='Age', data=train)
plt.title('Age vs Credit Score')
plt.show()

# Relationship between Annual Income and Credit Score
plt.figure(figsize=(6,4))
sns.boxplot(x='Credit_Score', y='Annual_Income', data=train)
plt.title('Annual Income vs Credit Score')
plt.show()

# Correlation heatmap
plt.figure(figsize=(10,8))
sns.heatmap(train.corr(), cmap='coolwarm', annot=False)
plt.title('Correlation Heatmap')
plt.show()