#!/usr/bin/env python
# coding: utf-8

# In[45]:


import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import GridSearchCV
import warnings
warnings.filterwarnings('ignore')


# In[10]:


df = pd.read_excel("Time_Zone.xlsx")

print(df.head())


df = pd.read_excel("Time_Zone.xlsx")
df.to_csv("output.csv", index=False)

print(df.head())


# In[11]:


df.info()


# In[12]:


# Convert to datetime
df['Pickup_Datetime'] = pd.to_datetime(df['Pickup_Datetime'])
df['Delivery_Datetime'] = pd.to_datetime(df['Delivery_Datetime'])

# Calculate transit time in hours
df['Transit_Time_Hours'] = (
    df['Delivery_Datetime'] - df['Pickup_Datetime']
).dt.total_seconds() / 3600

# Create target variable
df['On_Time'] = np.where(
    df['Transit_Time_Hours'] <= df['Order_Time_SLA_Hours'], 1, 0
)

print(df[['Transit_Time_Hours', 'Order_Time_SLA_Hours', 'On_Time']].head())


# In[14]:


# Extract pickup hour and day
df['Pickup_Hour'] = df['Pickup_Datetime'].dt.hour
df['Pickup_Day'] = df['Pickup_Datetime'].dt.dayofweek

# Drop unnecessary columns
df = df.drop(columns=[
    
    'Pickup_Datetime',
    'Delivery_Datetime',
    'Transit_Time_Hours'
])


# In[15]:


df.info()


# In[17]:


X = df.drop('On_Time', axis=1)
y = df['On_Time']


# In[18]:


X = pd.get_dummies(X, columns=['Zone', 'Courier_Partner'], drop_first=True)


# In[19]:


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# In[21]:


model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)


# In[22]:


y_pred = model.predict(X_test)


# In[23]:


print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# In[25]:


# Probability of class 1 (On_Time)
y_prob = model.predict_proba(X_test)[:, 1]


# In[26]:


roc_auc = roc_auc_score(y_test, y_prob)
print("ROC-AUC Score:", roc_auc)


# In[27]:


fpr, tpr, thresholds = roc_curve(y_test, y_prob)

plt.figure()
plt.plot(fpr, tpr)
plt.plot([0, 1], [0, 1])
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.show()


# In[28]:


print("Accuracy:", accuracy_score(y_test, y_pred))
print("ROC-AUC Score:", roc_auc_score(y_test, y_prob))


#                             Random Forest  

# In[32]:


rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

y_pred_rf = rf_model.predict(X_test)
y_prob_rf = rf_model.predict_proba(X_test)[:, 1]


# In[34]:


rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

y_pred_rf = rf_model.predict(X_test)
y_prob_rf = rf_model.predict_proba(X_test)[:, 1]


# In[36]:



print("Random Forest Accuracy:", accuracy_score(y_test, y_pred_rf))


# In[38]:




print("\nRandom Forest Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_rf))


# In[39]:


print("\nRandom Forest Classification Report:")
print(classification_report(y_test, y_pred_rf))


# In[42]:




fpr_rf, tpr_rf, _ = roc_curve(y_test, y_prob_rf)

plt.figure()

plt.plot(fpr_rf, tpr_rf, label="Random Forest")
plt.plot([0,1],[0,1])
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.show()


# In[43]:


rf_param_grid = {
  'n_estimators': [100, 200],
  'max_depth': [None, 10, 20],
  'min_samples_split': [2, 5],
  'min_samples_leaf': [1, 2]
}


# In[46]:


rf_grid = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid=rf_param_grid,
    cv=5,
    scoring='roc_auc',
    n_jobs=-1
)

rf_grid.fit(X_train, y_train)


# In[47]:


print("Best RF Parameters:", rf_grid.best_params_)
print("Best RF ROC-AUC:", rf_grid.best_score_)


# In[49]:




# Random Forest
best_rf = rf_grid.best_estimator_
y_prob_rf = best_rf.predict_proba(X_test)[:, 1]
print("Tuned RF Test ROC-AUC:", roc_auc_score(y_test, y_prob_rf))


# In[ ]:




