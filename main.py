import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
print(df.head())

print(df.info())
print(df.describe(include='all'))

target variable distribution 
sns.countplot(x='Churn' , data=df)
plt.title('Churn distribution')
plt.show()
churn rate percentage
churn_rate= df['Churn'].value_counts(normalize=True)*100
print(churn_rate)

# The target variable Churn in this dataset is moderately imbalanced, with approximately 73.5% of the samples labeled
# as "No" and 26.5% labeled as "Yes". While this is not a severely imbalanced dataset, the skew toward the "No" class 
# may still affect model performance, especially in detecting churn cases. This imbalance should be taken into account
# during model development. Techniques such as resampling (e.g., SMOTE or undersampling), adjusting class weights, and
# using appropriate evaluation metrics like F1-score or ROC-AUC can help improve the model's ability to generalize and 
# detect minority class instances effectively.




#now we plot all the categorical data vs churn

categorical_col = [
    'gender',
    'SeniorCitizen',
    'Partner', 
    'Dependents', 
    'PhoneService', 
    'MultipleLines', 
    'InternetService',     
    'OnlineSecurity',
    'OnlineBackup', 
    'DeviceProtection',
    'TechSupport', 
    'StreamingTV', 
    'StreamingMovies',
    'Contract', 
    'PaperlessBilling', 
    'PaymentMethod'
]

for col in categorical_col:
    plt.figure(figsize=(6,3))
    sns.countplot(data=df , x=col,hue= 'Churn')
    plt.title(f'{col} vs Churn')
    plt.xticks(rotation = 30 )
    plt.tight_layout()
    plt.show()
    

#now we take a customer's tenure vs Churn
plt.figure(figsize=(6,3))
sns.histplot(data=df , x='tenure' , hue='Churn',bins=30,kde=True)
plt.title('tenure vs churn')
plt.show()


sns.boxplot(data=df , y='MonthlyCharges' , x="Churn")
plt.show()

now 
TotalCharges column is an object and not a numerical value
so now we hve to change that

print(df['TotalCharges'].dtypes)
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'] , errors='coerce')
sns.boxplot(data=df, x='Churn', y='TotalCharges')
plt.show()

# As we can see in the boxplot above, the higher the value of the column TotalCharges, the smaller the customer churn rate. 
# This is because the column TotalCharges refers to the value of MonthlyCharges * Tenure, which indicates how long the customer 
# has stayed in the subscription. The higher the total charges, the longer their subscription period tends to be.

plt.figure(figsize=(8,5))
sns.histplot(df['MonthlyCharges'], bins = 30,kde=True, color='yellow')
plt.xlabel('monthly charges USD')
plt.ylabel('number of customers')
plt.grid()
plt.show()



# now lets plot a heat map between numerical attributes of the data
numerical_cols = ['tenure', 'MonthlyCharges','TotalCharges']
corr = df[numerical_cols].corr()
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.show()



#lets add some business view 
#churn rate by contract
churn_by_contract = df.groupby('Contract')['Churn'].value_counts(normalize=True).unstack()*100
print(churn_by_contract)

#loyal customers that have subscribed for morw than 12 months
df['LongTermCustomer'] = df['tenure'].apply(lambda x: 1 if x > 12 else 0)
print(df['LongTermCustomer'])

# Create new feature 'MonthlyChargesGroup' that divided the type of Monthly Charges Prices into 4 Class or Group

df['MonthlyChargesGroup']= pd.qcut(df['MonthlyCharges'] , q=4 , labels = ['low', 'medium', 'high', 'very high'])
print(df['MonthlyChargesGroup'])
  

churn_by_price_group = df.groupby('MonthlyChargesGroup')['Churn'].value_counts(normalize=True).unstack()*100
print(churn_by_price_group)

#data cleaning
print(df['TotalCharges'].isnull().sum())
#so nowp you see that we have 11 missing vslues
#handle the missing values in total charges 
df =df.dropna(subset=['TotalCharges'])
print(df['TotalCharges'].isnull().sum())

df['Churn'] = df['Churn'].map({'No' : 0 , 'Yes': 1})
print(df['Churn'])


cat_cols = df.select_dtypes(include=['object']).columns.tolist()
if 'customerID' in cat_cols:
    cat_cols.remove('customerID')
    
if 'Churn' in cat_cols:
    cat_cols.remove('Churn')
    
df_encoded = pd.get_dummies(df , columns=cat_cols, drop_first=True)
    
#normalize the numerical features:

from sklearn.preprocessing import StandardScaler
scalar = StandardScaler()
num_cols = ['tenure' , "MonthlyCharges" , 'TotalCharges']
df_encoded[num_cols] = scalar.fit_transform(df_encoded[num_cols])

#final clean data is now in df_encoded

print(df_encoded.head())

df_encoded['LongTermCustomer'] = df['LongTermCustomer']
print(df_encoded.columns)





#MODEL BUILDING

# import libraries that are needed for model building

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report, roc_curve, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns


# Separate features and targets
X = df_encoded.drop(['Churn', 'customerID', 'MonthlyChargesGroup'], axis=1)
y = df_encoded['Churn']

# Train-Test Split (80% training, 20% testing)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


# Logistic Regression
log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train, y_train)

# Random Forest
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

# XGBoost
xgb_model = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
xgb_model.fit(X_train, y_train)


def evaluate_model(model, X_test, y_test, model_name):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print(f"\n--- {model_name} ---")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Precision:", precision_score(y_test, y_pred))
    print("Recall:", recall_score(y_test, y_pred))
    print("F1 Score:", f1_score(y_test, y_pred))
    print("ROC AUC:", roc_auc_score(y_test, y_prob))

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f"{model_name} - Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plt.plot(fpr, tpr, label=f"{model_name} (AUC = {roc_auc_score(y_test, y_prob):.2f})")
    plt.plot([0,1],[0,1],'--', color='gray')
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"{model_name} - ROC Curve")
    plt.legend()
    plt.show()
    
    
evaluate_model(log_model, X_test, y_test, "Logistic Regression")
evaluate_model(rf_model, X_test, y_test, "Random Forest")
evaluate_model(xgb_model, X_test, y_test, "XGBoost")





importances_rf = rf_model.feature_importances_
features = X.columns
sorted_idx = importances_rf.argsort()[-15:]

plt.figure(figsize=(8,6))
plt.barh(range(len(sorted_idx)), importances_rf[sorted_idx], align='center')
plt.yticks(range(len(sorted_idx)), [features[i] for i in sorted_idx])
plt.title("Top 15 Feature Importances - Random Forest")
plt.xlabel("Importance Score")
plt.show()



importances_rf = rf_model.feature_importances_
features = X.columns
sorted_idx = importances_rf.argsort()[-15:]

plt.figure(figsize=(8,6))
plt.barh(range(len(sorted_idx)), importances_rf[sorted_idx], align='center')
plt.yticks(range(len(sorted_idx)), [features[i] for i in sorted_idx])
plt.title("Top 15 Feature Importances - Random Forest")
plt.xlabel("Importance Score")
plt.show()

