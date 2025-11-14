# Basic Libraries 
import pandas as pd
import numpy as np
#  Visualization (for graphs, charts, heatmaps)
import matplotlib.pyplot as plt
import seaborn as sns
#  Data Preprocessing & Splitting
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
#  Machine Learning Models
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
#  Model Evaluation Metrics
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score
)
# Hyperparameter Tuning 
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
import warnings
warnings.filterwarnings("ignore")

 #Load the dataset
data = pd.read_csv('customer_purchase_data.csv')
# Display first few rows
data
# Display info about data
data.info()
# Check for missing values
data.isnull().sum()
data.columns
data.describe()
# Check for missing values
print(data.isnull().sum())

# Check for duplicates
print(data.duplicated().sum())

# Remove duplicates if any
data = data.drop_duplicates()

sns.histplot(data['Age'], bins=20, kde=True)
plt.title("Age Distribution")

sns.countplot(x='Gender', data=data)
plt.title("Gender Distribution")

sns.countplot(x='PurchaseStatus', data=data)
plt.title("Purchase Status Distribution")

sns.boxplot(x='PurchaseStatus', y='AnnualIncome', data=data)
plt.title("Annual Income vs Purchase Status")

sns.barplot(x='LoyaltyProgram', y='PurchaseStatus', data=data)
plt.title("Loyalty Program vs Purchase Rate")

sns.barplot(x='DiscountsAvailed', y='PurchaseStatus', data=data)
plt.title("Discounts Availed vs Purchase Status")

plt.figure(figsize=(10,6))
sns.heatmap(data.corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")

# Split features and target
X = data.drop('PurchaseStatus', axis=1)
y = data['PurchaseStatus']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale numerical data
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train_scaled, y_train)
y_pred_log = log_model.predict(X_test_scaled)

print("Logistic Regression Accuracy:", accuracy_score(y_test, y_pred_log))
print("Classification Report:\n", classification_report(y_test, y_pred_log, digits=4))

svm_model = SVC()
svm_model.fit(X_train_scaled, y_train)
y_pred_svm = svm_model.predict(X_test_scaled)

print("SVM Accuracy:", accuracy_score(y_test, y_pred_svm))
print("Classification Report:\n", classification_report(y_test, y_pred_svm, digits=4))

knn_model = KNeighborsClassifier(n_neighbors=5)
knn_model.fit(X_train_scaled, y_train)
y_pred_knn = knn_model.predict(X_test_scaled)

print("KNN Accuracy:", accuracy_score(y_test, y_pred_knn))
print("Classification Report:\n", classification_report(y_test, y_pred_knn, digits=4))

dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train_scaled, y_train)
y_pred_dt = dt_model.predict(X_test_scaled)

print("Decision Tree Accuracy:", accuracy_score(y_test, y_pred_dt))
print("Classification Report:\n", classification_report(y_test, y_pred_dt, digits=4))

# Optional: show simple tree depth / number of leaves
print("Tree depth:", dt_model.get_depth(), "  Num leaves:", dt_model.get_n_leaves())

rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train_scaled, y_train)
y_pred_rf = rf_model.predict(X_test_scaled)

print("Random Forest Accuracy:", accuracy_score(y_test, y_pred_rf))
print("Classification Report:\n", classification_report(y_test, y_pred_rf, digits=4))

# Feature importances (if original X has column names)
try:
    feature_names = X.columns.tolist()
except Exception:
    feature_names = [f"f{i}" for i in range(X_train_scaled.shape[1])]
imp = rf_model.feature_importances_
imp_df = pd.DataFrame({"feature": feature_names, "importance": imp}).sort_values("importance", ascending=False)
print("\nTop features (Random Forest):\n", imp_df.head(8).to_string(index=False))

xgb_model = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
xgb_model.fit(X_train_scaled, y_train)
y_pred_xgb = xgb_model.predict(X_test_scaled)

print("XGBoost Accuracy:", accuracy_score(y_test, y_pred_xgb))
print("Classification Report:\n", classification_report(y_test, y_pred_xgb, digits=4))

# Feature importances (XGBoost)
try:
    feature_names = X.columns.tolist()
except Exception:
    feature_names = [f"f{i}" for i in range(X_train_scaled.shape[1])]
if hasattr(xgb_model, "feature_importances_"):
    imp = xgb_model.feature_importances_
    imp_df = pd.DataFrame({"feature": feature_names, "importance": imp}).sort_values("importance", ascending=False)
    print("\nTop features (XGBoost):\n", imp_df.head(8).to_string(index=False))

# Define all models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "SVM": SVC(),
    "KNN": KNeighborsClassifier(),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(),
    "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss')
}

# Train and test each model
results = {}

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    results[name] = acc

# Show results
results_df = pd.DataFrame(list(results.items()), columns=["Model", "Accuracy"]).sort_values(by="Accuracy", ascending=False)
print(results_df)

# Show the best model
best_model = results_df.iloc[0]
print(f"\n✅ Best Model: {best_model['Model']} with Accuracy = {best_model['Accuracy']:.4f}")

plt.figure(figsize=(8,5))
plt.bar(results_df['Model'], results_df['Accuracy'], color='skyblue', edgecolor='black')
plt.title("Model Accuracy Comparison", fontsize=14)
plt.xlabel("Machine Learning Models", fontsize=12)
plt.ylabel("Accuracy", fontsize=12)
plt.xticks(rotation=30, ha='right')

# Highlight best model
best_model = results_df.iloc[0]
plt.bar(best_model['Model'], best_model['Accuracy'], color='limegreen', edgecolor='black')

# Annotate accuracy values on top of bars
for i, row in results_df.iterrows():
    plt.text(i, row['Accuracy'] + 0.005, f"{row['Accuracy']:.2f}", ha='center', fontsize=10)

plt.tight_layout()
plt.show()

print(f"\n✅ Best Model: {best_model['Model']} with Accuracy = {best_model['Accuracy']:.4f}")

