import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    ConfusionMatrixDisplay
)

from sklearn.utils import resample

import pickle
import warnings
warnings.filterwarnings('ignore')

print(" All libraries loaded successfully!")

df = pd.read_csv(r'E:\prinston\prinston\archive\creditcard.csv')

print(f"Dataset shape: {df.shape}")

print(f"\nFraud cases   : {df['Class'].sum():,}")
print(f"Legit cases   : {(df['Class']==0).sum():,}")

print("\nFirst 5 rows:")
print(df.head())


FEATURE_NAMES = {
    'V1': 'Merchant_Category_Score',
    'V2': 'Transaction_Velocity',
    'V3': 'Spending_Pattern',
    'V4': 'Card_Usage_Frequency',
    'V5': 'Geographic_Risk_Score',
    'V6': 'Billing_Address_Match',
    'V7': 'Online_Transaction_Flag',
    'V8': 'Device_Trust_Score',
    'V9': 'Time_Since_Last_Txn',
    'V10': 'Account_Age_Score',
    'V11': 'Daily_Spending_Limit_Usage',
    'V12': 'International_Txn_Flag',
    'V13': 'Merchant_Reputation',
    'V14': 'Card_Present_Flag',
    'V15': 'Decline_Rate',
    'V16': 'Chargeback_History',
    'V17': 'Unusual_Hour_Flag',
    'V18': 'IP_Risk_Score',
    'V19': 'Multiple_Cards_Flag',
    'V20': 'Transaction_Frequency',
    'V21': 'User_Behavior_Score',
    'V22': 'Browser_Risk_Score',
    'V23': 'Email_Mismatch_Score',
    'V24': 'Phone_Verification_Score',
    'V25': 'Address_Verification_Score',
    'V26': 'Velocity_Check_Score',
    'V27': 'Fraud_Model_Score_A',
    'V28': 'Fraud_Model_Score_B',
    'Amount': 'Transaction_Amount',
    'Time': 'Seconds_Since_First_Txn'
}

# Rename columns

df_named = df.rename(columns=FEATURE_NAMES)

print(' Columns renamed successfully!')

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
fig.suptitle('Class Distribution', fontsize=14, fontweight='bold')

counts = df['Class'].value_counts()
colors = ['#4CAF50', '#F44336']

# Bar Plot
axes[0].bar(['Legitimate', 'Fraud'], counts.values,
            color=colors,
            edgecolor='white')

axes[0].set_ylabel('Number of Transactions')
axes[0].set_title('Transaction Count')

# Pie Chart
axes[1].pie(counts.values,
            labels=['Legitimate', 'Fraud'],
            colors=colors,
            autopct='%1.3f%%',
            startangle=90)

axes[1].set_title('Proportion')

plt.tight_layout()
plt.show()

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
fig.suptitle('Feature Distribution by Transaction Type',
             fontsize=14,
             fontweight='bold')

features_to_plot = ['Amount', 'V1', 'V3', 'V4', 'V12', 'V14']

labels = [
    'Transaction Amount',
    'Merchant Category Score',
    'Spending Pattern',
    'Card Usage Frequency',
    'International Txn Flag',
    'Card Present Flag'
]

for ax, feat, label in zip(axes.flatten(), features_to_plot, labels):

    legit = df[df['Class'] == 0][feat]
    fraud = df[df['Class'] == 1][feat]

    bp = ax.boxplot(
        [legit, fraud],
        labels=['Legitimate', 'Fraud'],
        patch_artist=True
    )

    bp['boxes'][0].set_facecolor('#A5D6A7')
    bp['boxes'][1].set_facecolor('#EF9A9A')

    ax.set_title(label)
    ax.grid(alpha=0.3)

plt.tight_layout()
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

sample_legit = df[df['Class'] == 0].sample(2000, random_state=42)
sample_fraud = df[df['Class'] == 1]

plots = [
    ('V1', 'V3', 'Merchant Category Score', 'Spending Pattern'),
    ('Amount', 'V14', 'Transaction Amount', 'Card Present Flag')
]

for ax, (x_feat, y_feat, xlabel, ylabel) in zip(axes, plots):

    ax.scatter(sample_legit[x_feat],
               sample_legit[y_feat],
               alpha=0.3,
               c='#4CAF50',
               s=10,
               label='Legitimate')

    ax.scatter(sample_fraud[x_feat],
               sample_fraud[y_feat],
               alpha=0.8,
               c='#F44336',
               s=20,
               label='Fraud')

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(alpha=0.3)

plt.tight_layout()
plt.show()

pair_features = ['V1', 'V3', 'V4', 'V12', 'V14', 'Amount', 'Class']

sample = pd.concat([
    df[df['Class'] == 0].sample(500, random_state=42),
    df[df['Class'] == 1]
])[pair_features]

sample['Transaction Type'] = sample['Class'].map({
    0: 'Legitimate',
    1: 'Fraud'
})

sns.pairplot(
    sample.drop('Class', axis=1),
    hue='Transaction Type',
    palette={
        'Legitimate': '#4CAF50',
        'Fraud': '#F44336'
    },
    plot_kws={'alpha': 0.5, 's': 15},
    diag_kind='kde'
)

plt.show()

feature_cols = [c for c in df.columns if c not in ['Class', 'Time']]

X = df[feature_cols].copy()
y = df['Class']

# Scale Amount column
scaler = StandardScaler()
X['Amount'] = scaler.fit_transform(X[['Amount']])

# Save scaler
with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

# Combine X and y
balanced_df = pd.concat([X, y], axis=1)

majority = balanced_df[balanced_df['Class'] == 0]
minority = balanced_df[balanced_df['Class'] == 1]

# Oversample minority class
minority_upsampled = resample(
    minority,
    replace=True,
    n_samples=len(majority),
    random_state=42
)

upsampled_df = pd.concat([majority, minority_upsampled])

X_bal = upsampled_df.drop('Class', axis=1)
y_bal = upsampled_df['Class']

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X_bal,
    y_bal,
    test_size=0.2,
    random_state=42,
    stratify=y_bal
)

print(' Data balanced and split successfully!')

#Logistic Regression Model
lr_model = LogisticRegression(max_iter=1000, random_state=42)

lr_model.fit(X_train, y_train)

# Predictions

y_pred_lr = lr_model.predict(X_test)
y_prob_lr = lr_model.predict_proba(X_test)[:, 1]

print('=== Logistic Regression Results ===')
print(classification_report(y_test, y_pred_lr))

print(f'ROC-AUC Score: {roc_auc_score(y_test, y_prob_lr):.4f}')

# Save model
with open('lr_model.pkl', 'wb') as f:
    pickle.dump(lr_model, f)

print(' Logistic Regression model saved!')

#Random Forest Model
rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train, y_train)

# Predictions

y_pred_rf = rf_model.predict(X_test)
y_prob_rf = rf_model.predict_proba(X_test)[:, 1]

print('=== Random Forest Results ===')
print(classification_report(y_test, y_pred_rf))

print(f'ROC-AUC Score: {roc_auc_score(y_test, y_prob_rf):.4f}')

# Save model
with open('rf_model.pkl', 'wb') as f:
    pickle.dump(rf_model, f)

print(' Random Forest model saved!')

#Model Evaluation
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Model Evaluation', fontsize=15, fontweight='bold')

# Confusion Matrices
for ax, y_pred, title in zip(
    [axes[0][0], axes[0][1]],
    [y_pred_lr, y_pred_rf],
    ['Logistic Regression', 'Random Forest']
):

    cm = confusion_matrix(y_test, y_pred)

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=['Legitimate', 'Fraud']
    )

    disp.plot(ax=ax, colorbar=False, cmap='Blues')
    ax.set_title(title)

# ROC Curve
ax_roc = axes[1][0]

for y_prob, label in [
    (y_prob_lr, 'Logistic Regression'),
    (y_prob_rf, 'Random Forest')
]:

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc = roc_auc_score(y_test, y_prob)

    ax_roc.plot(fpr, tpr, linewidth=2,
                label=f'{label} (AUC={auc:.3f})')

ax_roc.plot([0, 1], [0, 1], 'k--')
ax_roc.set_xlabel('False Positive Rate')
ax_roc.set_ylabel('True Positive Rate')
ax_roc.set_title('ROC Curve')
ax_roc.legend()
ax_roc.grid(alpha=0.3)

# Feature Importance
importance = pd.Series(
    rf_model.feature_importances_,
    index=X_train.columns
)

importance.nlargest(10).sort_values().plot(
    kind='barh',
    ax=axes[1][1]
)

axes[1][1].set_title('Top 10 Important Features')

plt.tight_layout()
plt.show()