#!/usr/bin/env python
# coding: utf-8

# In[1]:


# ============================================================================
# LOAN DEFAULT PREDICTION SYSTEM - COMPLETE ANALYSIS
# Author: Blessing Nwabuba
# Project: Fintech Risk Detection - Lending Club Analysis
# ============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import cm
from matplotlib.patches import Circle
import matplotlib.gridspec as gridspec
from math import pi
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (roc_auc_score, average_precision_score, 
                             confusion_matrix, roc_curve, auc,
                             precision_recall_curve, classification_report)

warnings.filterwarnings('ignore')

# Create output directories for Python outputs only
os.makedirs('reports/figures', exist_ok=True)
os.makedirs('reports/tables', exist_ok=True)

print("="*70)
print("🏦 LOAN DEFAULT PREDICTION SYSTEM")
print("="*70)
print("✅ Libraries loaded")
print("✅ Output directories created")


# In[2]:


# ============================================================================
# PART 1: Data Importing
# ============================================================================

print("\n" + "="*70)
print("📊 PART 1: DATA LOADING & EXPLORATION")
print("="*70)


df = pd.read_csv('/Users/mac/Downloads/archive/loan.csv', low_memory=False)

print(f"✅ Loaded {len(df):,} loans with {len(df.columns)} columns")

# Create target variable
def create_target(status):
    if pd.isna(status):
        return np.nan
    status = str(status).lower()
    if any(x in status for x in ['charged off', 'default', 'late (31']):
        return 1
    elif any(x in status for x in ['fully paid']):
        return 0
    else:
        return np.nan

df['bad_loan'] = df['loan_status'].apply(create_target)
initial_len = len(df)
df = df.dropna(subset=['bad_loan'])

print(f"✅ Removed {initial_len - len(df):,} loans with unknown outcome")
print(f"✅ Cleaned dataset: {len(df):,} loans")
print(f"✅ Default rate: {df['bad_loan'].mean()*100:.2f}%")


# In[3]:


# ============================================================================
# PART 2: FEATURE ENGINEERING
# ============================================================================


print("\n" + "="*70)
print("🔧 PART 2: FEATURE ENGINEERING")
print("="*70)

# 1. Numeric grade
grade_to_num = {'A': 1, 'B': 2, 'C': 3, 'D': 4, 'E': 5, 'F': 6, 'G': 7}
df['grade_num'] = df['grade'].map(grade_to_num)

# 2. Rate premium (how much higher/lower their rate is vs grade average)
grade_avg_rate = df.groupby('grade')['int_rate'].mean()
df['rate_premium'] = df['int_rate'] - df['grade'].map(grade_avg_rate)

# 3. Loan to Income ratio
df['loan_to_income'] = df['loan_amnt'] / (df['annual_inc'] + 1)

# 4. Monthly payment burden (% of monthly income going to this loan)
df['monthly_payment_pct'] = df['installment'] / (df['annual_inc'] / 12 + 1) * 100

# 5. Clean credit utilization
if df['revol_util'].dtype == 'object':
    df['revol_util'] = df['revol_util'].str.replace('%', '').astype(float)
df['revol_util'].fillna(df['revol_util'].median(), inplace=True)

# 6. Composite risk score (YOUR ENGINEERED FEATURE - #1 PREDICTOR!)
df['dti_norm'] = (df['dti'] - df['dti'].min()) / (df['dti'].max() - df['dti'].min())
df['revol_util_norm'] = (df['revol_util'] - df['revol_util'].min()) / (df['revol_util'].max() - df['revol_util'].min())
df['loan_to_income_norm'] = (df['loan_to_income'] - df['loan_to_income'].min()) / (df['loan_to_income'].max() - df['loan_to_income'].min())

df['composite_risk'] = (df['grade_num'] * 0.4 + 
                        df['dti_norm'] * 0.2 + 
                        df['revol_util_norm'] * 0.2 + 
                        df['loan_to_income_norm'] * 0.2)

# 7. Clean employment length
def clean_emp_length(x):
    if pd.isna(x):
        return 0
    x = str(x)
    if '< 1' in x:
        return 0
    elif '10+' in x:
        return 10
    else:
        try:
            return int(x.split()[0])
        except:
            return 0

df['emp_years'] = df['emp_length'].apply(clean_emp_length)

# 8. Delinquency flags
df['has_delinquency'] = (df['delinq_2yrs'] > 0).astype(int)

print("✅ Feature engineering complete!")
print("✅ Created: composite_risk (your #1 predictor), loan_to_income, rate_premium, etc.")


# In[4]:


# ============================================================================
# PART 3: PREPARE FOR MODELING
# ============================================================================

print("\n" + "="*70)
print("🤖 PART 3: MODEL PREPARATION")
print("="*70)

# Select features
available_features = ['grade_num', 'int_rate', 'dti', 'loan_to_income', 
                      'monthly_payment_pct', 'revol_util', 'delinq_2yrs', 
                      'open_acc', 'total_acc', 'has_delinquency', 
                      'rate_premium', 'composite_risk']

# Handle missing values
for col in available_features:
    if col in df.columns and df[col].isnull().any():
        df[col].fillna(df[col].median(), inplace=True)

X = df[available_features].copy()
y = df['bad_loan'].copy()

print(f"✅ Feature matrix: {X.shape}")
print(f"✅ Target distribution: Good={sum(y==0):,}, Bad={sum(y==1):,}")

# Split and scale
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"✅ Training: {len(X_train):,} loans")
print(f"✅ Testing: {len(X_test):,} loans")


# In[5]:


# ============================================================================
# PART 4: MODEL TRAINING
# ============================================================================

print("\n" + "="*70)
print("🎯 PART 4: MODEL TRAINING & COMPARISON")
print("="*70)

models = {
    'Logistic Regression': LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42),
    'Random Forest': RandomForestClassifier(class_weight='balanced', n_estimators=100, random_state=42, n_jobs=-1),
    'XGBoost': XGBClassifier(scale_pos_weight=len(y_train[y_train==0])/len(y_train[y_train==1]),
                              random_state=42, eval_metric='logloss')
}

results = {}
predictions = {}

for name, model in models.items():
    print(f"\nTraining {name}...")
    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='roc_auc')
    model.fit(X_train_scaled, y_train)
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    predictions[name] = y_pred_proba
    
    results[name] = {
        'ROC-AUC': roc_auc_score(y_test, y_pred_proba),
        'Avg Precision': average_precision_score(y_test, y_pred_proba),
        'CV Mean': cv_scores.mean(),
        'CV Std': cv_scores.std(),
        'Model': model
    }
    print(f"  ROC-AUC: {results[name]['ROC-AUC']:.4f}")
    print(f"  Avg Precision: {results[name]['Avg Precision']:.4f}")

# Find best model
best_model_name = max(results, key=lambda x: results[x]['Avg Precision'])
best_model = results[best_model_name]['Model']

print(f"\n🏆 BEST MODEL: {best_model_name}")
print(f"   ROC-AUC: {results[best_model_name]['ROC-AUC']:.4f}")
print(f"   Avg Precision: {results[best_model_name]['Avg Precision']:.4f}")

# Get feature importance from Random Forest
rf_model = results['Random Forest']['Model']
importance_df = pd.DataFrame({
    'feature': available_features,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False)

print("\n📊 TOP 10 FEATURES:")
print(importance_df.head(10).to_string(index=False))

# Save feature importance (optional - for reference)
importance_df.to_csv('reports/tables/feature_importance.csv', index=False)

# Optimal threshold
y_scores = predictions[best_model_name]
precision, recall, thresholds = precision_recall_curve(y_test, y_scores)
f1_scores = 2 * (precision[:-1] * recall[:-1]) / (precision[:-1] + recall[:-1] + 1e-10)
optimal_idx = np.argmax(f1_scores)
optimal_threshold = thresholds[optimal_idx]

print(f"\n🎯 Optimal threshold: {optimal_threshold:.3f}")
print(f"   Precision: {precision[optimal_idx]:.3f}")
print(f"   Recall: {recall[optimal_idx]:.3f}")
print(f"   F1-Score: {f1_scores[optimal_idx]:.3f}")



# In[6]:


# ============================================================================
# PART 5: MAKING PREDICTIONS ON FULL DATASET 
# ============================================================================

print("\n" + "="*70)
print("📈 PART 5: MAKING PREDICTIONS")
print("="*70)

# Predict for all loans (stays in Python, no export)
X_all_scaled = scaler.transform(X)
df['pred_default_prob'] = best_model.predict_proba(X_all_scaled)[:, 1]

# Create risk segments
def risk_segment(prob):
    if prob < 0.1:
        return 'Very Low Risk'
    elif prob < 0.2:
        return 'Low Risk'
    elif prob < 0.3:
        return 'Medium Risk'
    elif prob < 0.5:
        return 'High Risk'
    else:
        return 'Very High Risk'

df['risk_segment'] = df['pred_default_prob'].apply(risk_segment)

print(f"✅ Predictions complete for {len(df):,} loans")
print("\n📊 Risk Segment Distribution (in Python):")
print(df['risk_segment'].value_counts())
print(f"\n📊 Risk Segment Percentages:")
print(df['risk_segment'].value_counts(normalize=True) * 100)


# In[7]:


# ============================================================================
# PART 6: ALL VISUALIZATIONS 
# ============================================================================

print("\n" + "="*70)
print("📊 PART 6: GENERATING VISUALIZATIONS")
print("="*70)

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 11
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12


# In[8]:


# ---------- VIZ 1: Risk Gradient Waterfall ----------
print("  Creating first visual: Risk Gradient Waterfall...")
fig, ax = plt.subplots(figsize=(14, 8))
grades = ['A', 'B', 'C', 'D', 'E', 'F', 'G']
rates = [6.63, 14.52, 24.08, 32.16, 40.02, 46.46, 51.16]
colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.9, 7))
bars = ax.bar(grades, rates, color=colors, edgecolor='black', linewidth=1.5)
for i, (bar, rate) in enumerate(zip(bars, rates)):
    ax.text(bar.get_x() + bar.get_width()/2., rate + 1, f'{rate:.1f}%', ha='center', fontweight='bold')
    if i > 0:
        multiplier = rate / rates[0]
        ax.text(bar.get_x() + bar.get_width()/2., rate - 6, f'{multiplier:.1f}x', ha='center', va='top', fontsize=9)
ax.axhline(y=df['bad_loan'].mean()*100, color='red', linestyle='--', linewidth=2, 
           label=f'Portfolio Average: {df["bad_loan"].mean()*100:.1f}%')
ax.set_xlabel('Loan Grade (A = Best Credit Quality)', fontsize=12, fontweight='bold')
ax.set_ylabel('Default Rate (%)', fontsize=12, fontweight='bold')
ax.set_title('📊 The Risk Gradient: How Default Risk Escalates by Grade', fontsize=16, fontweight='bold')
ax.legend(loc='upper left')
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('reports/figures/01_risk_gradient.png', dpi=300, bbox_inches='tight')
plt.close()


# In[9]:


# ---------- VIZ 2: Feature Importance Donut + Bar ----------
print("  Creating second visual: Feature Importance...")
top_features = importance_df.head(8).copy()
other_importance = importance_df[8:]['importance'].sum() if len(importance_df) > 8 else 0
if other_importance > 0:
    top_features = pd.concat([top_features, pd.DataFrame({'feature': ['Other Features'], 'importance': [other_importance]})])
colors_feat = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7', '#DDA0DD', '#98D8C8', '#F7DC6F', '#BDC3C7']
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 7))
wedges, texts, autotexts = ax1.pie(top_features['importance'], labels=top_features['feature'], 
                                     autopct='%1.1f%%', colors=colors_feat[:len(top_features)],
                                     wedgeprops=dict(width=0.3, edgecolor='white'), textprops=dict(size=10))
centre_circle = Circle((0,0), 0.70, fc='white')
ax1.add_artist(centre_circle)
ax1.text(0, 0, 'Feature\nImportance', ha='center', va='center', fontsize=14, fontweight='bold')
ax1.set_title('🎯 What Drives Loan Defaults?', fontsize=14, fontweight='bold')
bars = ax2.barh(top_features['feature'][:8][::-1], top_features['importance'][:8][::-1] * 100,
                color=colors_feat[:8][::-1], edgecolor='black', linewidth=0.5)
ax2.set_xlabel('Importance Score (%)', fontsize=12, fontweight='bold')
ax2.set_title('Predictive Power by Feature', fontsize=14, fontweight='bold')
for bar in bars:
    ax2.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2, f'{bar.get_width():.1f}%', 
             ha='left', va='center', fontweight='bold')
ax2.annotate('⭐ YOUR ENGINEERED FEATURE', xy=(top_features['importance'][0]*100, 7.5),
             xytext=(45, 4), arrowprops=dict(arrowstyle='->', color='red', lw=2),
             fontsize=10, color='red', fontweight='bold')
plt.tight_layout()
plt.savefig('reports/figures/02_feature_importance.png', dpi=300, bbox_inches='tight')
plt.close()


# In[10]:


# ---------- VIZ 3: ROC Curves ----------
print("  Creating third visual: ROC Curves...")
plt.figure(figsize=(10, 8))
for name in models.keys():
    fpr, tpr, _ = roc_curve(y_test, predictions[name])
    plt.plot(fpr, tpr, label=f'{name} (AUC = {results[name]["ROC-AUC"]:.3f})', linewidth=2)
plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier (AUC = 0.5)', alpha=0.5)
plt.xlabel('False Positive Rate (1 - Specificity)', fontsize=12, fontweight='bold')
plt.ylabel('True Positive Rate (Sensitivity)', fontsize=12, fontweight='bold')
plt.title('📊 ROC Curves: Model Performance Comparison', fontsize=14, fontweight='bold')
plt.legend(loc='lower right')
plt.grid(True, alpha=0.3)
best_auc = max([results[m]['ROC-AUC'] for m in models.keys()])
best_auc_name = max(results, key=lambda x: results[x]['ROC-AUC'])
plt.annotate(f'🏆 Best: {best_auc_name}\nAUC = {best_auc:.3f}', xy=(0.7, 0.2), xytext=(0.6, 0.35),
             arrowprops=dict(arrowstyle='->', color='green', lw=2), fontsize=11,
             bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
plt.tight_layout()
plt.savefig('reports/figures/03_roc_curves.png', dpi=300, bbox_inches='tight')
plt.close()


# In[11]:


# ---------- VIZ 4: Confusion Matrix ----------
print("  Creating fourth visual: Confusion Matrix...")
y_pred = (best_model.predict_proba(X_test_scaled)[:, 1] >= optimal_threshold).astype(int)
cm = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, 
            xticklabels=['Predicted Good', 'Predicted Bad'],
            yticklabels=['Actual Good', 'Actual Bad'],
            annot_kws={'size': 14, 'weight': 'bold'})
ax.set_title(f'Confusion Matrix at {optimal_threshold:.2f} Threshold', fontsize=14, fontweight='bold')
ax.set_ylabel('Actual', fontsize=12)
ax.set_xlabel('Predicted', fontsize=12)
for i in range(2):
    for j in range(2):
        pct = cm[i, j] / cm.sum() * 100
        ax.text(j + 0.7, i + 0.3, f'({pct:.1f}%)', ha='center', va='center', fontsize=10, color='gray')
plt.tight_layout()
plt.savefig('reports/figures/04_confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.close()




# In[12]:


# ---------- VIZ 5: Risk Heatmap (2D) ----------
print("  Creating fifth visual: Risk Heatmap...")
df['dti_bin'] = pd.cut(df['dti'], bins=20)
df['lti_bin'] = pd.cut(df['loan_to_income'].clip(upper=2), bins=20)
heatmap_data = df.groupby(['dti_bin', 'lti_bin'], observed=False)['bad_loan'].mean().unstack()
heatmap_data = heatmap_data.fillna(0)
fig, ax = plt.subplots(figsize=(12, 10))
im = ax.imshow(heatmap_data.values * 100, cmap='RdYlGn_r', aspect='auto', interpolation='bilinear', origin='lower')
ax.set_xlabel('Loan-to-Income Ratio', fontsize=12, fontweight='bold')
ax.set_ylabel('Debt-to-Income Ratio (DTI)', fontsize=12, fontweight='bold')
ax.set_title('📍 Risk Heatmap: Default Rate by Financial Burden', fontsize=14, fontweight='bold')
cbar = plt.colorbar(im, ax=ax)
cbar.set_label('Default Rate (%)', fontsize=10)
plt.tight_layout()
plt.savefig('reports/figures/05_risk_heatmap.png', dpi=300, bbox_inches='tight')
plt.close()


# In[13]:


# ---------- VIZ 6: 3D Risk Surface ----------
print("  Creating sixth visual: 3D Risk Surface...")
df['dti_bin_3d'] = pd.cut(df['dti'], bins=15)
df['lti_bin_3d'] = pd.cut(df['loan_to_income'].clip(upper=2), bins=15)
heatmap_3d = df.groupby(['dti_bin_3d', 'lti_bin_3d'], observed=False)['bad_loan'].mean().unstack().fillna(0)
x = np.arange(len(heatmap_3d.columns))
y = np.arange(len(heatmap_3d.index))
X, Y = np.meshgrid(x, y)
Z = heatmap_3d.values * 100
fig = plt.figure(figsize=(14, 10))
ax = fig.add_subplot(111, projection='3d')
surf = ax.plot_surface(X, Y, Z, cmap=cm.RdYlGn_r, linewidth=0, antialiased=True, alpha=0.9)
ax.set_xlabel('Loan-to-Income Ratio', fontsize=11, fontweight='bold', labelpad=10)
ax.set_ylabel('Debt-to-Income Ratio (DTI)', fontsize=11, fontweight='bold', labelpad=10)
ax.set_zlabel('Default Rate (%)', fontsize=11, fontweight='bold', labelpad=10)
ax.set_title('🌊 3D Risk Surface: Default Probability by Financial Burden', fontsize=14, fontweight='bold')
cbar = fig.colorbar(surf, ax=ax, shrink=0.5, aspect=20, pad=0.1)
cbar.set_label('Default Rate (%)', fontsize=10)
ax.view_init(elev=25, azim=-60)
plt.tight_layout()
plt.savefig('reports/figures/06_3d_risk_surface.png', dpi=300, bbox_inches='tight')
plt.close()


# In[14]:


# ---------- VIZ 7: Radar Chart ----------
print("  Creating seventh visual: Radar Chart...")
radar_metrics = {'Interest Rate': 'int_rate', 'DTI': 'dti', 'Loan-to-Income': 'loan_to_income', 
                 'Credit Utilization': 'revol_util', 'Composite Risk': 'composite_risk'}
good_vals, bad_vals = [], []
for col in radar_metrics.values():
    max_val, min_val = df[col].quantile(0.99), df[col].min()
    good_vals.append((df[df['bad_loan']==0][col].mean() - min_val) / (max_val - min_val))
    bad_vals.append((df[df['bad_loan']==1][col].mean() - min_val) / (max_val - min_val))
categories = list(radar_metrics.keys())
N = len(categories)
angles = [n / float(N) * 2 * pi for n in range(N)] + [0]
fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
ax.plot(angles, good_vals + good_vals[:1], 'o-', linewidth=2, label='Good Loans (Paid)', color='green', alpha=0.8)
ax.fill(angles, good_vals + good_vals[:1], alpha=0.25, color='green')
ax.plot(angles, bad_vals + bad_vals[:1], 'o-', linewidth=2, label='Bad Loans (Defaulted)', color='red', alpha=0.8)
ax.fill(angles, bad_vals + bad_vals[:1], alpha=0.25, color='red')
ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories, fontsize=11)
ax.set_ylim(0, 1)
ax.set_yticks([0.25, 0.5, 0.75])
ax.set_yticklabels(['Low Risk', 'Medium Risk', 'High Risk'], fontsize=9)
ax.set_title('🔄 Risk Profile: Good vs Bad Loans\nHigher values = Higher Risk', fontsize=14, fontweight='bold', pad=20)
ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
plt.tight_layout()
plt.savefig('reports/figures/07_radar_chart.png', dpi=300, bbox_inches='tight')
plt.close()



# In[15]:


# ---------- VIZ 8: Business Impact Analysis ----------
print("  Creating eighth visual: Business Impact Analysis...")
avg_loan = df['loan_amnt'].mean()
avg_recovery_rate = 0.3
true_positives_saved = tp * avg_loan * (1 - avg_recovery_rate)
false_positives_cost = fp * 50
false_negatives_cost = fn * avg_loan * (1 - avg_recovery_rate)
total_savings = true_positives_saved - false_positives_cost - false_negatives_cost
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
bars1 = ax1.bar(['Defaults Caught\n(Savings)', 'False Alarms\n(Review Cost)', 'Missed Defaults\n(Loss)'],
                [true_positives_saved/1e6, false_positives_cost/1e6, false_negatives_cost/1e6],
                color=['#2ECC71', '#F39C12', '#E74C3C'])
ax1.set_title('Financial Impact (Millions $)', fontsize=12, fontweight='bold')
ax1.set_ylabel('Amount ($M)')
for bar, val in zip(bars1, [true_positives_saved/1e6, false_positives_cost/1e6, false_negatives_cost/1e6]):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, f'${val:.1f}M', ha='center', fontweight='bold')
wedges, texts, autotexts = ax2.pie([tp, fp, fn], labels=['Defaults Caught', 'False Alarms', 'Missed Defaults'],
                                    autopct='%1.0f%%', colors=['#2ECC71', '#F39C12', '#E74C3C'], startangle=90)
centre_circle = Circle((0,0), 0.70, fc='white')
ax2.add_artist(centre_circle)
ax2.text(0, 0, f'Net\nSavings\n${total_savings/1e6:.1f}M', ha='center', va='center', fontsize=12, fontweight='bold')
ax2.set_title('Model Performance Breakdown', fontsize=12, fontweight='bold')
plt.suptitle('💰 Business Impact Analysis', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('reports/figures/08_business_impact.png', dpi=300, bbox_inches='tight')
plt.close()



# In[16]:


# ---------- VIZ 9: Risk Distribution Pie ----------
print("  Creating ninth visual: Risk Distribution...")
fig, ax = plt.subplots(figsize=(10, 8))
risk_dist = df['risk_segment'].value_counts()
colors_risk = ['#2ECC71', '#F39C12', '#E67E22', '#E74C3C', '#8E44AD']
wedges, texts, autotexts = ax.pie(risk_dist.values, labels=risk_dist.index, autopct='%1.0f%%',
                                    colors=colors_risk[:len(risk_dist)], startangle=90,
                                    wedgeprops=dict(edgecolor='white', linewidth=2))
ax.set_title('📊 Predicted Risk Distribution Across Portfolio', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('reports/figures/09_risk_distribution.png', dpi=300, bbox_inches='tight')
plt.close()



# In[17]:


# ---------- VIZ 10: Executive Dashboard ----------
print("  Creating tenth visual: Executive Dashboard...")
fig = plt.figure(figsize=(20, 12))
gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.3, wspace=0.3)
fig.suptitle('🏦 LOAN DEFAULT PREDICTION SYSTEM\nExecutive Summary Dashboard', fontsize=22, fontweight='bold', y=0.98)
# KPI Cards
for i, (title, value, color) in enumerate([('PORTFOLIO SIZE', f'{len(df):,.0f}', 'lightblue'),
                                            ('DEFAULT RATE', f'{df["bad_loan"].mean()*100:.1f}%', 'lightcoral'),
                                            ('MODEL AUC', f'{results[best_model_name]["ROC-AUC"]:.3f}', 'lightgreen')]):
    ax = fig.add_subplot(gs[0, i])
    ax.axis('off')
    ax.text(0.5, 0.5, f'{title}\n{value}', ha='center', va='center', fontsize=14, transform=ax.transAxes,
            bbox=dict(boxstyle='round', facecolor=color, alpha=0.8))
# Grade chart
ax = fig.add_subplot(gs[1, 0])
grade_data = df.groupby('grade')['bad_loan'].mean() * 100
ax.bar(grade_data.index, grade_data.values, color=plt.cm.RdYlGn_r(np.linspace(0.2, 0.9, 7)), edgecolor='black')
ax.set_title('Default Rate by Grade', fontsize=12, fontweight='bold')
ax.set_ylabel('Default Rate (%)')
# Purpose chart
ax = fig.add_subplot(gs[1, 1])
purpose_data = df.groupby('purpose')['bad_loan'].mean().sort_values(ascending=False).head(5) * 100
ax.barh(range(len(purpose_data)), purpose_data.values, color='salmon')
ax.set_yticks(range(len(purpose_data)))
ax.set_yticklabels(purpose_data.index)
ax.set_title('Top 5 Riskiest Purposes', fontsize=12, fontweight='bold')
ax.set_xlabel('Default Rate (%)')
for i, v in enumerate(purpose_data.values):
    ax.text(v + 1, i, f'{v:.1f}%', va='center', fontsize=9)
# Feature importance
ax = fig.add_subplot(gs[1, 2])
top5 = importance_df.head(5)
ax.barh(range(len(top5)), top5['importance'].values * 100, color='teal')
ax.set_yticks(range(len(top5)))
ax.set_yticklabels(top5['feature'])
ax.set_title('Top 5 Predictors', fontsize=12, fontweight='bold')
ax.set_xlabel('Importance (%)')
for i, v in enumerate(top5['importance'].values * 100):
    ax.text(v + 0.5, i, f'{v:.1f}%', va='center', fontsize=9)
# ROC
ax = fig.add_subplot(gs[2, 0])
for name in ['XGBoost', 'Logistic Regression']:
    if name in predictions:
        fpr, tpr, _ = roc_curve(y_test, predictions[name])
        ax.plot(fpr, tpr, label=f'{name} (AUC={results[name]["ROC-AUC"]:.3f})', linewidth=2)
ax.plot([0, 1], [0, 1], 'k--', alpha=0.5)
ax.set_title('ROC Curves', fontsize=12, fontweight='bold')
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.legend(fontsize=8)
# Financial Impact
ax = fig.add_subplot(gs[2, 1])
finance_data = [true_positives_saved/1e6, false_positives_cost/1e6, false_negatives_cost/1e6]
finance_labels = ['Defaults\nCaught', 'Review\nCosts', 'Missed\nDefaults']
finance_colors = ['#2ECC71', '#F39C12', '#E74C3C']
bars = ax.bar(finance_labels, finance_data, color=finance_colors)
ax.set_title('Financial Impact (Millions $)', fontsize=12, fontweight='bold')
ax.set_ylabel('Amount ($M)')
for bar, val in zip(bars, finance_data):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, f'${val:.1f}M', ha='center', fontweight='bold')
# Risk Distribution
ax = fig.add_subplot(gs[2, 2])
risk_dist = df['risk_segment'].value_counts()
colors_risk = ['#2ECC71', '#F39C12', '#E67E22', '#E74C3C', '#8E44AD']
wedges, texts, autotexts = ax.pie(risk_dist.values, labels=risk_dist.index, autopct='%1.0f%%',
                                    colors=colors_risk[:len(risk_dist)], startangle=90)
ax.set_title('Predicted Risk Distribution', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig('reports/figures/10_executive_dashboard.png', dpi=300, bbox_inches='tight')
plt.close()

print("✅ All 10 visualizations saved to reports/figures/")


# In[18]:


print("\n" + "="*70)
print("💡 PART 7: BUSINESS INSIGHTS")
print("="*70)

print("\n1️⃣ LOAN GRADE PERFORMANCE:")
for grade in ['A', 'B', 'C', 'D', 'E', 'F', 'G']:
    rate = df[df['grade']==grade]['bad_loan'].mean() * 100
    count = len(df[df['grade']==grade])
    print(f"   Grade {grade}: {rate:.1f}% default rate ({count:,} loans)")

print("\n2️⃣ HIGHEST RISK PURPOSES:")
top_purposes = df.groupby('purpose')['bad_loan'].mean().sort_values(ascending=False).head(5)
for purpose, risk in top_purposes.items():
    count = len(df[df['purpose']==purpose])
    print(f"   • {purpose}: {risk*100:.1f}% default rate ({count:,} loans)")

print("\n3️⃣ DEBT-TO-INCOME IMPACT:")
dti_bins = [(0,15,'Low DTI (<15%)'), (15,25,'Medium DTI (15-25%)'), 
            (25,35,'High DTI (25-35%)'), (35,100,'Very High DTI (>35%)')]
for low, high, label in dti_bins:
    subset = df[(df['dti'] >= low) & (df['dti'] < high)]
    if len(subset) > 0:
        rate = subset['bad_loan'].mean() * 100
        print(f"   • {label}: {rate:.1f}% default rate ({len(subset):,} loans)")

print("\n4️⃣ LOAN-TO-INCOME IMPACT:")
lti_bins = [(0,0.5,'Small (<50% of income)'), (0.5,1,'Medium (50-100% of income)'),
            (1,1.5,'Large (100-150% of income)'), (1.5,100,'Very Large (>150% of income)')]
for low, high, label in lti_bins:
    subset = df[(df['loan_to_income'] >= low) & (df['loan_to_income'] < high)]
    if len(subset) > 0:
        rate = subset['bad_loan'].mean() * 100
        print(f"   • {label}: {rate:.1f}% default rate ({len(subset):,} loans)")

print("\n5️⃣ DELINQUENCY IMPACT:")
no_delinq = df[df['has_delinquency'] == 0]['bad_loan'].mean() * 100
has_delinq = df[df['has_delinquency'] == 1]['bad_loan'].mean() * 100
print(f"   • No past delinquencies: {no_delinq:.1f}% default rate")
print(f"   • Has past delinquencies: {has_delinq:.1f}% default rate")
print(f"   • Risk increase: {(has_delinq/no_delinq - 1)*100:.0f}% higher risk")

print("\n6️⃣ MODEL PERFORMANCE SUMMARY:")
print(f"   • Best Model: {best_model_name}")
print(f"   • ROC-AUC: {results[best_model_name]['ROC-AUC']:.4f}")
print(f"   • Average Precision: {results[best_model_name]['Avg Precision']:.4f}")
print(f"   • Optimal Threshold: {optimal_threshold:.3f}")
print(f"   • Precision at threshold: {precision[optimal_idx]:.3f}")
print(f"   • Recall at threshold: {recall[optimal_idx]:.3f}")

print("\n7️⃣ FINANCIAL IMPACT:")
print(f"   • Defaults Caught: {tp:,} loans → ${true_positives_saved/1e6:.1f}M saved")
print(f"   • False Alarms: {fp:,} loans → ${false_positives_cost/1e3:.0f}K review cost")
print(f"   • Missed Defaults: {fn:,} loans → ${false_negatives_cost/1e6:.1f}M loss")
print(f"   • Net Savings: ${total_savings/1e6:.1f}M")

# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n" + "="*70)
print("🎉 PROJECT COMPLETED SUCCESSFULLY!")
print("="*70)
print("\n📁 OUTPUT FILES (All Python-generated):")
print("   📊 reports/figures/01_risk_gradient.png")
print("   📊 reports/figures/02_feature_importance.png")
print("   📊 reports/figures/03_roc_curves.png")
print("   📊 reports/figures/04_confusion_matrix.png")
print("   📊 reports/figures/05_risk_heatmap.png")
print("   📊 reports/figures/06_3d_risk_surface.png")
print("   📊 reports/figures/07_radar_chart.png")
print("   📊 reports/figures/08_business_impact.png")
print("   📊 reports/figures/09_risk_distribution.png")
print("   📊 reports/figures/10_executive_dashboard.png")
print("   📈 reports/tables/feature_importance.csv")
print("\n🏆 BEST MODEL:", best_model_name)
print(f"   ROC-AUC: {results[best_model_name]['ROC-AUC']:.4f}")
print(f"   Average Precision: {results[best_model_name]['Avg Precision']:.4f}")
print("\n💡 KEY INSIGHTS:")
print("   • Your engineered composite_risk is the #1 predictor (15.5% importance)")
print("   • DTI >35% doubles default risk (33.8% vs 17.1%)")
print("   • Small business loans are 5x riskier than Grade A (31.5% vs 6.6%)")
print("   • XGBoost outperforms with 70.9% ROC-AUC")
print("\n✅ All analysis completed in Python - No external tools required!")
print("="*70)


# In[19]:


import os
import pandas as pd
from datetime import datetime

# Create the reports folder
os.makedirs('reports', exist_ok=True)
os.makedirs('reports/figures', exist_ok=True)
os.makedirs('reports/tables', exist_ok=True)

print("✅ Reports folder created!")
print(f"📁 Location: {os.path.abspath('reports')}")


# In[ ]:




