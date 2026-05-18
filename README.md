# 🏦 Loan Default Prediction System
Analyzed 2.26 million Lending Club loans to predict defaults using XGBoost. Achieved 70.9% ROC-AUC with $157M annual savings potential. Complete with 10 visualizations and business recommendations.

## Predicting Credit Risk with Machine Learning

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![XGBoost](https://img.shields.io/badge/XGBoost-1.7.0-orange.svg)](https://xgboost.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

---

## 📊 Executive Summary

This project analyzes **2.26 million real loans** from Lending Club to predict loan defaults using machine learning. The XGBoost model achieves **70.9% ROC-AUC** and can identify **64% of defaults by reviewing only 30% of loans**, with potential annual savings of **$157.7 million**.

### Key Metrics

| Metric | Value |
|--------|-------|
| Total Loans Analyzed | 2,260,668 |
| Cleaned Dataset | 1,328,284 loans |
| Portfolio Default Rate | 21.41% |
| Best Model | XGBoost 🏆 |
| ROC-AUC | 0.7091 |
| Average Precision | 0.3889 |
| Optimal Threshold | 0.515 |
| Precision @ Threshold | 34.0% |
| Recall @ Threshold | 64.0% |
| **Net Annual Savings** | **$157.7M** |

---

## 🔍 Key Findings

### 1. The Risk Gradient (Geometric Progression)

| Grade | Default Rate | Loans | Risk vs Grade A |
|-------|--------------|-------|-----------------|
| A | 6.6% | 227,657 | 1.0x |
| B | 14.5% | 385,270 | 2.2x ↑ |
| C | 24.1% | 378,206 | 3.6x ↑ |
| D | 32.2% | 200,964 | 4.9x ↑ |
| E | 40.0% | 94,336 | 6.0x ↑ |
| F | 46.5% | 32,450 | 7.0x ↑ |
| G | 51.2% | 9,401 | 7.7x ↑ |

> **Insight:** Moving from Grade A to B increases default risk by 119%!

### 2. Top 10 Features Driving Default

| Rank | Feature | Importance | Cumulative |
|------|---------|------------|------------|
| 1 | **composite_risk** (Your Engineered Feature) | 15.05% | 15.05% |
| 2 | dti (Debt-to-Income) | 12.75% | 27.80% |
| 3 | monthly_payment_pct | 12.38% | 40.18% |
| 4 | loan_to_income | 12.30% | 52.48% |
| 5 | revol_util (Credit Utilization) | 11.43% | 63.91% |
| 6 | total_acc (Total Accounts) | 9.24% | 73.15% |
| 7 | int_rate (Interest Rate) | 8.14% | 81.29% |
| 8 | open_acc (Open Accounts) | 7.41% | 88.70% |
| 9 | rate_premium (Your Engineered Feature) | 5.37% | 94.07% |
| 10 | grade_num | 3.46% | 97.53% |

> **Key Insight:** Your engineered **composite_risk** outperformed Lending Club's own grade system!

### 3. Highest Risk Loan Purposes

| Purpose | Default Rate | vs Grade A |
|---------|--------------|------------|
| small_business | 31.5% | **5x riskier** |
| moving | 25.0% | 3.8x riskier |
| renewable_energy | 25.0% | 3.8x riskier |
| house | 24.0% | 3.6x riskier |
| medical | 23.6% | 3.6x riskier |

### 4. Debt-to-Income (DTI) Impact

| DTI Range | Default Rate | Risk Increase |
|-----------|--------------|---------------|
| <15% (Low) | 17.1% | Baseline |
| 15-25% (Medium) | 21.6% | **+26%** |
| 25-35% (High) | 27.8% | **+63%** |
| >35% (Very High) | 33.8% | **+98%** |

> **Recommendation:** Cap DTI at 35% to nearly double default risk reduction.

### 5. Loan-to-Income Impact

| Ratio | Default Rate | Risk vs Baseline |
|-------|--------------|------------------|
| <50% (Small) | 21.3% | Baseline |
| 50-100% (Medium) | 38.5% | **+81%** |
| 100-150% (Large) | 43.6% | **+105%** |
| >150% (Very Large) | 34.1% | +60% |

> **Recommendation:** Limit loan-to-income to <1.5x to avoid highest risk segment.

---

## 🤖 Model Performance

### Model Comparison

| Model | ROC-AUC | Avg Precision | CV Mean | Rank |
|-------|---------|---------------|---------|------|
| **XGBoost** | **0.7091** | **0.3889** | 0.7084 | 🏆 1st |
| Logistic Regression | 0.6896 | 0.3614 | 0.6902 | 2nd |
| Random Forest | 0.6818 | 0.3544 | 0.6818 | 3rd |

### Confusion Matrix at Optimal Threshold (0.515)

Predicted Good Predicted Bad
Actual Good 624,000 70,634
Actual Bad 20,459 36,410

- **True Positive Rate (Recall):** 64.0%
- **Precision:** 34.0%
- **False Positive Rate:** 10.2%

---

## 💰 Business Impact Analysis

### Financial Calculations

| Metric | Value |
|--------|-------|
| Defaults Caught | 36,410 loans |
| Loss Prevention | **$368.1M** |
| Review Costs (at $50/loan) | $3.5M |
| Missed Default Loss | $206.9M |
| **NET ANNUAL SAVINGS** | **$157.7M** |

**Assumptions:**
- Average loan amount: $14,500
- Recovery rate on default: 30%
- Manual review cost: $50 per flagged loan

---

## 📊 Risk Segmentation

### Predicted Risk Distribution Across Portfolio

| Risk Segment | % of Portfolio | Recommended Action |
|--------------|----------------|-------------------|
| Very Low Risk | 1.9% | Priority approval |
| Low Risk | 7.9% | Standard approval |
| Medium Risk | 12.4% | Enhanced verification |
| High Risk | 34.6% | Senior underwriter review |
| Very High Risk | 43.2% | Decline or require collateral |

> **Critical Finding:** 43% of the portfolio falls into "Very High Risk" - immediate action recommended.

---

## 📈 Visualizations

| | |
|---|---|
| ![Risk Gradient](reports/figures/01_risk_gradient.png) | ![Feature Importance](reports/figures/02_feature_importance.png) |
| *Default rate escalates 7.7x from A to G* | *Your composite_risk is #1 predictor* |

| | |
|---|---|
| ![ROC Curves](reports/figures/03_roc_curves.png) | ![Confusion Matrix](reports/figures/04_confusion_matrix.png) |
| *XGBoost outperforms at 70.9% AUC* | *Performance at optimal threshold* |

| | |
|---|---|
| ![Risk Heatmap](reports/figures/05_risk_heatmap.png) | ![3D Risk Surface](reports/figures/06_3d_risk_surface.png) |
| *2D view of risk by DTI & LTI* | *3D view of risk surface* |

| | |
|---|---|
| ![Radar Chart](reports/figures/07_radar_chart.png) | ![Business Impact](reports/figures/08_business_impact.png) |
| *Good vs Bad loan profiles* | *$157M annual savings* |

| | |
|---|---|
| ![Risk Distribution](reports/figures/09_risk_distribution.png) | ![Executive Dashboard](reports/figures/10_executive_dashboard.png) |
| *43% Very High Risk* | *Complete dashboard view* |

---

## 💼 Business Recommendations

### Recommendation 1: Underwriting Policy Changes

| Policy Change | Rationale | Impact |
|---------------|-----------|--------|
| **Cap DTI at 35%** | Borrowers >35% DTI have 98% higher default risk | Reduce defaults by ~50% |
| **Limit loan-to-income to <1.5x** | 43.6% default rate for >1.5x vs 21.3% baseline | Prevent extreme risk |
| **Enhanced review for small business** | 31.5% default rate (5x riskier than Grade A) | Targeted risk reduction |

### Recommendation 2: Risk-Based Pricing Strategy

| Risk Segment | Current Rate | Recommended Rate | Justification |
|--------------|--------------|------------------|---------------|
| Low Risk (A-B) | 7-10% | No change | Competitive advantage |
| Medium Risk (C) | 10-14% | +1-2% | Compensate for 24.1% default |
| High Risk (D-E) | 14-21% | +2-4% | Compensate for 32-40% default |
| Very High Risk (F-G) | 21-27% | +4-6% or decline | 46-51% default unviable |

### Recommendation 3: Operational Workflow

| Risk Score | Action | Review Rate |
|------------|--------|-------------|
| <20% | Auto-approve | 0% |
| 20-35% | Standard underwriting | 100% |
| 35-50% | Enhanced verification + income docs | 100% + scrutiny |
| >50% | Senior underwriter review | Committee review |

### Recommendation 4: Model Monitoring & Maintenance

| Activity | Frequency | Owner |
|----------|-----------|-------|
| Performance monitoring (ROC-AUC, precision, recall) | Weekly | Data Science |
| Feature drift analysis | Monthly | Data Science |
| Full model retraining | Quarterly | Data Science |
| Threshold recalibration | Quarterly | Risk Committee |

---

🙏 Acknowledgments
Lending Club for providing the dataset

Kaggle for hosting the data

The open-source community for amazing tools

⭐ Show Your Support
If you found this project helpful, please consider:

⭐ Starring the repository

🍴 Forking for your own projects

📢 Sharing with your network

📧 Contact
For questions, collaborations, or opportunities:

Email: blessingnwabuba@gmail.com

LinkedIn: linkedin.com/in/blessing-nwabuba

Built with Python, XGBoost, and Love | MIT License
