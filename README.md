# Fraud Detection with Cost Optimization

## 1. Problem

Financial institutions face significant losses due to fraudulent transactions.  
The objective of this project is to build a machine learning model that detects fraudulent transactions while minimizing overall financial loss.

A key challenge is balancing:
- **False Negatives (FN)** → missed fraud → direct financial loss  
- **False Positives (FP)** → legitimate transactions flagged → customer friction  

---

## 2. Dataset

The dataset contains transactional and behavioral features such as:

- Transaction amount and time
- Merchant category
- Foreign transaction indicator
- Location mismatch
- Device trust score
- Transaction velocity (last 24h)

Target variable:
- `is_fraud` (1 = fraud, 0 = legitimate)

---

## 3. Approach

### Data Preparation
- One-hot encoding for categorical variables
- Train-test split with stratification (imbalanced data)

### Feature Engineering
- High transaction velocity flag
- Risky location behavior (foreign + mismatch)
- Night transaction indicator

---

## 4. Models

Two models were trained and compared:

- Logistic Regression (with scaling)
- Random Forest Classifier

Class imbalance was handled using:
- `class_weight='balanced'`

---

## 5. Evaluation Metrics

Standard metrics:
- Precision
- Recall
- F1-score
- ROC-AUC

### Business-Oriented Metric (Key Differentiator)

A cost function was introduced:

- Cost of False Negative (FN): 100  
- Cost of False Positive (FP): 5  

Total Cost = (FN × 100) + (FP × 5)

---

## 6. Threshold Optimization

Instead of using the default classification threshold (0.5),  
thresholds were tuned to minimize total cost.

Both models were evaluated across multiple thresholds, and the optimal point was selected based on lowest financial loss.

---

## 7. Results

- Random Forest outperformed Logistic Regression in cost-sensitive evaluation
- Optimal threshold significantly reduced financial loss

### Key Result

> Cost reduced by **89%** compared to default threshold (0.5)

---

## 8. Key Insights

- Fraud is strongly associated with:
  - High transaction velocity
  - Foreign transactions combined with location mismatch
- Adjusting classification threshold has a major impact on business outcomes
- Cost-based evaluation is more meaningful than accuracy for fraud detection

---

## 9. Visualizations

### Precision-Recall Curve
![PR Curve](img/pr_curve.png)

### Feature Importance
![Feature Importance](img/feature_importance.png)

---

## 10. How to Run

```bash
pip install -r requirements.txt
python fraud_detection_cost_optimization.py