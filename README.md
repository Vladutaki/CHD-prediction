# 🧠 Machine Learning for CHD Prediction

## 📘 Project Overview
This project focuses on applying **Machine Learning algorithms** to predict the 10-year risk of developing Coronary Heart Disease (CHD).

The main goal was to build, analyze, and compare multiple predictive models while going through a full **data science pipeline** — from exploratory data analysis to final evaluation.

---

## 🧩 Objectives
- Implement and compare multiple ML algorithms for binary classification.
- Explore and visualize data distributions and correlations within the CHD dataset.
- Handle missing values, outliers, and redundant attributes.
- Improve data quality through preprocessing and normalization.
- Evaluate each model based on accuracy, precision, recall, and F1-score.

---

## 📊 Dataset: Coronary Heart Disease (CHD)
- **Samples:** ~4000
- **Target Variable:** `chd_risk` (binary: 0 = no risk, 1 = risk)
- **Features:** Age, gender, blood pressure, cholesterol, glucose, BMI, smoking status, diabetes, etc.
- **Goal:** Predict whether a patient is at risk of developing coronary heart disease within 10 years.

---

## ⚙️ Project Workflow

### 1. Data Understanding & Visualization
Exploratory Data Analysis (EDA) was performed to identify:
- Continuous, discrete, and ordinal features
- Missing values and outliers
- Class balance and correlations

#### Example Visualizations:
- **Boxplots** for continuous features to identify outliers.
  ![Boxplot Example](images/boxplot_chd.png)

- **Histograms** for categorical attributes to analyze distributions.
  ![Histogram Example](images/histogram_chd.png)

- **Class balance plots** to assess data imbalance.
  ![Class Balance](images/class_balance_chd.png)

- **Correlation heatmaps** to detect redundant features.
  ![Correlation Matrix](images/correlation_matrix_chd.png)

---

### 2. Data Preprocessing
Steps included:
- **Missing value imputation** using mean, median, or mode.
- **Outlier detection and treatment** using the IQR method.
- **Removal of redundant attributes** identified through correlation analysis.
- **Standardization and normalization** to align numerical feature ranges.

Example tools used:
```python
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
```

## 🤖 Machine Learning Models

- Preprocessing
  - Missing values: mean imputation (SimpleImputer).
  - Outliers: IQR-based detection and mean imputation.
  - Redundant features: removed based on correlation analysis.
  - Scaling: StandardScaler on continuous features.
  - Encoding: The data was already numeric, so no explicit encoding was needed.

- Models and key settings
  - Decision Tree (sklearn)
    - max_depth=5, min_samples_leaf=5, criterion='gini', class_weight='balanced', random_state=42
  - Random Forest (sklearn)
    - n_estimators=100, max_depth=None, min_samples_leaf=1, criterion='gini', class_weight='balanced', max_features='sqrt', random_state=42
  - Logistic Regression (custom, from scratch)
    - Loss: Negative Log-Likelihood (binary)
    - Optimizer: batch gradient descent; learning_rate=0.01; epochs=100
    - Weights init: np.random.randn
    - Prediction: sigmoid(X @ w), threshold 0.5
    - Regularization: none (can add L2/L1 if needed)
  - MLP (sklearn)
    - hidden_layer_sizes=(128, 64, 32), activation='relu', solver='adam'
    - learning_rate_init=0.001, max_iter=300, batch_size=64
    - Regularization: L2 (alpha=0.0001), early_stopping=True, random_state=42

## 📈 Model Evaluation

- Protocol
  - Train/Test splits provided by files (no cross-validation).
  - Features after preprocessing fed to each model; results aggregated in a results DataFrame.

- Metrics
  - Accuracy, Precision, Recall, F1-score; confusion matrix plotted.

- Curves and diagnostics
  - Logistic Regression: tracks NLL on train/test per epoch.
  - MLP: loss curve (train and validation if early stopping); accuracy per epoch.

- Class imbalance
  - Trees/Forest: class_weight='balanced'.
  - Threshold-based prediction at 0.5 for logistic regression.

## ✅ Conclusions

- Random Forest and MLP typically provide the strongest overall performance; Decision Tree is interpretable and fast but less accurate.
- Custom Logistic Regression serves as a solid baseline; scaling helps convergence. Adding L2 regularization would likely improve generalization.
- Preprocessing (imputation, outlier handling, scaling, and removing correlated features) stabilizes training and improves metrics.
- Next steps
  - Add L2/L1 regularization to custom logistic regression.
  - Hyperparameter tuning (GridSearchCV/RandomizedSearchCV) and K-fold cross-validation.
  - Metric extensions: ROC-AUC/PR-AUC.
  - Probability calibration and feature selection; consider imbalance techniques (e.g., SMOTE) if needed.