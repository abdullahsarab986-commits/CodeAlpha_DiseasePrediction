# 🏥 Disease Prediction from Medical Data — CodeAlpha Internship Task 4

A machine learning project that predicts the likelihood of diseases from patient medical data using multiple classification algorithms.

---

## 📌 Objective
Predict the possibility of diseases (Diabetes, Heart Disease, Breast Cancer) based on patient health data.

## 🛠️ Tech Stack
| Tool | Purpose |
|------|---------|
| Python 3.8+ | Core language |
| Scikit-learn | ML algorithms & datasets |
| Pandas & NumPy | Data processing |
| Matplotlib & Seaborn | Visualization |

## 🗂️ Datasets Used
| Dataset | Samples | Features | Source |
|---------|---------|----------|--------|
| Pima Indians Diabetes | 768 | 8 | UCI ML Repository (equivalent) |
| Cleveland Heart Disease | 303 | 13 | UCI ML Repository (equivalent) |
| Wisconsin Breast Cancer | 569 | 30 | sklearn built-in (real dataset) |

## 🔑 Key Features
**Diabetes:** Glucose, BMI, Insulin, Age, Blood Pressure, Diabetes Pedigree Function  
**Heart Disease:** Age, Chest Pain Type, Cholesterol, Max Heart Rate, ST Depression  
**Breast Cancer:** 30 computed features (radius, texture, perimeter, area, smoothness, etc.)

## 🤖 Models Trained
| Model | Notes |
|-------|-------|
| Logistic Regression | Baseline, interpretable |
| SVM (RBF Kernel) | Strong on small medical datasets |
| Random Forest | Robust ensemble model |
| Gradient Boosting | XGBoost-equivalent, best performer |

## 📊 Evaluation Metrics
- Accuracy, Precision, Recall, F1-Score
- ROC-AUC Score
- 5-Fold Cross-Validation AUC (Mean ± Std)

## 🚀 How to Run

```bash
# 1. Clone this repository
git clone https://github.com/YOUR_USERNAME/CodeAlpha_DiseasePrediction
cd CodeAlpha_DiseasePrediction

# 2. Install dependencies
pip install numpy pandas matplotlib seaborn scikit-learn

# 3. Run the model
python disease_prediction.py
```

## 📁 Output Files
| File | Description |
|------|-------------|
| `eda_diabetes_prediction.png` | EDA for Diabetes dataset |
| `eda_heart_disease_prediction.png` | EDA for Heart Disease dataset |
| `eda_breast_cancer_detection.png` | EDA for Breast Cancer dataset |
| `results_diabetes_prediction.png` | Model results for Diabetes |
| `results_heart_disease_prediction.png` | Model results for Heart Disease |
| `results_breast_cancer_detection.png` | Model results for Breast Cancer |

## 📈 Results Summary
- **Gradient Boosting** consistently achieves top ROC-AUC across all datasets
- **SVM** performs strongly on the Breast Cancer dataset (high-dimensional data)
- 5-fold CV confirms models generalize well without overfitting

---

> 🏢 **CodeAlpha Internship** — Machine Learning Domain  
> 📧 services@codealpha.tech | 🌐 www.codealpha.tech
