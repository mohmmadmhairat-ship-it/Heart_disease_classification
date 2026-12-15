# Heart Disease Risk Prediction & Cloud AutoML Benchmarking

An end-to-end supervised machine learning system for early cardiovascular risk screening using clinical and diagnostic features. The project compares a locally engineered **K-Nearest Neighbors (KNN)** pipeline in Python (`Scikit-learn`) against an automated cloud machine learning workflow in **Microsoft Azure Machine Learning Studio (AutoML)** with Responsible AI explainability[cite: 15, 16].

---

## 📋 Overview & Clinical Motivation

Early detection of coronary heart disease allows clinicians to intervene with preventive care before acute cardiac events occur[cite: 15]. This project frames cardiovascular risk assessment as a binary classification task (`target`: `1` = High Risk, `0` = Low Risk) across `13` clinical and diagnostic attributes, progressing through two stages:

1. **Local Baseline & Feature-Engineered Pipeline (`Python` / `Scikit-learn`):** Data deduplication, `StandardScaler` normalization, `OneHotEncoder` / dummy encoding, **Sequential Forward Feature Selection (SFS)**, and iterative $k$-neighbor tuning[cite: 15, 16].
2. **Cloud Benchmarking & Responsible AI (`Microsoft Azure ML`):** Automated feature engineering, multi-algorithm model selection (`VotingEnsemble`, `XGBoost`, `LightGBM`, `RandomForest`), and cohort-level error and feature importance analysis[cite: 15].

---

## 📊 Dataset Summary

- **Dataset:** `cleaned_merged_heart_dataset.csv` (`1,888` raw rows × `14` columns; `13` clinical predictors + `1` binary target)[cite: 16]
- **Data Integrity & Deduplication:**
  - Verified `0` missing values across all `14` columns[cite: 16].
  - Identified and removed `1,286` exact duplicate records, yielding **`602` unique patient profiles** (`421` training / `181` holdout test under a `70/30` split) to prevent data leakage during local KNN evaluation[cite: 16].
- **Clinical Features (`13` Predictors):**
  - **Demographics & Symptoms:** `age`, `sex`, `cp` (chest pain type: typical angina, atypical angina, non-anginal pain, asymptomatic), `exang` (exercise-induced angina)[cite: 16]
  - **Vitals & Blood Chemistry:** `trestbps` (resting blood pressure in mm Hg), `chol` (serum cholesterol in mg/dl), `fbs` (fasting blood sugar > 120 mg/dl)[cite: 16]
  - **Cardiac Diagnostics:** `restecg` (resting ECG results), `thalachh` (maximum heart rate achieved), `oldpeak` (ST depression induced by exercise), `slope` (peak exercise ST segment slope), `ca` (major vessels colored by fluoroscopy, `0–3`), `thal` (thalassemia defect type)[cite: 16]

---

## ⚙️ Methodology & Iterative Optimization

### Stage 1: Local KNN Pipeline (`Python`)
1. **Preprocessing & Encoding:** Standardized continuous variables (`age`, `trestbps`, `chol`, `thalachh`, `oldpeak`) via `StandardScaler` to prevent large-magnitude features (e.g., cholesterol) from dominating Euclidean distance calculations, and one-hot encoded categorical clinical indicators (`34` encoded features total)[cite: 15, 16].
2. **Baseline Hyperparameter Search ($k$ Tuning):** Evaluated $k \in [1, 33]$ on the full feature space; optimal performance occurred at **$k = 7$** (~`77.3%` test accuracy)[cite: 15].
3. **Sequential Feature Selection (SFS) & Re-Tuning:** Applied `SequentialFeatureSelector` to eliminate noisy/redundant dimensions and re-ran $k$ optimization ($k \in [1, 16]$), shifting the optimal neighborhood size to **$k = 3$** and improving test accuracy to **`80.66%`** while reducing inference dimensionality[cite: 15].

### Stage 2: Cloud Experimentation (`Azure Machine Learning AutoML`)
- Configured an Automated ML classification experiment (`heart_disease_knn`) on Azure ML Studio (`Standard` compute cluster)[cite: 15].
- Azure AutoML automatically applied missing-value imputation, `CharGramCountVectorizer` / `LabelEncoder` transformations, `MaxAbsScaler` scaling, and evaluated ensemble and gradient-boosted architectures[cite: 15].

---

## 🏆 Benchmarking & Evaluation Results

### Local KNN vs. Azure AutoML Performance

| Model / Experiment | Environment | Optimal Configuration | Accuracy | Precision | Recall | F1-Score | Weighted AUC |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **KNN (Train Set)** | Local Python | SFS + `k = 3` | 98.57% | 99.49% | 97.51% | 0.9849 | — |
| **KNN (Holdout Test Set)** | Local Python | SFS + `k = 3` | **80.66%** | **81.82%** | **79.12%** | **0.8045** | — |
| **MaxAbsScaler + LightGBM** | Azure AutoML | `min_data_in_leaf = 20` | — | — | — | — | 0.9949 |
| **MaxAbsScaler + XGBoost** | Azure AutoML | `tree_method = auto` | — | — | — | — | 0.9951 |
| **VotingEnsemble (Champion)** | Azure AutoML | Soft-Voting (`XGBoost` + `LightGBM` + Trees) | **96.77%** | **96.78%** | **96.74%** | **0.9676** | **0.9957** |

### Local KNN Holdout Confusion Matrix (`n = 181`)
- **True Negatives (`TN`):** `74` | **False Positives (`FP`):** `16`
- **False Negatives (`FN`):** `19` | **True Positives (`TP`):** `72`[cite: 15]

---

## 🔍 Responsible AI & Key Clinical Drivers

Using Azure Machine Learning's **Responsible AI** dashboard (Error Analysis & Global Feature Importance), the top predictors driving heart disease risk classification were identified as:

1. **`thal` (Thalassemia Defect Type):** Strongest overall predictor of cardiac risk[cite: 15].
2. **`cp` (Chest Pain Type):** Second most influential diagnostic signal[cite: 15].
3. **`ca` (Number of Major Vessels Colored by Fluoroscopy):** Key indicator of coronary narrowing[cite: 15].
4. **`slope` (Slope of Peak Exercise ST Segment):** Critical exercise stress-test marker[cite: 15].

---

## ⚠️ Key Reflections & Future Improvements

- **Generalization & Overfitting:** While local KNN achieved `98.57%` training accuracy versus `80.66%` test accuracy (`17.91%` gap), Azure AutoML's `VotingEnsemble` reduced variance and boosted test accuracy by **`+16.11%`** (`96.77%`)[cite: 15].
- **Deployment Architecture:** Registered the champion AutoML model (`gentlerail41w3f4:1`) in Azure ML Studio for real-time REST API inference and lifecycle monitoring[cite: 15].
- **Future Enhancements:** Explore distance-weighted KNN (`weights='distance'`), Principal Component Analysis (PCA) for dimensionality reduction, and SMOTE/Tomek Links for boundary refinement[cite: 15].

---

## 🚀 Getting Started

### Prerequisites
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

### Running the Local Notebook
1. Clone this repository:
   ```bash
   git clone [https://github.com/mohmmadmhairat-ship-it/Heart_disease_classification.git](https://github.com/mohmmadmhairat-ship-it/Heart_disease_classification.git)
   cd Heart_disease_classification
   ```
2. Open `Heart_Disease_Classification.ipynb` in Jupyter Lab, VS Code, or Google Colab with `cleaned_merged_heart_dataset.csv` in the root directory[cite: 15, 16].
