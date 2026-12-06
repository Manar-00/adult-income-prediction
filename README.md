# 💰 Adult Income Prediction

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white)

Predicting whether a person earns **more than $50K per year** from U.S. census data. The data has mixed feature types, missing values and **class imbalance**.

**Best result: Logistic Regression (class-weighted), F1 (>50K) 0.675, ROC-AUC 0.904**

## Dataset
[UCI Adult (Census Income)](https://archive.ics.uci.edu/dataset/2/adult): 48,842 people, 14 features (6 numeric and 8 categorical: age, education, occupation, hours per week, …). Only **24%** earn >50K, and 3 columns have missing values.

## Approach
1. **Preprocessing pipeline** (`ColumnTransformer`): median and most-frequent imputation, standard scaling for numeric features, one-hot encoding for categorical features. It's fitted on the training set only.
2. **Handling imbalance:** `class_weight='balanced'` for Logistic Regression. The SVMs are trained on a **balanced, undersampled** subset, which also keeps SVM training time manageable.
3. **Supervised models:** Logistic Regression, Gaussian NB, Bernoulli NB, and Linear and RBF SVM tuned with grid search.
4. **Unsupervised models:** K-Means and Agglomerative clustering with dendrograms, compared with the true labels.
5. **Evaluation:** because predicting "<=50K" for everyone already gives 76% accuracy, the main metric is **F1 for the >50K class**, together with ROC-AUC.

## Results
| Model | Accuracy | F1 (>50K) | ROC-AUC |
|---|---|---|---|
| **Logistic Regression** | **0.807** | **0.675** | **0.904** |
| RBF SVM | 0.791 | 0.665 | 0.897 |
| Linear SVM | 0.784 | 0.657 | 0.897 |
| Bernoulli NB | 0.782 | 0.631 | 0.876 |
| Gaussian NB | 0.551 | 0.501 | 0.768 |

<p align="center">
  <img src="images/model_comparison.png" width="48%"/>
  <img src="images/roc_curves.png" width="45%"/>
</p>

**Unsupervised:** K-Means only partly separates the classes (silhouette 0.10), because the two income groups overlap heavily. Single, complete and average linkage put 1,991 of 2,000 people in one cluster.

<p align="center"><img src="images/pca_clusters.png" width="90%"/></p>

The **dendrograms** (500-person sample) confirm this: every linkage method's top split isolates a handful of outliers instead of separating income groups.

<p align="center"><img src="images/dendrograms.png" width="90%"/></p>

## Key takeaways
- **Dealing with the imbalance matters most.** It gives recall above 83% on the >50K class for Logistic Regression and both SVMs.
- The SVMs come within 0.01–0.02 F1 of Logistic Regression while training on only about 2,500 balanced samples.
- Gaussian NB doesn't suit one-hot encoded data: it labels most people as >50K.
- **Next steps:** tree-based ensembles (Random Forest, XGBoost) and decision-threshold tuning.

## How to run
```bash
git clone https://github.com/Manar-00/adult-income-prediction.git
cd adult-income-prediction
pip install -r requirements.txt
jupyter notebook adult_income_prediction.ipynb
```
The dataset is downloaded automatically with `ucimlrepo` (internet connection required).
