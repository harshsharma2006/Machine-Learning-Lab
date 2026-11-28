# Machine Learning Lab Practicals

Python implementations for **11 Machine Learning workflows** using `scikit-learn`, `pandas`, `numpy`, `scipy`, and `matplotlib`.

![PCA Iris Output](docs/pca_iris.png)

## Practical List

| # | Script | Algorithm / Technique | Dataset |
|---|---|---|---|
| 01 | `practical_01_titanic_preprocessing.py` | Median `SimpleImputer` & train/test split | Titanic |
| 02 | `practical_02_simple_linear_regression.py` | Simple `LinearRegression` (MAE, MSE, R²) | House Prices |
| 03 | `practical_03_multiple_linear_regression.py` | Multiple `LinearRegression` | Advertising Sales |
| 04 | `practical_04_pca_iris.py` | `StandardScaler` + 2-Component `PCA` | Iris (built-in) |
| 05 | `practical_05_logistic_regression.py` | `LogisticRegression` + confusion matrix | Social Network Ads |
| 06 | `practical_06_knn_diabetes.py` | `KNeighborsClassifier` odd-k sweep (`k=1..15`) | Diabetes |
| 07 | `practical_07_svm_naive_bayes_spam.py` | `TfidfVectorizer` + `LinearSVC` & `MultinomialNB` | Email Spam |
| 08 | `practical_08_decision_tree_breast_cancer.py` | Gini `DecisionTreeClassifier` (`max_depth=4`) + tree plot | Breast Cancer (built-in) |
| 09 | `practical_09_german_credit_classification.py` | `ColumnTransformer` + `Pipeline` + `RandomForestClassifier` | German Credit |
| 10 | `practical_10_kmeans_hierarchical_clustering.py` | `KMeans` + `AgglomerativeClustering` (Ward) + Silhouette Score | Mall Customers |
| 11 | `practical_11_human_activity_recognition.py` | Multi-model comparison (`KNN`, `SVC`, `RandomForest`) | UCI HAR |

## Observed Results (Built-in `scikit-learn` Datasets)

| Practical | Dataset | Observed Output |
|---|---|---|
| `practical_04_pca_iris.py` | Iris `(150, 4)` -> `(150, 2)` | Explained variance ratio: `PC1 = 73.0%`, `PC2 = 22.9%` (**95.9% total**) |
| `practical_08_decision_tree_breast_cancer.py` | Breast Cancer (`114` test samples) | **Accuracy: `93.86%`** (`macro F1 = 0.93`, malignant `F1 = 0.92`, benign `F1 = 0.95`) |

## Setup & Usage

```bash
python -m pip install -r requirements.txt
python practical_04_pca_iris.py
python practical_08_decision_tree_breast_cancer.py
```

## External Dataset Files
For practicals `01–03`, `05–07`, and `09–11`, place the corresponding CSV/TXT files in the repository root before running (`Titanic-Dataset.csv`, `HousePrices.csv`, `Advertising.csv`, `Social_Network_Ads.csv`, `diabetes.csv`, `emails.csv`, `german_credit_data.csv`, `Mall_Customers.csv`, `X_train.txt`, `y_train.txt`).
