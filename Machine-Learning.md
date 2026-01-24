

# CSharpNumerics Machine Learning

CSharpNumerics includes a **lightweight, fully numerical machine learning framework** designed for **research, experimentation, and educational use**.
The focus is on **transparency**, **mathematical clarity**, and **pipeline-based model evaluation** — not black-box automation.

All models are implemented directly on top of the library’s **Matrix** and **Vector** primitives.

Models can be combined with:

* **Scalers** (e.g. `StandardScaler`)
* **Feature selectors** (e.g. `SelectKBest`)
* **Cross-validation strategies**
* **Hyperparameter search grids**

---

## ➡️ Pipelines

```csharp
var pipelineGrid = new PipelineGrid()
    .AddModel<RandomForest>(g => g
        .Add("NumTrees", 50, 100, 200)
        .Add("MaxDepth", 5, 8, 10))
    .AddModel<Logistic>(g => g
        .Add("LearningRate", 0.05, 0.1)
        .Add("MaxIterations", 1000, 2000)
        .AddScaler<StandardScaler>(s => { })
        .AddSelector<SelectKBest>(s => s
           .Add("K", 1, 2)))
    .AddModel<DecisionTree>(g => g
        .Add("MaxDepth", 3, 5, 8))
    .AddModel<KNearestNeighbors>(g => g
        .Add("K", 3, 5, 7));
```

---

## 🔄 Cross-Validation Techniques

CSharpNumerics supports multiple cross-validation strategies for **time series** and **tabular data**:

* **⏩ Rolling Cross-Validation**: Train on first folds, validate on the next fold, then roll forward. Works for classification and regression.
* **📅 TimeSeries Leave-One-Group-Out CV**: Train on all groups except one, test on the held-out group, then iterate. Groups can be days, weeks, or custom intervals.
* **🔢 K-Fold**: Standard K-Fold CV for independent samples. Randomly splits data into K folds, training on K-1 folds and testing on the remaining fold.
* **⚖️ Stratified K-Fold**: Preserves class distribution in each fold for classification tasks.



### Visualization of Time-Aware CV

**1. Rolling CV**

```
Train: [1 2 3] | Test: [4]
Train: [1 2 3 4] | Test: [5]
Train: [1 2 3 4 5] | Test: [6]
...
```

**2. Leave-One-Group-Out CV (daily groups)**

```
Groups:  [Day1] [Day2] [Day3] [Day4] [Day5]

Fold1: Train -> Day2-Day5 | Test -> Day1
Fold2: Train -> Day1,Day3-Day5 | Test -> Day2
Fold3: Train -> Day1-Day2,Day4-Day5 | Test -> Day3
...
```

* Rolling CV **respects order**, moves forward step by step.
* Leave-One-Group-Out CV **respects grouping**, leaving one group out per iteration.



### Loading CSV into `TimeSeries`

```csharp
var ts = TimeSeries.FromCsv("data.csv", sep: ',');
```

CSV format:

```
Timestamp,Feature1,Feature2,Target
2026-01-01,1.0,9.0,1
2026-01-02,2.0,8.0,0
2026-01-03,3.0,7.0,1
...
```

* `Timestamp` column is automatically parsed to `DateTime`.
* Remaining columns are treated as numerical features.
* Specify the **target column** when running `TimeSeriesCrossValidator.Run`:

```csharp
var cv = new TimeSeriesCrossValidator(pipelineGrid, new DailyGrouping());
var result = cv.Run(ts, "Target");
```

---

## 📊 Classification Models

Supported classifiers:

* Logistic Regression
* Decision Tree
* Random Forest
* K-Nearest Neighbors
* Naive Bayes
* Linear SVC
* Kernel SVC
* MLP Classifier

---

## 📈 Regression Models

Supported regression models:

* Linear Regression
* Ridge Regression (L2)
* Lasso Regression (L1)
* Elastic Net (L1 + L2)
* Linear SVR
* Kernel SVR
* MLP Regressor

---


