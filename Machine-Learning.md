
CSharpNumerics includes a **lightweight, fully numerical machine learning framework** designed for **research, experimentation, and educational use**.
The focus is on **transparency**, **mathematical clarity**, and **pipeline-based model evaluation** — not black-box automation.
## ➡️ Pipeline Grid
All models are implemented directly on top of the library’s **Matrix** and **Vector** primitives.

Models can be combined with:

* **Scalers** (e.g. `StandardScaler`)
* **Feature selectors** (e.g. `SelectKBest`)
* **Cross-validation strategies**
* **Hyperparameter search grids**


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
CSharpNumerics supports multiple cross-validation strategies for **time series** and **tabular data**:

## ⏩ Rolling Cross-Validation
Train on first folds, validate on the next fold, then roll forward. Works for classification and regression.

**1. Rolling CV**

```
Train: [1 2 3] | Test: [4]
Train: [1 2 3 4] | Test: [5]
Train: [1 2 3 4 5] | Test: [6]
...
```
```csharp
var cv = new RollingCrossValidator(pipelineGrid);
var result = cv.Run(X, y); 
var bestModel = result.BestPipeline; 
var score = result.BestScore;

```


## 🔁 K-Fold Cross-Validation

Split data into K equally sized folds.
Each fold is used once as the test set while the remaining folds form the training set.

Works for classification and regression on tabular data.

Key characteristics:

Order of samples does not matter

No temporal assumptions

All samples are evaluated exactly once

 Visualization (K = 5)
```
Data:   [ 1  2  3  4  5 ]

Fold 1:
Train: [ 2  3  4  5 ] | Test: [ 1 ]

Fold 2:
Train: [ 1  3  4  5 ] | Test: [ 2 ]

Fold 3:
Train: [ 1  2  4  5 ] | Test: [ 3 ]

Fold 4:
Train: [ 1  2  3  5 ] | Test: [ 4 ]

Fold 5:
Train: [ 1  2  3  4 ] | Test: [ 5 ]

```
Each fold contributes equally to the final score.


```csharp

var cv = new KFoldCrossValidator(pipelineGrid, folds: 5);
var result = cv.Run(X, y);

var bestModel = result.BestPipeline;
var score = result.BestScore;

```
---

## 📅 Leave-One-Out Cross-Validation
Train on all groups except one, test on the held-out group, then iterate. Groups can be days, weeks, or custom intervals.

```
Groups:  [Day1] [Day2] [Day3] [Day4] [Day5]

Fold1: Train -> Day2-Day5 | Test -> Day1
Fold2: Train -> Day1,Day3-Day5 | Test -> Day2
Fold3: Train -> Day1-Day2,Day4-Day5 | Test -> Day3
...
```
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
* Specify the **target column** when running `LeaveOneOutCrossValidator.Run`:

```csharp
var cv = new LeaveOneOutCrossValidator(pipelineGrid, new DailyGrouping());
var result = cv.Run(ts, "Target");
```

---
Det här är **riktigt bra dokumentation redan** 👌
Strukturen är tydlig, exemplen är pedagogiska och visualiseringarna sitter. Det som saknas nu är exakt det du själv identifierar: **ett mentalt ramverk för datatyper + gruppering** så att användaren inte behöver gissa.

Jag föreslår **ett enda nytt avsnitt** som förklarar detta en gång – och sedan kan resten av dokumentet vara kort och självbärande.

Nedan är ett **färdigt markdown-tillägg** som passar rakt in i din stil (inga HTML-problem, tydliga ikoner, ML-terminologi som communityn känner igen).

---

## 🧩 Data Types & Grouping

CSharpNumerics separates **data representation** from **cross-validation strategy**.
This makes it possible to apply the same validation logic to **tabular data**, **grouped data**, and **time series** without duplicating algorithms.

### Supported data containers

| Type               | Description                | Typical use                  |
| ------------------ | -------------------------- | ---------------------------- |
| `Matrix + VectorN` | Pure numerical data        | Classic ML datasets          |
| `Series`           | Indexed, non-temporal data | Grouped / panel data         |
| `TimeSeries`       | Time-indexed data          | Forecasting, temporal models |

---

## 📦 Matrix + VectorN (Tabular Data)

The most basic form.
No grouping, no temporal assumptions.

```csharp
var result = cv.Run(X, y);
```

Used by:

* `KFoldCrossValidator`
* `RollingCrossValidator` (without grouping)
* `LeaveOneOutCrossValidator` (each row = one group)

---

## 📊 Series (Grouped, Non-Temporal Data)

`Series` represents indexed data where **order does not imply time**, but **group membership matters**
(e.g. customer, company, department, gender).

Typical examples:

* Multiple measurements per company
* Survey responses grouped by person
* Panel / longitudinal data without time dependency

```csharp
var series = Series.FromCsv("data.csv");

var cv = new LeaveOneOutCrossValidator(pipelineGrid);
var result = cv.Run(series, targetColumn: "Target");
```

If `Groups` are present:

* Leave-One-Out becomes **Leave-One-Group-Out**
* All samples from the same group are kept together

---

## ⏱️ TimeSeries (Temporal Data)

`TimeSeries` extends `Series` with a `DateTime[] Time` axis.

Key properties:

* Order matters
* Leakage must be avoided
* Grouping often represents **time intervals**

```csharp
var ts = TimeSeries.FromCsv("data.csv");

var cv = new RollingCrossValidator(pipelineGrid);
var result = cv.Run(ts, "Target");
```

### Time-based grouping

You can explicitly group a `TimeSeries` using an `ITimeGrouping` strategy:

```csharp
var cv = new LeaveOneOutCrossValidator(pipelineGrid);
var result = cv.Run(ts, "Target", new DailyGrouping());
```

Examples of groupings:

* Daily
* Weekly
* Monthly
* Custom intervals

---

## 🔗 Grouping vs Cross-Validation (Important Concept)

**Grouping is not a cross-validation strategy.**
It is an **input constraint** used by some validators.

| Validator                   | Uses grouping | Temporal awareness |
| --------------------------- | ------------- | ------------------ |
| `KFoldCrossValidator`       | ❌             | ❌                  |
| `LeaveOneOutCrossValidator` | ✅ (optional)  | ❌                  |
| `RollingCrossValidator`     | ✅ (implicit)  | ✅                  |

Think of it as:

> **Cross-validator decides *how* to split**
> **Grouping decides *what must stay together***

---

## 🧠 Mental Model Summary

* Use **K-Fold** for classic ML datasets
* Use **Leave-One-Out** when groups must not be mixed
* Use **Rolling CV** when time order matters
* Use **Series** when data is grouped but not temporal
* Use **TimeSeries** when time defines causality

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


