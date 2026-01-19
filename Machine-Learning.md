

CSharpNumerics includes a **lightweight, fully numerical machine learning framework** designed for **research, experimentation, and educational use**.
The focus is on **transparency**, **mathematical clarity**, and **pipeline-based model evaluation** — not black-box automation.

All models are implemented directly on top of the library’s **Matrix** and **Vector** primitives.


Models can be combined with:

* **Scalers** (e.g. StandardScaler)
* **Feature selectors** (e.g. SelectKBest)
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
        .AddScaler<StandardScaler>(s => {})
        .AddSelector<SelectKBest>(s => s
           .Add("K", 1, 2)))
    .AddModel<DecisionTree>(g => g
        .Add("MaxDepth", 3, 5, 8))
    .AddModel<KNearestNeighbors>(g => g
        .Add("K", 3, 5, 7));
```

Rolling (time-aware) cross validation is supported for both **classification** and **regression** tasks.

```csharp
var cv = new RollingCrossValidator(pipelineGrid, folds: 5);
var result = cv.Run(X, y);

var bestModel = result.BestPipeline;
var score = result.BestScore;
```

####  📊 Classification Models

Supported classifiers include:

* Logistic Regression
* Decision Tree
* Random Forest
* K-Nearest Neighbors
* Naive Bayes
* Linear SVC
* Kernel SVC
* MLP Classifier


####  📈 Regression Models

Supported regression models:

* Linear Regression
* Ridge Regression (L2)
* Lasso Regression (L1)
* Elastic Net (L1 + L2)
* Linear SVR
* Kernel SVR
* MLP Regressor

---
