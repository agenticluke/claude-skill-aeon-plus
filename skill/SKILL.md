---
name: aeon
description: Use for time series machine learning tasks, including classification, regression, clustering, forecasting, anomaly detection, segmentation, motif or discord discovery, and similarity search. Apply when temporal order matters and ordinary tabular models would discard sequential structure. Supports univariate and multivariate series through scikit-learn-compatible APIs.
license: BSD-3-Clause license
allowed-tools: Read Write Edit Bash
compatibility: Requires Python 3.10+ and the aeon package installed with uv pip. Optional aeon[all_extras] dependencies are required for deep learning and some extended estimators.
metadata:
  version: "1.0"
  skill-author: K-Dense Inc.
---

# Aeon Time Series Machine Learning

## Overview

Aeon is an open-source, scikit-learn-compatible toolkit for time series machine learning, created and maintained by the Aeon community and documented at [aeon-toolkit.org](https://www.aeon-toolkit.org/).

It supports classification, regression, clustering, forecasting, anomaly detection, segmentation, similarity search, temporal distances, transformations, benchmarking, and visualization through consistent estimator APIs.

Examples in this skill target Aeon 1.x. Do not copy import paths or forecasting patterns from Aeon 0.x or older sktime-based examples without checking compatibility.

## When to Use This Skill

Use Aeon when:

- Classifying complete time series into predefined classes
- Predicting a continuous target from each complete series
- Grouping series by temporal shape
- Forecasting future observations
- Detecting anomalous points, windows, or series
- Identifying change points and temporal segments
- Finding recurring motifs or unusual subsequences
- Comparing sequences with DTW or another temporal distance
- Extracting time series features for a scikit-learn model

Do not use a sequence estimator automatically when the data is merely timestamped. If each row can be modeled independently and temporal order carries no useful information, ordinary tabular tools may be simpler.

## Installation

Use Python 3.10 or newer. Pin Aeon to a compatible major version for reproducibility:

```bash
uv pip install "aeon>=1.4,<2"
```

Install optional dependencies only when the selected estimator requires them:

```bash
uv pip install "aeon[all_extras]>=1.4,<2"
```

Quoted package specifications work in Bash and prevent glob expansion in zsh.

Before implementing a workflow, record the installed versions:

```bash
python -c "import aeon, sklearn; print('aeon', aeon.__version__); print('sklearn', sklearn.__version__)"
```

## Required Workflow

1. Identify the task precisely. Classification, regression, forecasting, anomaly detection, and segmentation have different targets and evaluation methods.
2. Inspect the number of cases, channels, time points, missing values, sampling frequency, and whether series lengths differ.
3. Split data without temporal leakage. Fit normalization, feature extraction, and tuning only on training data.
4. Start with a simple baseline.
5. Select metrics that match the task and class balance.
6. Add a stronger temporal model only if it improves validation performance enough to justify its cost.
7. Set `random_state` wherever supported and report package versions, data shape, split strategy, and metric definitions.

## Data Shapes and Edge Cases

Aeon collection estimators commonly accept:

- A 3D NumPy array with shape `(n_cases, n_channels, n_timepoints)`
- A list of 2D arrays for unequal-length series, when the estimator supports unequal lengths
- Other Aeon-supported collection formats documented for the chosen estimator

A single univariate series may be represented differently by forecasting, anomaly detection, segmentation, and distance functions. Inspect the estimator's expected input before reshaping.

Handle these cases explicitly:

- **Unequal lengths:** Confirm the estimator supports them. Otherwise pad, truncate, resample, or extract fixed-length features, and document the choice.
- **Missing values:** Do not assume support. Impute or choose an estimator with declared missing-value capability.
- **Irregular timestamps:** Resample or use a method designed for irregular observations. Do not silently treat irregular samples as equally spaced.
- **Different scales:** Normalize when shape matters more than magnitude. Fit scaling on training data only.
- **Multivariate channels:** Preserve channel order and meaning across training and inference.
- **Short series:** Ensure the series is longer than every window, lag, convolution, or forecasting context required by the model.
- **Overlapping windows:** Keep windows from the same source series in the same split to prevent leakage.
- **Imbalanced labels:** Report balanced accuracy, macro F1, AUROC, or average precision as appropriate, not accuracy alone.
- **Panel forecasting:** Confirm whether the selected forecaster supports multiple related series. Do not treat collection classification input as forecasting input.
- **Anomaly thresholds:** Aeon detectors often return scores rather than final labels. Choose thresholds using training or validation data, not the test set.
- **Experimental APIs:** Forecasting, anomaly detection, segmentation, similarity search, and visualisation may change between Aeon minor versions. Pin the exact version in production.

## Core Capabilities

### Time Series Classification

Use classification when each complete series has a categorical label.

```python
from aeon.classification.convolution_based import RocketClassifier
from aeon.datasets import load_classification

X_train, y_train = load_classification("GunPoint", split="train")
X_test, y_test = load_classification("GunPoint", split="test")

clf = RocketClassifier(n_kernels=10_000, random_state=42)
clf.fit(X_train, y_train)

predictions = clf.predict(X_test)
accuracy = clf.score(X_test, y_test)
```

Selection guide:

- Fast baseline: `MiniRocketClassifier`
- Strong ensemble: `Arsenal`
- High accuracy with more compute: `HIVECOTEV2` or `InceptionTimeClassifier`
- Interpretability: `ShapeletTransformClassifier` or `Catch22Classifier`
- Small datasets: `KNeighborsTimeSeriesClassifier` with a suitable temporal distance

### Time Series Regression

Use regression when each complete series maps to one continuous target.

```python
from aeon.datasets import load_regression
from aeon.regression.convolution_based import RocketRegressor

X_train, y_train = load_regression("Covid3Month", split="train")
X_test, y_test = load_regression("Covid3Month", split="test")

reg = RocketRegressor(random_state=42)
reg.fit(X_train, y_train)
predictions = reg.predict(X_test)
```

Evaluate with metrics such as MAE, RMSE, or \(R^2\). Choose the metric before tuning.

### Time Series Clustering

Use clustering to group complete series without labels.

```python
from aeon.clustering import TimeSeriesKMeans

clusterer = TimeSeriesKMeans(
    n_clusters=3,
    distance="dtw",
    averaging_method="ba",
    random_state=42,
)
labels = clusterer.fit_predict(X_train)
centers = clusterer.cluster_centers_
```

Cluster labels are arbitrary. Evaluate stability across seeds and inspect representative series instead of interpreting label numbers directly.

### Forecasting

Use forecasting when the goal is to predict observations after a time cutoff. Aeon 1.x forecasting APIs differ from common scikit-learn and older sktime conventions.

```python
import numpy as np
from aeon.forecasting import NaiveForecaster
from aeon.forecasting.stats import ARIMA

y_train = np.arange(1.0, 11.0)

naive = NaiveForecaster(strategy="last", horizon=5)
naive.fit(y_train)
naive_pred = naive.predict(y_train)

arima = ARIMA(p=1, d=1, q=1)
arima.fit(y_train)
arima_pred = arima.iterative_forecast(
    y_train,
    prediction_horizon=5,
)
```

Use chronological backtesting or rolling-origin evaluation. Never shuffle observations before a forecasting split. Compare every forecaster with a naive baseline.

### Anomaly Detection

Use anomaly detection to produce anomaly scores for a temporal sequence.

```python
import numpy as np
from aeon.anomaly_detection import STOMP

detector = STOMP(window_size=50)
scores = detector.fit_predict(y)

finite_scores = scores[np.isfinite(scores)]
threshold = np.percentile(finite_scores, 95)
anomalies = scores > threshold
```

Some detectors produce undefined scores near sequence boundaries. Exclude non-finite values when deriving a threshold. A percentile threshold is only a demonstration, not a universal rule. In a real workflow, select it from labeled validation data or an explicit false-positive budget.

### Segmentation

Use segmentation to locate boundaries between temporal regimes.

```python
from aeon.segmentation import ClaSPSegmenter

segmenter = ClaSPSegmenter()
change_points = segmenter.fit_predict(y)
```

Confirm whether the output represents boundary indices, labels, or scores. Evaluate predicted boundaries with a documented tolerance because exact-index scoring can be misleading.

### Similarity Search

Use similarity search to locate recurring or unusual subsequences.

```python
from aeon.similarity_search import StompMotif

motif_finder = StompMotif(window_size=50, k=3)
motifs = motif_finder.fit_predict(y)
```

Choose the window size from domain knowledge or validate several candidates. Exclude trivial matches caused by heavily overlapping neighboring windows when the estimator does not do so automatically.

## Feature Extraction and Transformations

Use transformations to convert temporal collections into tabular features.

### ROCKET Features

```python
from aeon.transformations.collection.convolution_based import RocketTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline

model = make_pipeline(
    RocketTransformer(random_state=42),
    RandomForestClassifier(n_estimators=300, random_state=42),
)
model.fit(X_train, y_train)
predictions = model.predict(X_test)
```

A pipeline prevents the transformer from being fitted separately on evaluation data.

### Statistical Features

```python
from aeon.transformations.collection.feature_based import Catch22

catch22 = Catch22()
X_train_features = catch22.fit_transform(X_train)
X_test_features = catch22.transform(X_test)
```

### Normalization

```python
from aeon.transformations.collection import Normalizer

normalizer = Normalizer()
X_train_normalized = normalizer.fit_transform(X_train)
X_test_normalized = normalizer.transform(X_test)
```

Do not call `fit_transform` independently on the test set.

## Distance Metrics

Use temporal distances when alignment, phase shifts, or sequence shape matter.

```python
from aeon.classification.distance_based import KNeighborsTimeSeriesClassifier
from aeon.distances import dtw_distance, dtw_pairwise_distance

distance = dtw_distance(x, y, window=0.1)
distance_matrix = dtw_pairwise_distance(X_train)

clf = KNeighborsTimeSeriesClassifier(
    n_neighbors=5,
    distance="dtw",
    distance_params={"window": 0.2},
)
clf.fit(X_train, y_train)
```

Common distance families:

- Elastic: DTW, DDTW, WDTW, ERP, EDR, LCSS, TWE, MSM
- Lock-step: Euclidean, Manhattan, Minkowski
- Shape-based: Shape DTW, SBD

Pairwise elastic distances can require substantial time and memory. Estimate the cost before applying them to large collections. Constraining the warping window can improve both speed and generalization.

## Deep Learning

Deep-learning estimators require optional dependencies and generally need more data and compute than classical methods.

```python
from aeon.classification.deep_learning import InceptionTimeClassifier

clf = InceptionTimeClassifier(
    n_epochs=100,
    batch_size=32,
    random_state=42,
)
clf.fit(X_train, y_train)
predictions = clf.predict(X_test)
```

Common architectures include:

- Convolutional: `FCNClassifier`, `ResNetClassifier`, `InceptionTimeClassifier`
- Recurrent or temporal convolutional: `RecurrentNetwork`, `TCNNetwork`
- Autoencoder clusterers: `AEFCNClusterer`, `AEResNetClusterer`

Before choosing a neural model, establish a MiniROCKET, ROCKET, feature-based, or naive baseline. Use a validation split for early stopping and tuning.

## Concrete End-to-End Example

The following example loads a benchmark dataset, checks its shape, trains a reproducible baseline, and evaluates predictions without fitting on test data:

```python
from aeon.classification.convolution_based import MiniRocketClassifier
from aeon.datasets import load_classification
from sklearn.metrics import accuracy_score, classification_report

X_train, y_train = load_classification("GunPoint", split="train")
X_test, y_test = load_classification("GunPoint", split="test")

print(f"train shape: {X_train.shape}")
print(f"test shape: {X_test.shape}")

model = MiniRocketClassifier(
    n_kernels=10_000,
    random_state=42,
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print(f"accuracy: {accuracy_score(y_test, y_pred):.3f}")
print(classification_report(y_test, y_pred, zero_division=0))
```

For a user-owned dataset, replace the loader while preserving the expected collection shape. If the raw data is a table with columns `case_id`, `timestamp`, `channel`, and `value`, first sort by case and timestamp, validate channel consistency, and construct one array per case. Split by source case before creating overlapping windows.

## Evaluation Checklist

Before reporting results, verify that:

- Training and test cases do not overlap
- Preprocessing was fitted only on training data
- Temporal order was preserved where required
- Windowed samples from one source remain in one split
- The metric matches the business objective and label balance
- Baseline and candidate models use the same split
- Random seeds and package versions are recorded
- Runtime and memory are acceptable for deployment
- Forecast horizons and anomaly thresholds were selected without test leakage
- Experimental Aeon APIs are pinned and covered by tests

## References

Use the bundled reference files when available:

- `references/classification.md`
- `references/regression.md`
- `references/clustering.md`
- `references/forecasting.md`
- `references/anomaly_detection.md`
- `references/segmentation.md`
- `references/similarity_search.md`
- `references/transformations.md`
- `references/distances.md`
- `references/networks.md`

Treat the installed Aeon version as authoritative when a reference conflicts with runtime behavior. Inspect estimator tags, constructor signatures, and local docstrings before changing input formats or parameters.