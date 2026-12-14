# SVM Safety Module

**From-scratch Hard-Margin SVM implementation for 2D autonomous vehicle navigation safety corridors.**

![Python](https://img.shields.io/badge/Python-3.8+-161B22?style=for-the-badge&logo=python&logoColor=4B8BBE)
![Dependencies](https://img.shields.io/badge/Dependencies-Zero_(Pure_Python)-161B22?style=for-the-badge&logo=pypi&logoColor=2EA043)
![Algorithm](https://img.shields.io/badge/Algorithm-Hard--Margin_SVM-161B22?style=for-the-badge)
![Architecture](https://img.shields.io/badge/Architecture-Layered_%2F_OOP-161B22?style=for-the-badge)

---

## Overview

`svm-safety-module` implements a linear **Support Vector Machine (SVM)** entirely from scratch using only the Python Standard Library. It models two linearly separable obstacle classes in a 2D coordinate space, optimizes a maximum-margin decision boundary via sub-gradient descent with **Hinge Loss + L2 Regularization**, and verifies whether the empirical distance to the nearest obstacle aligns with the theoretical safety corridor width.

---

## Execution Pipeline

```mermaid
flowchart LR
    A[DatasetGenerator<br/>Lazy Yield Stream] -->|400 Obstacles| B[SVMSafetyModel<br/>Hard-Margin SGD]
    B -->|Learned w, b| C[SafetyAnalyzer<br/>Boundary Verification]
    A2[DatasetGenerator<br/>Test Stream] -->|100 Obstacles| C
    C --> D{2 × min_dist ≈ Margin?}
    D -->|Within 20% tol| E[PASS: Optimal Corridor]
    D -->|Outside tol| F[WARN: Suboptimal Corridor]
```

---

## Architecture & Project Structure

The project follows a layered structure (`domain`, `core`, `service`) with dependency abstraction through the `ISafetyModel` interface.

| Layer | File | Class / Component | Responsibility |
| :--- | :--- | :--- | :--- |
| **Entry Point** | `main.py` | `main()` | Orchestrates synthetic data generation, model training, and boundary analysis. |
| **Domain** | `domain/coordinate.py` | `Coordinate` | Lightweight 2D point `(x, y)` using `__slots__`. |
| **Domain** | `domain/obstacle.py` | `Obstacle` | Wraps a `Coordinate` with a binary class label (`+1` or `-1`). |
| **Core** | `core/safety_model.py` | `ISafetyModel` | Abstract base class defining the `train`, `predict`, and `get_margin` contract. |
| **Core** | `core/svm_model.py` | `SVMSafetyModel` | Hard-Margin SVM trained via Hinge Loss, L2 regularization, and decaying learning rate. |
| **Service** | `service/dataset_generator.py` | `DatasetGenerator` | Produces linearly separable 2D obstacle coordinates via a Python generator (`yield`). |
| **Service** | `service/safety_analyzer.py` | `SafetyAnalyzer` | Computes accuracy, minimum obstacle distance, and validates corridor width against theory. |

---

## Mathematical Formulation

The model learns a linear hyperplane separating obstacle classes $y_i \in \{-1, +1\}$:

$$f(x, y) = w_x x + w_y y + b$$

For each obstacle at epoch $t$ with inverse-time learning rate decay $\eta_t = \frac{\eta_0}{1 + 0.01t}$, the margin condition is checked:

| Condition | State | Update Rule |
| :--- | :--- | :--- |
| $y_i (w \cdot x_i + b) \ge 1$ | **Safe Region** (Outside corridor) | $w \leftarrow w - \eta_t w$ *(L2 margin maximization only)* |
| $y_i (w \cdot x_i + b) < 1$ | **Margin Violation** (Hinge Loss active) | $w \leftarrow w - \eta_t (w - C y_i x_i)$, &nbsp; $b \leftarrow b + \eta_t C y_i$ |

**Theoretical Safety Corridor Width (Margin):**

$$\text{Margin} = \frac{2}{\Vert{}w\Vert{}} = \frac{2}{\sqrt{w_x^2 + w_y^2}}$$

**Perpendicular Distance to Boundary (Validation):**

$$d(x, y) = \frac{\vert{}w_x x + w_y y + b\vert{}}{\Vert{}w\Vert{}}$$

---

## Engineering Highlights

* **Zero External Dependencies:** Built purely on Python's standard library (`abc`, `math`, `random`, `typing`)—no NumPy or scikit-learn.
* **Memory Footprint Control (`__slots__`):** `Coordinate`, `Obstacle`, and `SVMSafetyModel` declare `__slots__` to eliminate per-instance `__dict__` overhead.
* **Generator Pattern:** `DatasetGenerator` yields `Obstacle` instances lazily and caches them into a list only when multi-epoch iteration is required (explicit speed/memory trade-off).
* **Interface Abstraction:** `SafetyAnalyzer` depends on `ISafetyModel` rather than a concrete model implementation, making it straightforward to plug in alternative classifiers.

---

## Configuration & Complexity

### Default Training Setup (`main.py`)

| Parameter | Value | Purpose |
| :--- | :---: | :--- |
| `num_samples` (Train / Test) | `400` / `100` | Number of synthetic 2D obstacle coordinates |
| `margin_gap` | `1.5` | Minimum coordinate offset separating class `+1` and `-1` |
| `c_param` | `5000.0` | High penalty weight to enforce Hard-Margin behavior |
| `epochs` | `800` | Full passes over the dataset |
| `learning_rate` ($\eta_0$) | `0.005` | Initial step size (decayed per epoch) |
| `rel_tol` | `0.2` | Tolerance for comparing `2 × min_distance` with theoretical margin |

### Complexity Analysis

| Stage | Time Complexity | Space Complexity | Notes |
| :--- | :---: | :---: | :--- |
| **Data Generation** | $O(N)$ | $O(1)$ per item | Lazy streaming via `yield` |
| **Model Training** | $O(E \times N)$ | $O(N)$ | $E$: epochs, $N$: obstacle count (cached for multi-epoch passes) |
| **Prediction (Single Point)** | $O(1)$ | $O(1)$ | Single dot product + bias check |
| **Safety Analysis** | $O(M)$ | $O(1)$ | $M$: test set size |

---

## Getting Started

```bash
git clone [https://github.com/AgileFaith07/svm-safety-module.git](https://github.com/AgileFaith07/svm-safety-module.git)
cd svm-safety-module
python main.py
```

### Sample Output

```text
======================================================
Otonom Araç Navigasyon Sistemi Güvenlik Modülü
======================================================

[1] Veri seti oluşturuluyor...
    400 adet engel verisi belleğe yüklendi (Generator kullanılarak).

[2] Güvenlik Modeli Eğitiliyor (Hard-Margin SVM - Hinge Loss)...
    Eğitim tamamlandı.
    Bulunan Denklem ve Parametreler:
    SVMSafetyModel(w=(...), b=..., margin=...)

[3] Sınır Güvenliği Analizi Yapılıyor...
--- Güvenlik Modeli Analiz Raporu ---
Teorik Güvenlik Koridoru Genişliği (Margin): ...
Model Doğruluğu: %100.00 (100/100)
En Yakın Engele Olan Pratik Uzaklık: ...
Analiz Sonucu: BAŞARILI - Pratik uzaklık teorik koridor ile örtüşüyor.
-------------------------------------
```
