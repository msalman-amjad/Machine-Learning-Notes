# Lecture 39: Addressing Overfitting

**Source:** Andrew Ng - Machine Learning Specialization (YouTube)

## 1. The Core Idea
This lecture focuses on three primary strategies to address **overfitting** (high variance) in machine learning models. Overfitting occurs when a model captures noise in the training data rather than the underlying pattern, resulting in a complex model that fails to generalize. The three main strategies to combat this are: collecting more data, selecting fewer features, or using regularization.

## 2. Mathematical Foundation & Notation
While not heavily mathematical, addressing overfitting revolves around controlling the parameters of the model, specifically the weights $w_j$.

*   **Model Parameters ($w_j, b$):** In an overfit model, the parameter values (weights) $w_1, w_2, ..., w_n$ often become very large as the model contorts to fit every data point.
*   **Regularization Focus:** Regularization aims to shrink these weights ($w_j$) to smaller values to produce a smoother, less complex curve.
*   **Note on Bias ($b$):** It is standard practice to regularize the weights ($w_j$) but typically not necessary to regularize the bias term ($b$).

## 3. Key Concepts / Vectorization / Visual Graphs

### The Three Strategies

1.  **Collect More Training Data**
    *   Adding more training examples allows the learning algorithm to fit a function that is less "wiggly" or complex.
    *   Even if using a high-order polynomial, a larger dataset forces the model to generalize better by reducing the influence of specific, noisy data points.

2.  **Feature Selection**
    *   Reducing the number of input features. If you have too many features relative to the amount of training data, the model may overfit.
    *   **Implementation:** Manually selecting a subset of the most relevant features (e.g., house size, bedrooms, age) rather than using all available metrics.
    *   **Trade-off:** While this reduces overfitting, it carries the risk of "throwing away" potentially valuable information provided by the discarded features.

3.  **Regularization**
    *   A technique to prevent overfitting by keeping all features but reducing the magnitude of their associated parameters ($w_j$).
    *   Regularization encourages the algorithm to shrink these values without necessarily setting them to zero (as feature selection does), producing a smoother curve that generalizes more effectively.

### Visualizing the Impact on Overfitting

Overfit models appear as highly complex, "wiggly" lines. Regularization or feature reduction results in simpler, smoother curves.

```text
  Overfitted Model (High Variance)      Regularized / More Data ("Just Right")
     Price                               Price
      |      .                            |      .
      |     / \   .                       |    .    .
      |   ./   \./                        |  .        .
      |  /                                | .
      |_______ Size                       |_______ Size
  (Wiggly curve capturing noise)       (Smoother curve capturing trend)
```

## 4. Code Implementation
*(Conceptual illustration of feature selection vs regularization)*

```python
import numpy as np

# 1. Feature Selection Approach
# Using only 2 important features instead of 100
# X_selected = X[:, [0, 1]]  # e.g., house size and bedrooms
# w_selected = np.zeros(2)

# 2. Regularization Approach (Conceptual cost function term)
# Keeps all 100 features but penalizes large weights
def compute_regularized_cost(X, y, w, b, lambda_):
    m = X.shape[0]
    
    # Assuming compute_standard_cost calculates standard MSE/Log-Loss
    # cost = compute_standard_cost(X, y, w, b) 
    cost = 0 # Placeholder for standard cost
    
    # Regularization penalty (excluding bias)
    reg_penalty = (lambda_ / (2 * m)) * np.sum(w**2)
    
    return cost + reg_penalty
```

## 5. Key Terminology & Pitfalls

*   **Feature Selection:** The process of choosing a smaller subset of relevant features to train on. Pitfall: You might discard useful information.
*   **Regularization:** Shrinking the magnitude of parameters $w_j$ to reduce model complexity while retaining all features.
*   **Wiggly Curve:** An informal term describing the highly complex, oscillating decision boundary or regression line typical of an overfit model.

> [!TIP]
> Utilize the optional labs to click and add data points or adjust the polynomial degree ($x, x^2, x^3$) to intuitively see how more data or simpler features prevent overfitting!
