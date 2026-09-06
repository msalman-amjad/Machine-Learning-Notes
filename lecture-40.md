# Lecture 40: Cost Function with Regularization

**Source:** Andrew Ng - Machine Learning Specialization (YouTube)

## 1. The Core Idea
This lecture explains how to modify the cost function to implement **regularization**, a technique used to keep parameter values small and prevent **overfitting**. 

If a model, such as a high-order polynomial, overfits the data, it is because some parameters (like $w_3$ or $w_4$) have become too large, creating a complex, wiggly curve. By penalizing large parameter values within the cost function, we force the learning algorithm to keep these values close to zero, resulting in a smoother, more generalized function.

## 2. Mathematical Foundation & Notation
To regularize all parameters $w_1$ through $w_n$, we add a **regularization term** to the original cost function (e.g., Mean Squared Error). The new cost function is:

$$J(\vec{w}, b) = \frac{1}{2m} \sum_{i=1}^{m} (f_{\vec{w},b}(\vec{x}^{(i)}) - y^{(i)})^2 + \frac{\lambda}{2m} \sum_{j=1}^{n} w_j^2$$

*   **$J(\vec{w}, b)$:** The total regularized cost function.
*   **$\lambda$ (Lambda):** The regularization parameter. It controls the trade-off between fitting the training data well (minimizing the first term) and keeping parameters small (minimizing the second term).
*   **Scaling by $2m$:** By convention, $\lambda$ is divided by $2m$. This makes it easier to choose a consistent value for $\lambda$ even if the training set size $m$ changes.
*   **Parameter $b$:** Typically, the bias parameter $b$ is not regularized, as it makes little difference in practice.

## 3. Key Concepts / Vectorization / Visual Graphs

### Effect of $\lambda$ on the Model

The choice of $\lambda$ dictates the balance between bias and variance:
*   **If $\lambda = 0$:** No regularization is applied. The model relies entirely on the MSE term and may **overfit** if it is too complex.
*   **If $\lambda$ is extremely large (e.g., $10^{10}$):** The penalty for large $w_j$ values is so high that the algorithm forces $w_1, ..., w_n$ to be near zero. This results in the model predicting just the average value ($f(x) \approx b$), leading to **underfitting**.
*   **Ideal $\lambda$:** An intermediate value that balances the two goals, resulting in a model that fits the data accurately without unnecessary complexity.

#### Visualizing the Effect of Lambda

```text
   High Lambda (Underfit)      Ideal Lambda ("Just Right")       Zero Lambda (Overfit)
         Price                       Price                             Price
          |      .                    |      .                          |      .
          |    .                      |    .    .                       |     / \   .
          |  .                        |  .        .                     |   ./   \./ 
          |.                          | .                               |  /
          |_______ Size               |_______ Size                     |_______ Size
      (Straight line, w ≈ 0)       (Smooth trend curve)            (Wiggly curve capturing noise)
```

## 4. Code Implementation
*(Conceptual illustration of computing the regularized cost function)*

```python
import numpy as np

def compute_cost_regularized(X, y, w, b, lambda_):
    """
    Computes the regularized cost over all examples
    """
    m = X.shape[0]
    n = len(w)
    
    # 1. Calculate standard Mean Squared Error cost
    predictions = np.dot(X, w) + b
    cost = (1 / (2 * m)) * np.sum((predictions - y)**2)
    
    # 2. Calculate the regularization penalty (exclude bias b)
    reg_cost = 0
    for j in range(n):
        reg_cost += (w[j]**2)
    reg_cost = (lambda_ / (2 * m)) * reg_cost
    
    # 3. Total cost
    total_cost = cost + reg_cost
    
    return total_cost
```

## 5. Key Terminology & Pitfalls

*   **Regularization Term:** The $\frac{\lambda}{2m} \sum_{j=1}^{n} w_j^2$ addition to the cost function that penalizes large weights.
*   **$\lambda$ (Lambda):** The crucial hyperparameter that tunes the strength of the regularization.
*   **Scaling by 2m:** Dividing the regularization term by $2m$ ensures the penalty scales appropriately with the dataset size.

> [!WARNING]
> Setting $\lambda$ too high will heavily penalize all weights, pushing them close to zero and causing the model to underfit severely (predicting a near-horizontal line).
