# Lecture 38: Regularized Logistic Regression

**Source:** Andrew Ng - Machine Learning Specialization (YouTube)

## 1. The Core Idea
This lecture explains how to address **overfitting** in logistic regression models, specifically when using high-order polynomial features. By implementing regularization, we can prevent decision boundaries from becoming overly complex and better ensure the model generalizes to new data.

## 2. Mathematical Foundation & Notation
The standard cost function for logistic regression is modified by adding a regularization term to penalize large parameter values for $w_j$:

$$J(w, b) = \left[ \frac{1}{m} \sum_{i=1}^{m} L(f_{w,b}(x^{(i)}), y^{(i)}) \right] + \frac{\lambda}{2m} \sum_{j=1}^{n} w_j^2$$

*   **$J(w,b)$:** The regularized cost function.
*   **$L$:** The loss function for logistic regression.
*   **$\lambda$:** The regularization parameter (controls the trade-off between fitting the training data and keeping weights small).
*   **$w_j^2$:** Penalizes the square of the weights, excluding the bias term $b$.

### Gradient Descent Updates
To minimize the cost function, we perform simultaneous updates for $w_j$ and $b$. The derivative with respect to $w_j$ is modified by the regularization term.

**For $w_j$ (where $j=1, ..., n$):**

$$w_j = w_j - \alpha \left[ \frac{1}{m} \sum_{i=1}^{m} (f_{w,b}(x^{(i)}) - y^{(i)})x_j^{(i)} + \frac{\lambda}{m} w_j \right]$$

**For $b$:**

$$b = b - \alpha \left[ \frac{1}{m} \sum_{i=1}^{m} (f_{w,b}(x^{(i)}) - y^{(i)}) \right]$$

*   **Key Note:** The bias parameter $b$ is **not regularized** (it is not included in the penalty term).

## 3. Key Concepts / Vectorization / Visual Graphs

The update rule for $w_j$ effectively shrinks the weight at each iteration, a process often called "weight decay". Without regularization, high-order polynomial features create complex, wavy decision boundaries that overfit the training set. With an appropriately chosen $\lambda$, the boundary becomes smoother and more robust.

#### Visualizing Decision Boundaries
```text
  Without Regularization (Overfit)      With Regularization ("Just Right")
    |      x                             |       x
    |    x  _.-o                         |    x     o
  x |  /    \  o                         | x  \   /   o
    | x \_/\_/o                          |   x \_/  o
    |   x   o                            |     x  o
    +----------------                    +----------------
   (Wavy, complex boundary)             (Smooth, generalized boundary)
```

## 4. Code Implementation
*(Conceptual illustration of the gradient descent update)*

```python
import numpy as np

def update_weights(w, b, X, y, alpha, lambda_, m):
    # Calculate predictions (sigmoid)
    z = np.dot(X, w) + b
    f_wb = 1 / (1 + np.exp(-z))
    
    # Calculate errors
    error = f_wb - y
    
    # Update w with regularization (weight decay)
    dj_dw = (1/m) * np.dot(X.T, error) + (lambda_/m) * w
    w = w - alpha * dj_dw
    
    # Update b without regularization
    dj_db = (1/m) * np.sum(error)
    b = b - alpha * dj_db
    
    return w, b
```

## 5. Key Terminology & Pitfalls

*   **Weight Decay:** The effect of the regularization term pulling weights towards zero during each gradient descent step.
*   **Regularization Parameter ($\lambda$):** Determines the strength of the penalty. Too high causes underfitting, too low causes overfitting.
*   **Bias Term Excluded:** Remember that the bias term $b$ is not penalized in regularized logistic regression.

> [!TIP]
> Use interactive labs to manually adjust the $\lambda$ parameter and observe its real-time effect on smoothing the decision boundary!
