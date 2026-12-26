# Custom AdamW Implementation

## 1. Objective

The project requires implementing one optimizer update rule manually
and demonstrating that it matches the corresponding library optimizer
on a small problem.

We selected AdamW and implemented it independently using PyTorch.

## 2. AdamW Update Rule

AdamW maintains two moving averages:

First moment:

    m_t = beta1 * m_(t-1) + (1 - beta1) * g_t

Second moment:

    v_t = beta2 * v_(t-1) + (1 - beta2) * g_t^2

Bias corrections:

    m_hat = m_t / (1 - beta1^t)

    v_hat = v_t / (1 - beta2^t)

Parameter update with decoupled weight decay:

    theta_t = theta_(t-1) * (1 - lr * weight_decay)
              - lr * m_hat / (sqrt(v_hat) + epsilon)

Unlike traditional L2 regularization, AdamW applies weight decay
separately from the gradient-based adaptive update.

## 3. Implementation

Implementation file:

    src/custom_adamw.py

The CustomAdamW class implements:

- First and second moment estimation.
- Bias correction.
- Decoupled weight decay.
- Parameter updates.
- Optimizer state tracking.

The implementation uses the following hyperparameters for comparison:

| Parameter | Value |
|---|---:|
| Learning rate | 0.001 |
| Beta 1 | 0.9 |
| Beta 2 | 0.999 |
| Epsilon | 1e-8 |
| Weight decay | 0.00001 |

These values match the project's supervised baseline configuration.

## 4. Equivalence Experiment

We compared CustomAdamW against:

    torch.optim.AdamW

Experimental setup:

- Random seed: 42
- Initial parameter tensor: 100 x 20
- Identical initial parameters.
- Identical gradients at every step.
- Identical optimizer hyperparameters.
- Number of optimization steps: 100.

After every update, we calculated the maximum absolute difference
between the two parameter tensors.

## 5. Results

| Metric | Result |
|---|---:|
| Optimization steps | 100 |
| Maximum absolute difference | 2.384185791015625e-07 |
| Final absolute difference | 2.384185791015625e-07 |
| Acceptance tolerance | 1e-6 |
| Equivalence test | PASS |

The maximum observed difference is below the specified tolerance.

Therefore, the custom implementation numerically matches
PyTorch AdamW for the tested setup.

## 6. Automated Test

Test file:

    tests/test_custom_adamw.py

Command:

    python -m pytest tests/test_custom_adamw.py -v

Observed result:

    1 passed in 2.69s

## 7. Conclusion

The AdamW update rule was implemented manually and successfully
validated against PyTorch's AdamW implementation over 100 updates.

This satisfies the custom optimizer implementation and
library-equivalence demonstration requirement.

Note: This experiment validates optimizer update equivalence.
It is separate from the full optimizer hyperparameter study.
