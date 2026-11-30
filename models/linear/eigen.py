import numpy as np

data = np.load("linear_model.npz")

A = data["A"]

eigenvalues = np.linalg.eigvals(A)

print("Open-loop eigenvalues:")
for value in eigenvalues:
    print(value)