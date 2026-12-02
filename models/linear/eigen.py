import numpy as np

# Load linear model
data = np.load("linear_model.npz")

A = data["A"]

# Calculate eigenvalues
eigenvalues = np.linalg.eigvals(A)

print("========== Open-loop Eigenvalues ==========")

for i, value in enumerate(eigenvalues):
    print(f"Eigenvalue {i+1}: {value}")

# Stability analysis
real_parts = np.real(eigenvalues)

print("\n========== Stability Analysis ==========")

if np.all(real_parts < 0):
    print("System is asymptotically stable.")
elif np.any(real_parts > 0):
    print("System is unstable.")
else:
    print("System requires further stability analysis.")