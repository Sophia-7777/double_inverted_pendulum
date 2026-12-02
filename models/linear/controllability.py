import numpy as np
import control as ct

# Load linear model
data = np.load("linear_model.npz")

A = data["A"]
B = data["B"]

# Controllability matrix
C_matrix = ct.ctrb(A, B)

# Calculate rank
rank = np.linalg.matrix_rank(C_matrix)
system_order = A.shape[0]

print("========== Controllability Analysis ==========")
print("Controllability matrix shape:", C_matrix.shape)
print("Controllability rank:", rank)
print("System order:", system_order)

if rank == system_order:
    print("Result: System is completely controllable.")
else:
    print("Result: System is NOT completely controllable.")