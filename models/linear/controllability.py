import numpy as np
import control as ct

data = np.load("linear_model.npz")

A = data["A"]
B = data["B"]

C_matrix = ct.ctrb(A, B)

rank = np.linalg.matrix_rank(C_matrix)

print("Controllability rank:", rank)
print("System order:", A.shape[0])

if rank == A.shape[0]:
    print("System is controllable.")
else:
    print("System is not completely controllable.")