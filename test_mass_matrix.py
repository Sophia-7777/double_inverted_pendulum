import mujoco
import numpy as np
from pathlib import Path
from models.parameters import (
    M, m1, m2,
    L1, L2,
    l1, l2,
    I1, I2
)

model = mujoco.MjModel.from_xml_path(
    "mujoco/double_inverted_pendulum_2.xml"
)


xml_path = Path(
    "mujoco/double_inverted_pendulum_2.xml"
).resolve()

print("Loaded XML path:", xml_path)
cart_id = model.body("cart").id

print("Actual cart mass:", model.body_mass[cart_id])
print("Actual total mass:", model.body_subtreemass[1])
print(
    "Cart subtree mass:",
    model.body_subtreemass[cart_id]
)

data = mujoco.MjData(model)

# ==============================
# Set upright equilibrium
# ==============================

data.qpos[:] = 0
data.qvel[:] = 0

mujoco.mj_forward(model, data)

# ==============================
# MuJoCo mass matrix
# ==============================

M_mujoco = np.zeros((model.nv, model.nv))

mujoco.mj_fullM(
    model,
    M_mujoco,
    data.qM
)

# ==============================
# Python mass matrix
# ==============================

A = (m1*l1 + m2*L1) + m2*l2

B = m2*l2

C = (
    I1 + m1*l1**2
    + m2*L1**2
    + I2 + m2*l2**2
    + 2*m2*L1*l2
)

D = (
    I2 + m2*l2**2
    + m2*L1*l2
)

E = I2 + m2*l2**2

M_python = np.array([
    [M + m1 + m2, A, B],
    [A, C, D],
    [B, D, E]
])

# ==============================
# Results
# ==============================

print("Parameters:")
print("M =", M)
print("m1 =", m1)
print("m2 =", m2)

print("\nMuJoCo mass matrix:")
print(M_mujoco)

print("\nPython mass matrix:")
print(M_python)

print("\nDifference:")
print(M_mujoco - M_python)

print("\nMaximum absolute error:")
print(np.max(np.abs(M_mujoco - M_python)))