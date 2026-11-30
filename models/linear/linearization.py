import sympy as sp
import numpy as np
import sys
from pathlib import Path

# Add parent directory to Python path
sys.path.insert(
    0,
    str(Path(__file__).resolve().parent.parent)
)

from parameters import (
    M, m1, m2, L1, L2,
    l1, l2, g, b, c1, c2,
    I1, I2, a, d, k, J1, J2, Mt
)

# =====================================
# 1. Define symbolic variables
# =====================================

x, dx = sp.symbols('x dx')
theta1, dtheta1 = sp.symbols('theta1 dtheta1')
theta2, dtheta2 = sp.symbols('theta2 dtheta2')
u = sp.symbols('u')

z = sp.Matrix([
    x, dx,
    theta1, dtheta1,
    theta2, dtheta2
])

# =====================================
# 3. Inertia matrix
# =====================================

delta = theta1 - theta2

Mq = sp.Matrix([
    [Mt, a*sp.cos(theta1), d*sp.cos(theta2)],

    [a*sp.cos(theta1), J1, k*sp.cos(delta)],

    [d*sp.cos(theta2), k*sp.cos(delta), J2]
])

# =====================================
# 4. Coriolis and gravity terms
# =====================================

h = sp.Matrix([
    -a*sp.sin(theta1)*dtheta1**2
    -d*sp.sin(theta2)*dtheta2**2,

    k*sp.sin(delta)*dtheta2**2,

    -k*sp.sin(delta)*dtheta1**2
])

gravity = sp.Matrix([
    0,
    -a*g*sp.sin(theta1),
    -d*g*sp.sin(theta2)
])

D = sp.Matrix([
    [b, 0, 0],
    [0, c1+c2, -c2],
    [0, -c2, c2]
])

q_dot = sp.Matrix([
    dx,
    dtheta1,
    dtheta2
])

Q = sp.Matrix([u, 0, 0])

# =====================================
# 5. Calculate accelerations
# =====================================

q_ddot = Mq.inv() * (Q - h - gravity - D*q_dot)

f = sp.Matrix([
    dx,
    q_ddot[0],
    dtheta1,
    q_ddot[1],
    dtheta2,
    q_ddot[2]
])

# =====================================
# 6. Linearization
# =====================================

A = f.jacobian(z)
B = f.jacobian(sp.Matrix([u]))

equilibrium = {
    x: 0,
    dx: 0,
    theta1: 0,
    dtheta1: 0,
    theta2: 0,
    dtheta2: 0,
    u: 0
}

A_num = np.array(
    A.subs(equilibrium).evalf(),
    dtype=float
)

B_num = np.array(
    B.subs(equilibrium).evalf(),
    dtype=float
)

np.set_printoptions(
    precision=6,
    suppress=True
)

print("========== A MATRIX ==========")
print(A_num)

print("\n========== B MATRIX ==========")
print(B_num)

np.savez(
    "linear_model.npz",
    A=A_num,
    B=B_num
)