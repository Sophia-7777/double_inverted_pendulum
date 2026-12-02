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
    M, m1, m2,
    L1, L2,
    l1, l2,
    g, b, c1, c2,
    I1, I2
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
# 2. Define generalized coordinates
# =====================================

# theta2 is relative to pole1
# Absolute angle of pole2
theta2_abs = theta1 + theta2

q = sp.Matrix([
    x,
    theta1,
    theta2
])

q_dot = sp.Matrix([
    dx,
    dtheta1,
    dtheta2
])

# =====================================
# 3. Inertia matrix
# =====================================

alpha = (
    (m1 * l1 + m2 * L1) * sp.cos(theta1)
    + m2 * l2 * sp.cos(theta2_abs)
)

beta = (
    m2 * l2 * sp.cos(theta2_abs)
)

gamma = (
    I1
    + m1 * l1**2
    + m2 * L1**2
    + I2
    + m2 * l2**2
    + 2 * m2 * L1 * l2 * sp.cos(theta2)
)

delta = (
    I2
    + m2 * l2**2
    + m2 * L1 * l2 * sp.cos(theta2)
)

epsilon = (
    I2 + m2 * l2**2
)

Mt = M + m1 + m2

Mq = sp.Matrix([
    [Mt,    alpha,  beta],
    [alpha, gamma,  delta],
    [beta,  delta,  epsilon]
])

# =====================================
# 4. Coriolis and centrifugal terms
# =====================================

h1 = (
    -(m1 * l1 + m2 * L1)
    * sp.sin(theta1)
    * dtheta1**2

    - m2 * l2
    * sp.sin(theta2_abs)
    * (dtheta1 + dtheta2)**2
)

h2 = (
    -m2 * L1 * l2
    * sp.sin(theta2)
    * (2 * dtheta1 * dtheta2 + dtheta2**2)
)

h3 = (
    m2 * L1 * l2
    * sp.sin(theta2)
    * dtheta1**2
)

h = sp.Matrix([
    h1,
    h2,
    h3
])

# =====================================
# 5. Gravity terms
# =====================================

gravity = sp.Matrix([
    0,

    -(m1 * l1 + m2 * L1)
    * g * sp.sin(theta1)

    - m2 * l2
    * g * sp.sin(theta2_abs),

    -m2 * l2
    * g * sp.sin(theta2_abs)
])

# =====================================
# 6. Damping matrix
# =====================================

D = sp.diag(
    b,
    c1,
    c2
)

# =====================================
# 7. Generalized forces
# =====================================

Q = sp.Matrix([
    u,
    0,
    0
])

# =====================================
# 8. Calculate accelerations
# =====================================

# Mq * q_ddot = Q - h - gravity - D*q_dot

q_ddot = Mq.LUsolve(
    Q - h - gravity - D * q_dot
)

f = sp.Matrix([
    dx,
    q_ddot[0],

    dtheta1,
    q_ddot[1],

    dtheta2,
    q_ddot[2]
])

# =====================================
# 9. Linearization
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

# =====================================
# 10. Print results
# =====================================

np.set_printoptions(
    precision=8,
    suppress=True
)

print("========== A MATRIX ==========")
print(A_num)

print("\n========== B MATRIX ==========")
print(B_num)

# =====================================
# 11. Save linear model
# =====================================

output_path = Path(__file__).resolve().parent / "linear_model.npz"

np.savez(
    output_path,
    A=A_num,
    B=B_num
)

print(f"\nLinear model saved to: {output_path}")