import numpy as np

# Mass
M = 1.0       # Cart mass (kg)
m1 = 0.1      # First pole mass (kg)
m2 = 0.1      # Second pole mass (kg)

# Rod length
L1 = 0.25     # First pole length (m)
L2 = 0.25     # Second pole length (m)

# Center of mass
l1 = L1 / 2
l2 = L2 / 2

# Gravity
g = 9.81

# Damping
b = 0.1       # Cart damping
c1 = 0.01     # First pole damping
c2 = 0.01     # Second pole damping

# Moment of inertia
I1 = m1 * L1**2 / 12
I2 = m2 * L2**2 / 12

# Simplified parameters
a = m1 * l1 + m2 * L1
d = m2 * l2
k = m2 * L1 * l2

J1 = I1 + m1 * l1**2 + m2 * L1**2
J2 = I2 + m2 * l2**2

Mt = M + m1 + m2