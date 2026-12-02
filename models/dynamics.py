import numpy as np

from models.parameters import (
    M, m1, m2,
    L1, L2,
    l1, l2,
    g, b, c1, c2,
    I1, I2
)


def dynamics(z, u):

    # ==============================
    # State variables
    # ==============================

    x = z[0]
    dx = z[1]

    theta1 = z[2]
    dtheta1 = z[3]

    theta2 = z[4]
    dtheta2 = z[5]

    theta2_abs = theta1 + theta2

    # ==============================
    # Generalized velocities
    # ==============================

    q_dot = np.array([
        dx,
        dtheta1,
        dtheta2
    ])

    # ==============================
    # Inertia matrix
    # ==============================

    A = (m1 * l1 + m2 * L1) * np.cos(theta1) \
        + m2 * l2 * np.cos(theta2_abs)

    B = m2 * l2 * np.cos(theta2_abs)

    C = (
        I1 + m1 * l1**2
        + m2 * L1**2
        + I2 + m2 * l2**2
        + 2 * m2 * L1 * l2 * np.cos(theta2)
    )

    D = (
        I2 + m2 * l2**2
        + m2 * L1 * l2 * np.cos(theta2)
    )

    E = I2 + m2 * l2**2

    Mq = np.array([

        [M + m1 + m2, A, B],

        [A, C, D],

        [B, D, E]

    ])

    # ==============================
    # Coriolis and centrifugal terms
    # ==============================

    h1 = (
        -(m1 * l1 + m2 * L1)
        * np.sin(theta1) * dtheta1**2

        -m2 * l2
        * np.sin(theta2_abs)
        * (dtheta1 + dtheta2)**2
    )

    h2 = (
        -m2 * L1 * l2
        * np.sin(theta2)
        * (2 * dtheta1 * dtheta2 + dtheta2**2)
    )

    h3 = (
        m2 * L1 * l2
        * np.sin(theta2)
        * dtheta1**2
    )

    h = np.array([
        h1,
        h2,
        h3
    ])

    # ==============================
    # Gravity terms
    # ==============================

    gravity = np.array([

        0,

        -(m1 * l1 + m2 * L1)
        * g * np.sin(theta1)
        -m2 * l2
        * g * np.sin(theta2_abs),

        -m2 * l2
        * g * np.sin(theta2_abs)

    ])

    # ==============================
    # Damping matrix
    # ==============================

    damping = np.diag([
        b,
        c1,
        c2
    ])

    # ==============================
    # Generalized force
    # ==============================

    Q = np.array([
        u,
        0,
        0
    ])

    # ==============================
    # Solve accelerations
    # ==============================

    q_ddot = np.linalg.solve(
        Mq,
        Q - h - gravity - damping @ q_dot
    )

    # ==============================
    # State derivative
    # ==============================

    dz = np.array([

        dx,
        q_ddot[0],

        dtheta1,
        q_ddot[1],

        dtheta2,
        q_ddot[2]

    ])

    return dz