import numpy as np
from models.parameters import M, m1, m2, L1, L2, l1, l2, g, b, c1, c2, I1, I2, a, d, k, J1, J2, Mt


def dynamics(z, u):

    # State variables
    x = z[0]
    dx = z[1]

    theta1 = z[2]
    dtheta1 = z[3]

    theta2 = z[4]
    dtheta2 = z[5]

    delta = theta1 - theta2

    # Generalized coordinates
    q_dot = np.array([
        dx,
        dtheta1,
        dtheta2
    ])

    # Inertia matrix
    Mq = np.array([

        [Mt,
         a*np.cos(theta1),
         d*np.cos(theta2)],

        [a*np.cos(theta1),
         J1,
         k*np.cos(delta)],

        [d*np.cos(theta2),
         k*np.cos(delta),
         J2]

    ])

    # Coriolis and centrifugal terms
    h = np.array([

        -a*np.sin(theta1)*dtheta1**2
        -d*np.sin(theta2)*dtheta2**2,

        k*np.sin(delta)*dtheta2**2,

        -k*np.sin(delta)*dtheta1**2

    ])

    # Gravity terms
    gravity = np.array([

        0,

        -a*g*np.sin(theta1),

        -d*g*np.sin(theta2)

    ])

    # Damping matrix
    D = np.array([

        [b, 0, 0],

        [0, c1+c2, -c2],

        [0, -c2, c2]

    ])

    # Generalized force
    Q = np.array([
        u,
        0,
        0
    ])

    # Solve accelerations
    q_ddot = np.linalg.solve(
        Mq,
        Q - h - gravity - D @ q_dot
    )

    # State derivative
    dz = np.array([

        dx,
        q_ddot[0],

        dtheta1,
        q_ddot[1],

        dtheta2,
        q_ddot[2]

    ])

    return dz