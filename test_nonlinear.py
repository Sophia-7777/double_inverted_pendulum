import numpy as np
import mujoco
import matplotlib.pyplot as plt

from scipy.integrate import solve_ivp
from models.dynamics import dynamics


# =====================================
# 3. Initial conditions
# =====================================

# Absolute angles
z0 = np.array([
    0.0,       # x
    0.0,       # dx
    0.02,      # theta1
    0.0,       # dtheta1
    0.01,      # theta2
    0.0        # dtheta2
])

model = mujoco.MjModel.from_xml_path(
    "mujoco/double_inverted_pendulum.xml"
)
# for i in range(model.nbody):
#     print(
#         model.body(i).name,
#         "mass =", model.body_mass[i],
#         "inertia =", model.body_inertia[i]
#     )

data = mujoco.MjData(model)

dt = model.opt.timestep
T = 1.0

time_array = np.arange(0, T + dt/2, dt)

# Get joint IDs
cart_id = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_JOINT,
    "cart_slide"
)

hinge1_id = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_JOINT,
    "hinge1"
)

hinge2_id = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_JOINT,
    "hinge2"
)
# =====================================
# 5. SciPy simulation
# =====================================

sol = solve_ivp(
    lambda t, z: dynamics(z, 0),
    [0, T],
    z0,
    t_eval=time_array,
    method="RK45",
    max_step=dt,
    rtol=1e-9,
    atol=1e-11
)

scipy_result = sol.y.T


# Get qpos and qvel addresses
qadr = model.jnt_qposadr
vadr = model.jnt_dofadr

# Position
data.qpos[qadr[cart_id]] = z0[0]
data.qpos[qadr[hinge1_id]] = z0[2]

# Second joint angle is relative
data.qpos[qadr[hinge2_id]] = z0[4] - z0[2]

# Velocity
data.qvel[vadr[cart_id]] = z0[1]
data.qvel[vadr[hinge1_id]] = z0[3]
data.qvel[vadr[hinge2_id]] = z0[5] - z0[3]
mujoco.mj_forward(model, data)


# =====================================
# 7. MuJoCo simulation
# =====================================

mujoco_result = []

for i in range(len(time_array)):
    x = data.qpos[qadr[cart_id]]
    alpha1 = data.qpos[qadr[hinge1_id]]
    alpha2 = data.qpos[qadr[hinge2_id]]
    theta1 = alpha1
    theta2 = alpha1 + alpha2

    mujoco_result.append([
        x,
        theta1,
        theta2
    ])

    if i < len(time_array) - 1:
        # No external control force
        data.ctrl[0] = 0
        mujoco.mj_step(model, data)

mujoco_result = np.array(mujoco_result)


# =====================================
# 8. Extract SciPy results
# =====================================

scipy_x = scipy_result[:, 0]
scipy_theta1 = scipy_result[:, 2]
scipy_theta2 = scipy_result[:, 4]

mujoco_x = mujoco_result[:, 0]
mujoco_theta1 = mujoco_result[:, 1]
mujoco_theta2 = mujoco_result[:, 2]


# =====================================
# 9. Calculate RMSE
# =====================================

def rmse(a, b):
    return np.sqrt(np.mean((a-b)**2))

print("========== RMSE ==========")
print("Cart position:", rmse(scipy_x, mujoco_x))
print("First pole angle:", rmse(scipy_theta1, mujoco_theta1))
print("Second pole angle:", rmse(scipy_theta2, mujoco_theta2))


# =====================================
# 10. Plot comparison
# =====================================

fig, axes = plt.subplots(3, 1, figsize=(10, 9))

axes[0].plot(time_array, scipy_x,
             label="SciPy")

axes[0].plot(time_array, mujoco_x,
             "--", label="MuJoCo")

axes[0].set_ylabel("Cart position (m)")
axes[0].legend()
axes[0].grid()


axes[1].plot(time_array, scipy_theta1,
             label="SciPy")

axes[1].plot(time_array, mujoco_theta1,
             "--", label="MuJoCo")

axes[1].set_ylabel("Theta 1 (rad)")
axes[1].legend()
axes[1].grid()


axes[2].plot(time_array, scipy_theta2,
             label="SciPy")

axes[2].plot(time_array, mujoco_theta2,
             "--", label="MuJoCo")

axes[2].set_ylabel("Theta 2 (rad)")
axes[2].set_xlabel("Time (s)")
axes[2].legend()
axes[2].grid()


plt.tight_layout()
plt.show()