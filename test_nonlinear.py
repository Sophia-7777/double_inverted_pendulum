import numpy as np
import mujoco
import matplotlib.pyplot as plt

from scipy.integrate import solve_ivp
from models.dynamics import dynamics

from pathlib import Path


# =====================================
# 1. Initial conditions
# Relative coordinates
# =====================================

z0 = np.array([
    0.0,    # x
    0.0,    # dx
    0.05,   # theta1
    0.0,    # dtheta1
    0.0,    # theta2 (relative)
    0.0     # dtheta2
])


# =====================================
# 2. Load MuJoCo model
# =====================================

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

dt = model.opt.timestep
T = 1.0

time_array = np.arange(0, T + dt / 2, dt)


# =====================================
# 3. Get joint IDs
# =====================================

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

qadr = model.jnt_qposadr
vadr = model.jnt_dofadr


# =====================================
# 4. SciPy simulation
# =====================================

sol = solve_ivp(
    lambda t, z: dynamics(z, 0.0),
    [0, T],
    z0,
    t_eval=time_array,
    method="RK45",
    max_step=dt,
    rtol=1e-9,
    atol=1e-11
)

if not sol.success:
    raise RuntimeError(sol.message)

scipy_result = sol.y.T


# =====================================
# 5. Initialize MuJoCo
# =====================================

data.qpos[qadr[cart_id]] = z0[0]
data.qpos[qadr[hinge1_id]] = z0[2]
data.qpos[qadr[hinge2_id]] = z0[4]

data.qvel[vadr[cart_id]] = z0[1]
data.qvel[vadr[hinge1_id]] = z0[3]
data.qvel[vadr[hinge2_id]] = z0[5]

data.ctrl[0] = 0.0

mujoco.mj_forward(model, data)

# =====================================
# Compare initial accelerations
# =====================================

# Python acceleration
dz_python = dynamics(z0, 0.0)

qdd_python = dz_python[[1, 3, 5]]

# MuJoCo acceleration
qdd_mujoco = data.qacc.copy()

print("\n========== Initial Acceleration ==========")

print("Python:")
print(qdd_python)

print("\nMuJoCo:")
print(qdd_mujoco)

print("\nDifference:")
print(qdd_python - qdd_mujoco)

print("\n========== MuJoCo Parameters ==========")

for i in range(model.nbody):

    print(
        model.body(i).name,
        "mass =", model.body_mass[i],
        "inertia =", model.body_inertia[i]
    )

print("\nJoint damping:")

for i in range(model.njnt):

    print(
        model.joint(i).name,
        "damping =", model.dof_damping[model.jnt_dofadr[i]]
    )

print("Total model mass:",
      np.sum(model.body_mass))

print("Cart body mass:",
      model.body_mass[mujoco.mj_name2id(
          model,
          mujoco.mjtObj.mjOBJ_BODY,
          "cart"
      )])

print("Pole1 body mass:",
      model.body_mass[mujoco.mj_name2id(
          model,
          mujoco.mjtObj.mjOBJ_BODY,
          "pole1"
      )])

print("Pole2 body mass:",
      model.body_mass[mujoco.mj_name2id(
          model,
          mujoco.mjtObj.mjOBJ_BODY,
          "pole2"
      )])

# =====================================
# 6. MuJoCo simulation
# =====================================

mujoco_result = []

for i in range(len(time_array)):

    alpha1 = data.qpos[qadr[hinge1_id]]
    alpha2 = data.qpos[qadr[hinge2_id]]

    theta1 = alpha1
    theta2 = alpha1 + alpha2

    mujoco_result.append([
        data.qpos[qadr[cart_id]],
        theta1,
        theta2
    ])

    if i < len(time_array) - 1:
        mujoco.mj_step(model, data)

mujoco_result = np.array(mujoco_result)


# =====================================
# 7. Extract SciPy results
# Convert relative angle to absolute angle
# =====================================

scipy_x = scipy_result[:, 0]

scipy_theta1 = scipy_result[:, 2]

scipy_theta2 = (
    scipy_result[:, 2] + scipy_result[:, 4]
)


# =====================================
# 8. Extract MuJoCo results
# =====================================

mujoco_x = mujoco_result[:, 0]
mujoco_theta1 = mujoco_result[:, 1]
mujoco_theta2 = mujoco_result[:, 2]


# =====================================
# 9. Calculate RMSE
# =====================================

def rmse(a, b):
    return np.sqrt(np.mean((a - b)**2))


print("========== RMSE ==========")

print("Cart position:",
      rmse(scipy_x, mujoco_x))

print("First pole angle:",
      rmse(scipy_theta1, mujoco_theta1))

print("Second pole angle:",
      rmse(scipy_theta2, mujoco_theta2))


# =====================================
# 10. Plot comparison
# =====================================

fig, axes = plt.subplots(
    3, 1,
    figsize=(10, 9)
)

axes[0].plot(
    time_array,
    scipy_x,
    label="SciPy"
)

axes[0].plot(
    time_array,
    mujoco_x,
    "--",
    label="MuJoCo"
)

axes[0].set_ylabel("Cart position (m)")
axes[0].legend()
axes[0].grid()


axes[1].plot(
    time_array,
    scipy_theta1,
    label="SciPy"
)

axes[1].plot(
    time_array,
    mujoco_theta1,
    "--",
    label="MuJoCo"
)

axes[1].set_ylabel("Theta 1 (rad)")
axes[1].legend()
axes[1].grid()


axes[2].plot(
    time_array,
    scipy_theta2,
    label="SciPy"
)

axes[2].plot(
    time_array,
    mujoco_theta2,
    "--",
    label="MuJoCo"
)

axes[2].set_ylabel("Theta 2 absolute (rad)")
axes[2].set_xlabel("Time (s)")
axes[2].legend()
axes[2].grid()

plt.tight_layout()
plt.show()