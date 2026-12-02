import mujoco
import numpy as np

from models.dynamics import dynamics


# =====================================
# 1. Load MuJoCo model
# =====================================

model = mujoco.MjModel.from_xml_path(
    "mujoco/double_inverted_pendulum_2.xml"
)

data = mujoco.MjData(model)


# =====================================
# 2. Define test state
# =====================================

z = np.array([
    0.1, 0.2,
    0.05, 0.1,
    -0.03, 0.15
])

u = 1.0


# =====================================
# 3. Set MuJoCo state
# =====================================

joint_names = [
    "cart_slide",
    "hinge1",
    "hinge2"
]

for i, name in enumerate(joint_names):

    joint_id = model.joint(name).id

    qpos_id = model.jnt_qposadr[joint_id]

    dof_id = model.jnt_dofadr[joint_id]

    data.qpos[qpos_id] = z[2*i]

    data.qvel[dof_id] = z[2*i+1]


# =====================================
# 4. Apply control
# =====================================

data.ctrl[0] = u


# =====================================
# 5. MuJoCo forward dynamics
# =====================================

mujoco.mj_forward(model, data)

mujoco_acc = data.qacc.copy()


# =====================================
# 6. Analytical dynamics
# =====================================

dz = dynamics(z, u)

analytical_acc = np.array([
    dz[1],
    dz[3],
    dz[5]
])


# =====================================
# 7. Compare
# =====================================

print("========== Acceleration Comparison ==========")

print("\nAnalytical acceleration:")
print(analytical_acc)

print("\nMuJoCo acceleration:")
print(mujoco_acc)

print("\nAbsolute error:")
print(np.abs(analytical_acc - mujoco_acc))

print("\nMaximum error:")
print(np.max(np.abs(analytical_acc - mujoco_acc)))