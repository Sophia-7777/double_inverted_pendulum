import mujoco
import mujoco.viewer
import numpy as np
import time

from controllers.pole_placement import PolePlacementController

# Load MuJoCo model
model = mujoco.MjModel.from_xml_path(
    "mujoco/double_inverted_pendulum.xml"
)

data = mujoco.MjData(model)

# Initialize controller
controller = PolePlacementController()

# Initial state
# [x, dx, theta1, dtheta1, theta2, dtheta2]
z0 = np.array([
    0.3, 0.0,       # cart position, velocity
    0.20, 0.5,      # theta1, angular velocity
    0.2, 0.3       # theta2, angular velocity
])

# Convert absolute angles to MuJoCo joint coordinates
cart_id = model.joint("cart_slide").id
hinge1_id = model.joint("hinge1").id
hinge2_id = model.joint("hinge2").id

cart_qpos = model.jnt_qposadr[cart_id]
hinge1_qpos = model.jnt_qposadr[hinge1_id]
hinge2_qpos = model.jnt_qposadr[hinge2_id]

cart_dof = model.jnt_dofadr[cart_id]
hinge1_dof = model.jnt_dofadr[hinge1_id]
hinge2_dof = model.jnt_dofadr[hinge2_id]

data.qpos[cart_qpos] = z0[0]
data.qpos[hinge1_qpos] = z0[2]
data.qpos[hinge2_qpos] = z0[4] - z0[2]

data.qvel[cart_dof] = z0[1]
data.qvel[hinge1_dof] = z0[3]
data.qvel[hinge2_dof] = z0[5] - z0[3]

mujoco.mj_forward(model, data)

# Simulation
simulation_time = 10.0

# 每次刷新画面前推进的物理步数
steps_per_frame = 10

# 对应 0.02 秒仿真时间
frame_time = model.opt.timestep * steps_per_frame

with mujoco.viewer.launch_passive(model, data) as viewer:

    while data.time < simulation_time and viewer.is_running():

        start_time = time.perf_counter()

        # 推进物理仿真
        for _ in range(steps_per_frame):

            if data.time >= simulation_time:
                break

            u, state = controller.control(data, model)

            data.ctrl[0] = u

            mujoco.mj_step(model, data)

        # 刷新 MuJoCo 窗口
        viewer.sync()

        # 控制现实时间与仿真时间基本同步
        elapsed = time.perf_counter() - start_time

        sleep_time = frame_time - elapsed

        if sleep_time > 0:
            time.sleep(sleep_time)

print("Simulation finished.")
