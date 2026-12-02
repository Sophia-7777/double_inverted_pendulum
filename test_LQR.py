import mujoco
import mujoco.viewer
import numpy as np
import time
import cv2  
from controllers.LQR import LQRController

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# =====================================
# 1. Load MuJoCo model
# =====================================

model = mujoco.MjModel.from_xml_path(
    "mujoco/double_inverted_pendulum_2.xml"
)

for name in ["cart", "pole1", "pole2"]:

    body_id = model.body(name).id

    print(f"\n{name}")

    print("Mass:",
          model.body_mass[body_id])

    print("Inertia:",
          model.body_inertia[body_id])

    print("Inertial position:",
          model.body_ipos[body_id])
    
data = mujoco.MjData(model)

# =====================================
# Video recording initialization
# =====================================

width = 1280
height = 720
fps = int(round(1.0 / model.opt.timestep))

renderer = mujoco.Renderer(
    model,
    height=height,
    width=width
)

camera = mujoco.MjvCamera()
mujoco.mjv_defaultCamera(camera)

camera.distance = 3
camera.azimuth = 90
camera.elevation = -15
camera.lookat[:] = [0, 0, 0.5]

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

video = cv2.VideoWriter(
    "lqr_simulation.mp4",
    fourcc,
    fps,
    (width, height)
)

if not video.isOpened():
    raise RuntimeError("Failed to create video writer")

# =====================================
# 2. Check model parameters
# =====================================

cart_id = model.body("cart").id
pole1_id = model.body("pole1").id
pole2_id = model.body("pole2").id

print("========== MuJoCo Model Parameters ==========")

print("Cart mass:", model.body_mass[cart_id])
print("Pole1 mass:", model.body_mass[pole1_id])
print("Pole2 mass:", model.body_mass[pole2_id])

print(
    "Total mass:",
    np.sum(model.body_mass)
)


# =====================================
# 3. Initialize controller
# =====================================

controller = LQRController()



# =====================================
# 4. Initial state
# =====================================

# State vector:
# [x, dx, theta1, dtheta1, theta2, dtheta2]
#
# theta1: First pole angle relative to vertical
# theta2: Second pole angle relative to first pole

z0 = np.array([
    0.2, 0.0,
    0.1, 0.0,
    0.1, 0.0
], dtype=np.float64)


# =====================================
# 5. Get MuJoCo joint addresses
# =====================================

cart_joint_id = model.joint("cart_slide").id
hinge1_id = model.joint("hinge1").id
hinge2_id = model.joint("hinge2").id

# Position addresses
cart_qpos = model.jnt_qposadr[cart_joint_id]
hinge1_qpos = model.jnt_qposadr[hinge1_id]
hinge2_qpos = model.jnt_qposadr[hinge2_id]

# Velocity addresses
cart_dof = model.jnt_dofadr[cart_joint_id]
hinge1_dof = model.jnt_dofadr[hinge1_id]
hinge2_dof = model.jnt_dofadr[hinge2_id]


# =====================================
# 6. Set initial state
# =====================================

# Position
data.qpos[cart_qpos] = z0[0]
data.qpos[hinge1_qpos] = z0[2]
data.qpos[hinge2_qpos] = z0[4]

# Velocity
data.qvel[cart_dof] = z0[1]
data.qvel[hinge1_dof] = z0[3]
data.qvel[hinge2_dof] = z0[5]

# Update MuJoCo state
mujoco.mj_forward(model, data)


# =====================================
# 7. Simulation parameters
# =====================================

simulation_time = 10.0

steps_per_frame = 10

frame_time = (
    model.opt.timestep * steps_per_frame
)

# u0 = -controller.K @ z0

# dz_linear = controller.A @ z0 + controller.B.flatten() * u0

# print("Initial control:", u0)
# print("Linear prediction:", dz_linear)

# data.ctrl[0] = float(u0)

# mujoco.mj_forward(model, data)

# print("MuJoCo acceleration:")
# print(data.qacc)
# =====================================
# 8. Simulation
# =====================================
# =====================================
# Angle data recording
# =====================================

time_data = []
theta1_data = []
theta2_data = []
with mujoco.viewer.launch_passive(model, data) as viewer:

    while (
        data.time < simulation_time
        and viewer.is_running()
    ):

        start_time = time.perf_counter()

        # Physics simulation
        for _ in range(steps_per_frame):

            if data.time >= simulation_time:
                break

            # Calculate control input
            state = controller.get_state(data, model)
            u = controller.compute_control(state)

            # Apply control force
            data.ctrl[0] = u

            # Advance simulation
            mujoco.mj_step(model, data)

            # =====================================
            # Record pendulum angles
            # =====================================

            t = data.time

            # First pole angle relative to vertical
            theta1 = data.qpos[hinge1_qpos]

            # Second pole angle relative to vertical
            # hinge2 is relative to pole1
            theta2 = (
                data.qpos[hinge1_qpos]
                + data.qpos[hinge2_qpos]
            )

            time_data.append(t)
            theta1_data.append(theta1)
            theta2_data.append(theta2)
            # =====================================
            # Record video frame
            # =====================================

            renderer.update_scene(
                data,
                camera=camera
            )

            rgb = renderer.render()

            bgr = cv2.cvtColor(
                rgb,
                cv2.COLOR_RGB2BGR
            )

            video.write(bgr)

        # Update viewer
        viewer.sync()
        # u, state = controller.control(data, model)

        # data.ctrl[0] = u

        # # 更新 MuJoCo 动力学量
        # mujoco.mj_forward(model, data)

        # if data.time < 0.5:
        #     print(
        #         f"t={data.time:.3f} | "
        #         f"theta1={state[2]:.6f} | "
        #         f"theta2={state[4]:.6f} | "
        #         f"u={u:.6f} | "
        #         f"actuator_force={data.actuator_force[0]:.6f} | "
        #         f"qfrc_actuator={data.qfrc_actuator[0]:.6f} | "
        #         f"ncon={data.ncon}"
        #     )

        # mujoco.mj_step(model, data)

        # Synchronize real time and simulation time
        elapsed = time.perf_counter() - start_time

        sleep_time = frame_time - elapsed

        if sleep_time > 0:
            time.sleep(sleep_time)

video.release()
renderer.close()

# =====================================
# Calculate Angle RMSE
# =====================================

theta1_array = np.array(theta1_data)
theta2_array = np.array(theta2_data)

N = len(theta1_array)

# Combined Angle RMSE
angle_rmse = np.sqrt(
    np.sum(theta1_array**2 + theta2_array**2)
    / (2 * N)
)

# Individual Angle RMSE
rmse_theta1 = np.sqrt(np.mean(theta1_array**2))
rmse_theta2 = np.sqrt(np.mean(theta2_array**2))

print("\n========== Angle RMSE Results ==========")

print(f"Number of samples: {N}")

print(
    f"First pole RMSE: "
    f"{np.degrees(rmse_theta1):.4f} deg"
)

print(
    f"Second pole RMSE: "
    f"{np.degrees(rmse_theta2):.4f} deg"
)

print(
    f"Combined Angle RMSE: "
    f"{np.degrees(angle_rmse):.4f} deg"
)
# =====================================
# Plot pendulum angles
# =====================================

theta1_deg = np.degrees(theta1_array)
theta2_deg = np.degrees(theta2_array)

plt.figure(figsize=(10, 5))

plt.plot(
    time_data,
    theta1_deg,
    label="Pole 1 Angle"
)

plt.plot(
    time_data,
    theta2_deg,
    label="Pole 2 Angle"
)

plt.axhline(
    y=0,
    linestyle="--",
    linewidth=1
)

plt.xlabel("Time (s)")
plt.ylabel("Angle (deg)")

plt.title(
    f"LQR Pendulum Angles\n"
    f"Combined RMSE = {np.degrees(angle_rmse):.4f} deg"
)

plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    "lqr_angle_response.png",
    dpi=300
)

plt.close()
print("Video saved: lqr_simulation.mp4")
print("Simulation finished.")