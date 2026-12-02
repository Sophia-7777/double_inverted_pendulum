import mujoco
import mujoco.viewer
import numpy as np
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from controllers.pole_placement import PolePlacementController
import cv2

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
fps = 60

renderer = mujoco.Renderer(
    model,
    height=height,
    width=width
)

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

video = cv2.VideoWriter(
    "pole_placement.mp4",
    fourcc,
    fps,
    (width, height)
)

# Camera configuration
camera = mujoco.MjvCamera()
mujoco.mjv_defaultCamera(camera)

camera.distance = 4
camera.azimuth = 90
camera.elevation = -15
camera.lookat[:] = [0, 0, 0.5]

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

controller = PolePlacementController(
    control_limit=10.0
)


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
# 7.1 Data recording
# =====================================

time_history = []
theta1_history = []
theta2_history = []
control_history = []

# Record initial state
time_history.append(data.time)

theta1_history.append(data.qpos[hinge1_qpos])

theta2_abs = (
    data.qpos[hinge1_qpos]
    + data.qpos[hinge2_qpos]
)

theta2_history.append(theta2_abs)

control_history.append(0.0)
# =====================================
# 8. Simulation
# =====================================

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
            # Calculate control input
            u, state = controller.control(
                data,
                model
            )

            # Apply control force
            data.ctrl[0] = u

            # Advance simulation
            mujoco.mj_step(model, data)

            # =====================================
            # Record simulation data
            # =====================================

            theta1 = data.qpos[hinge1_qpos]

            # Second pole absolute angle
            theta2 = (
                data.qpos[hinge1_qpos]
                + data.qpos[hinge2_qpos]
            )

            time_history.append(data.time)

            theta1_history.append(theta1)
            theta2_history.append(theta2)

            control_history.append(u)
            # Render frame
            renderer.update_scene(
                data,
                camera=camera
            )

            rgb = renderer.render()

            # Convert RGB to BGR for OpenCV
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
# 9. Calculate Angle RMSE
# =====================================

time_array = np.array(time_history)

theta1_array = np.array(theta1_history)
theta2_array = np.array(theta2_history)

control_array = np.array(control_history)

# Convert radians to degrees
theta1_deg = np.rad2deg(theta1_array)
theta2_deg = np.rad2deg(theta2_array)

# Individual RMSE
rmse_theta1 = np.sqrt(
    np.mean(theta1_array ** 2)
)

rmse_theta2 = np.sqrt(
    np.mean(theta2_array ** 2)
)

# Combined Angle RMSE
angle_rmse = np.sqrt(
    np.mean(
        (theta1_array ** 2 + theta2_array ** 2) / 2
    )
)

print("\n========== Pole Placement Results ==========")

print(f"Simulation time: {time_array[-1]:.3f} s")

print(f"Number of samples: {len(time_array)}")

print(f"First pole RMSE: {np.rad2deg(rmse_theta1):.4f} deg")

print(f"Second pole RMSE: {np.rad2deg(rmse_theta2):.4f} deg")

print(f"Combined Angle RMSE: {np.rad2deg(angle_rmse):.4f} deg")

print(f"Maximum first pole angle: {np.max(np.abs(theta1_deg)):.4f} deg")

print(f"Maximum second pole angle: {np.max(np.abs(theta2_deg)):.4f} deg")

print(f"Maximum control force: {np.max(np.abs(control_array)):.4f} N")
# =====================================
# 10. Plot angle response
# =====================================

plt.figure(figsize=(10, 5))

plt.plot(
time_array,
theta1_deg,
label="Pole 1 Angle"
)

plt.plot(
time_array,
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
f"Pole Placement Pendulum Angles\n"
f"Combined RMSE = {np.degrees(angle_rmse):.4f} deg"
)

plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
"pole_placement_angle_response.png",
dpi=300
)

plt.close()
# =====================================
# 11. Save test results
# =====================================
np.savez(
    "pole_placement_test_results.npz",

    time=time_array,

    theta1=theta1_array,
    theta2=theta2_array,

    theta1_deg=theta1_deg,
    theta2_deg=theta2_deg,

    control=control_array,

    rmse_theta1=rmse_theta1,
    rmse_theta2=rmse_theta2,
    angle_rmse=angle_rmse
)

print("\nResults saved:")
print("1. pole_placement.mp4")
print("2. pole_placement_angle_response.png")
print("3. pole_placement_test_results.npz")

print("\nSimulation finished.")
print("Video saved: pole_placement.mp4")
print("Simulation finished.")