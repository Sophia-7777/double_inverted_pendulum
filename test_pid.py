import mujoco
import mujoco.viewer
import numpy as np
import time

from controllers.pid import PIDController


# Load MuJoCo model
model = mujoco.MjModel.from_xml_path(
    "mujoco/double_inverted_pendulum.xml"
)

data = mujoco.MjData(model)


# Initialize controller
controller = PIDController(
    kp=3.5,
    ki=0.0,
    kd=0.0,
    weights=[0.2, 1.0, 0.5],
    control_limit=20.0
)

controller.reset()


# Initial state
# [x, dx, theta1, dtheta1, theta2, dtheta2]
z0 = np.array([
    0.3, 0.0,       # cart position, velocity
    0.20, 0.5,      # theta1, angular velocity
    0.2, 0.3       # theta2, angular velocity
])


# Get joint addresses
cart_id = model.joint("cart_slide").id
hinge1_id = model.joint("hinge1").id
hinge2_id = model.joint("hinge2").id

cart_qpos = model.jnt_qposadr[cart_id]
hinge1_qpos = model.jnt_qposadr[hinge1_id]
hinge2_qpos = model.jnt_qposadr[hinge2_id]

cart_dof = model.jnt_dofadr[cart_id]
hinge1_dof = model.jnt_dofadr[hinge1_id]
hinge2_dof = model.jnt_dofadr[hinge2_id]


# Set initial position
data.qpos[cart_qpos] = z0[0]

data.qpos[hinge1_qpos] = z0[2]
data.qpos[hinge2_qpos] = z0[4] - z0[2]


# Set initial velocity
data.qvel[cart_dof] = z0[1]

data.qvel[hinge1_dof] = z0[3]
data.qvel[hinge2_dof] = z0[5] - z0[3]

mujoco.mj_forward(model, data)


# Simulation settings
simulation_time = 5.0

steps_per_frame = 10

frame_time = model.opt.timestep * steps_per_frame


# Data recording
history = {
    "time": [],
    "x": [],
    "theta1": [],
    "theta2": [],
    "u": []
}


# MuJoCo simulation
with mujoco.viewer.launch_passive(model, data) as viewer:

    while data.time < simulation_time and viewer.is_running():

        start_time = time.perf_counter()

        for _ in range(steps_per_frame):

            if data.time >= simulation_time:
                break

            # PID control
            u, state = controller.control(data, model)

            data.ctrl[0] = u

            # Record data
            history["time"].append(data.time)
            history["x"].append(state[0])
            history["theta1"].append(state[2])
            history["theta2"].append(state[4])
            history["u"].append(u)

            # Physics simulation
            mujoco.mj_step(model, data)

        # Update viewer
        viewer.sync()

        # Real-time synchronization
        elapsed = time.perf_counter() - start_time

        sleep_time = frame_time - elapsed

        if sleep_time > 0:
            time.sleep(sleep_time)


# Save simulation results
np.savez(
    "pid_results.npz",
    time=np.array(history["time"]),
    x=np.array(history["x"]),
    theta1=np.array(history["theta1"]),
    theta2=np.array(history["theta2"]),
    u=np.array(history["u"])
)

print("Simulation finished.")
print("Results saved to pid_results.npz")