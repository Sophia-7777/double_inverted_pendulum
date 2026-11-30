import mujoco
import mujoco.viewer
import numpy as np
import time

model = mujoco.MjModel.from_xml_path(
    "mujoco/double_inverted_pendulum.xml"
)

data = mujoco.MjData(model)

with mujoco.viewer.launch_passive(model, data) as viewer:

    while viewer.is_running():

        # Physics simulation
        mujoco.mj_step(model, data)

        # 1. Read position
        x = data.qpos[0]
        alpha1 = data.qpos[1]
        alpha2 = data.qpos[2]

        # 2. Read velocity
        dx = data.qvel[0]
        dalpha1 = data.qvel[1]
        dalpha2 = data.qvel[2]

        # 4. Calculate absolute angles
        theta1 = alpha1
        theta2 = alpha1 + alpha2

        dtheta1 = dalpha1
        dtheta2 = dalpha1 + dalpha2
        # 3. Construct state vector
        z = np.array([
            x,
            dx,
            theta1,
            dtheta1,
            theta2,
            dtheta2
        ])

        

        # 5. Print states
        print(
            f"x={x:.4f}, "
            f"dx={dx:.4f}, "
            f"alpha1={alpha1:.4f}, "
            f"dalpha1={dalpha1:.4f}, "
            f"alpha2={alpha2:.4f}, "
            f"dalpha2={dalpha2:.4f}"
        )

        viewer.sync()

        time.sleep(model.opt.timestep)