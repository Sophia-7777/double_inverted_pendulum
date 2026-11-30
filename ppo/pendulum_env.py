import gymnasium as gym
from gymnasium import spaces

import mujoco
import numpy as np
from pathlib import Path


class DoubleInvertedPendulumEnv(gym.Env):

    metadata = {"render_modes": []}

    def __init__(
        self,
        xml_path=None,
        simulation_time=10.0,
        control_limit=20.0
    ):
        super().__init__()

        # Locate MuJoCo XML
        if xml_path is None:
            project_root = Path(__file__).resolve().parents[1]
            xml_path = project_root / "mujoco" / "double_inverted_pendulum.xml"

        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)

        self.simulation_time = simulation_time
        self.control_limit = control_limit

        self.dt = self.model.opt.timestep
        self.max_steps = int(simulation_time / self.dt)

        # Joint addresses
        self.cart_id = self.model.joint("cart_slide").id
        self.hinge1_id = self.model.joint("hinge1").id
        self.hinge2_id = self.model.joint("hinge2").id

        self.cart_qpos = self.model.jnt_qposadr[self.cart_id]
        self.hinge1_qpos = self.model.jnt_qposadr[self.hinge1_id]
        self.hinge2_qpos = self.model.jnt_qposadr[self.hinge2_id]

        self.cart_dof = self.model.jnt_dofadr[self.cart_id]
        self.hinge1_dof = self.model.jnt_dofadr[self.hinge1_id]
        self.hinge2_dof = self.model.jnt_dofadr[self.hinge2_id]

        # Discrete action: 0 -> -10N, 1 -> +10N
        self.action_space = spaces.Discrete(2)

        # Observation:
        # [x, dx, theta1, dtheta1, theta2, dtheta2]
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(6,),
            dtype=np.float32
        )


        self.step_count = 0
        self.steps_beyond_done = None

    def get_state(self):

        x = self.data.qpos[self.cart_qpos]
        dx = self.data.qvel[self.cart_dof]

        theta1 = self.data.qpos[self.hinge1_qpos]
        dtheta1 = self.data.qvel[self.hinge1_dof]

        # MuJoCo hinge2 is relative to hinge1
        theta2 = (
            self.data.qpos[self.hinge1_qpos]
            + self.data.qpos[self.hinge2_qpos]
        )

        dtheta2 = (
            self.data.qvel[self.hinge1_dof]
            + self.data.qvel[self.hinge2_dof]
        )

        return np.array([
            x, dx,
            theta1, dtheta1,
            theta2, dtheta2
        ], dtype=np.float32)

    def get_observation(self):

        return self.get_state()

    def set_state(self, state):

        x, dx, theta1, dtheta1, theta2, dtheta2 = state

        # Convert absolute angles to MuJoCo coordinates
        self.data.qpos[self.cart_qpos] = x

        self.data.qpos[self.hinge1_qpos] = theta1
        self.data.qpos[self.hinge2_qpos] = theta2 - theta1

        self.data.qvel[self.cart_dof] = dx

        self.data.qvel[self.hinge1_dof] = dtheta1
        self.data.qvel[self.hinge2_dof] = dtheta2 - dtheta1

        mujoco.mj_forward(self.model, self.data)

    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        mujoco.mj_resetData(self.model, self.data)

        self.step_count = 0

        if options is not None and "initial_state" in options:

            # Fixed initial state for evaluation
            initial_state = np.asarray(
                options["initial_state"],
                dtype=np.float32
            )

        else:

            # Random initial states for training
            # Random initial states for training
            initial_state = self.np_random.uniform(
                low=-0.05,
                high=0.05,
                size=6
            ).astype(np.float32)

            self.set_state(initial_state)

        return self.get_observation(), {}

    def step(self, action):

        self.step_count += 1

        # Convert discrete action to physical force
        if action == 0:
            u = -20.0
        elif action == 1:
            u = 20.0
        else:
            raise ValueError(f"Invalid action: {action}")

        self.data.ctrl[0] = u

        # Advance MuJoCo by one physics step
        mujoco.mj_step(self.model, self.data)

        state = self.get_state()

        x, dx, theta1, dtheta1, theta2, dtheta2 = state

        # Terminate if the system leaves the operating region
        terminated = bool(
            abs(x) > 2.4
            or abs(theta1) > np.deg2rad(12)
            or abs(theta2) > np.deg2rad(12)
        )

        # Survival reward
        if not terminated:
            reward = 1.0
        elif self.steps_beyond_done is None:
            self.steps_beyond_done = 0
            reward = 1.0
        else:
            self.steps_beyond_done += 1
            reward = 0.0

        truncated = bool(
            self.step_count >= self.max_steps
        )

        info = {
            "state": state.copy(),
            "control_force": u
        }

        return (
            self.get_observation(),
            float(reward),
            terminated,
            truncated,
            info
        )