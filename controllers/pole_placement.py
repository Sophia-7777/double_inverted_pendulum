import numpy as np
import control as ct
from pathlib import Path


class PolePlacementController:
    """
    Pole placement state-feedback controller
    for a double inverted pendulum on a cart.

    State vector:
        [x, dx, theta1, dtheta1, theta2, dtheta2]

    Control law:
        u = -K @ (state - target_state)
    """

    def __init__(
        self,
        model_path=None,
        desired_poles=None,
        target_state=None,
        control_limit=20.0
    ):
        """
        Parameters
        ----------
        model_path : str or Path, optional
            Path to linear_model.npz.

        desired_poles : array-like, optional
            Desired closed-loop eigenvalues.

        target_state : array-like, optional
            Desired six-dimensional state.

        control_limit : float
            Maximum absolute control force (N).
        """

        # Default desired poles
        if desired_poles is None:
            desired_poles = [-2.0, -2.5, -3.0, -3.5, -4.0, -4.5]

        self.desired_poles = np.asarray(
            desired_poles, dtype=float
        )

        # Default target state
        if target_state is None:
            target_state = np.zeros(6)

        self.target_state = np.asarray(
            target_state, dtype=float
        )

        if self.target_state.shape != (6,):
            raise ValueError("target_state must have shape (6,)")

        self.control_limit = float(control_limit)

        # Locate linear model
        if model_path is None:
            project_root = Path(__file__).resolve().parents[1]
            model_path = (
                project_root / "models" / "linear" / "linear_model.npz"
            )

        model_path = Path(model_path)

        if not model_path.exists():
            raise FileNotFoundError(
                f"Linear model not found: {model_path}"
            )

        # Load A and B matrices
        model_data = np.load(model_path)

        self.A = model_data["A"]
        self.B = model_data["B"]

        if self.A.shape != (6, 6) or self.B.shape != (6, 1):
            raise ValueError(
                "Expected A shape (6, 6) and B shape (6, 1)"
            )

        # Check controllability
        ctrb_matrix = ct.ctrb(self.A, self.B)
        ctrb_rank = np.linalg.matrix_rank(ctrb_matrix)

        if ctrb_rank != 6:
            raise ValueError(
                f"System is not fully controllable: rank={ctrb_rank}"
            )

        # Calculate feedback gain
        self.K = np.asarray(
            ct.place(self.A, self.B, self.desired_poles),
            dtype=float
        )

        # Closed-loop eigenvalues
        self.closed_loop_eigenvalues = np.linalg.eigvals(
            self.A - self.B @ self.K
        )

        print("Pole Placement Controller initialized.")
        print("Desired poles:", self.desired_poles)
        print("Feedback gain K:")
        print(self.K)
        print("Actual closed-loop eigenvalues:")
        print(self.closed_loop_eigenvalues)

    def get_state(self, data, model):
        """
        Extract the absolute-coordinate state from MuJoCo.

        MuJoCo hinge2 is relative to hinge1.
        The Python model uses absolute angles.
        """

        cart_id = model.joint("cart_slide").id
        hinge1_id = model.joint("hinge1").id
        hinge2_id = model.joint("hinge2").id

        cart_qpos = model.jnt_qposadr[cart_id]
        hinge1_qpos = model.jnt_qposadr[hinge1_id]
        hinge2_qpos = model.jnt_qposadr[hinge2_id]

        cart_dof = model.jnt_dofadr[cart_id]
        hinge1_dof = model.jnt_dofadr[hinge1_id]
        hinge2_dof = model.jnt_dofadr[hinge2_id]

        x = data.qpos[cart_qpos]
        dx = data.qvel[cart_dof]

        theta1 = data.qpos[hinge1_qpos]
        dtheta1 = data.qvel[hinge1_dof]

        theta2 = (
            data.qpos[hinge1_qpos]
            + data.qpos[hinge2_qpos]
        )

        dtheta2 = (
            data.qvel[hinge1_dof]
            + data.qvel[hinge2_dof]
        )

        return np.array([
            x,
            dx,
            theta1,
            dtheta1,
            theta2,
            dtheta2
        ], dtype=float)

    def compute_control(self, state):
        """
        Calculate control force from the current state.

        Returns
        -------
        u : float
            Saturated control force (N).
        """

        state = np.asarray(state, dtype=float)

        if state.shape != (6,):
            raise ValueError("state must have shape (6,)")

        error = state - self.target_state

        u = -float(self.K @ error)

        # Actuator saturation
        u = np.clip(
            u,
            -self.control_limit,
            self.control_limit
        )

        return float(u)

    def control(self, data, model):
        """
        Read MuJoCo state and calculate control force.

        Returns
        -------
        u : float
            Saturated control force (N).
        state : ndarray
            Current six-dimensional state.
        """

        state = self.get_state(data, model)
        u = self.compute_control(state)

        return u, state