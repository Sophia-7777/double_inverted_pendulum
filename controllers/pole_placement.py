import numpy as np
import control as ct
from pathlib import Path


class PolePlacementController:
    """
    Pole placement state-feedback controller
    for a double inverted pendulum on a cart.

    State vector:
        [x, dx, theta1, dtheta1, theta2, dtheta2]

    theta1:
        First pole angle relative to vertical.

    theta2:
        Second pole angle relative to the first pole.

    Control law:
        u = -K @ (state - target_state)

    Linear system:
        x_dot = A @ x + B @ u
    """

    def __init__(
        self,
        model_path=None,
        desired_poles=None,
        target_state=None,
        control_limit=10.0
    ):

        # =====================================
        # 1. Desired closed-loop poles
        # =====================================

        if desired_poles is None:
            desired_poles = [
                -16.23644530,
                -3.48994866,
                -3.08594873 + 0.74293957j,
                -3.08594873 - 0.74293957j,
                -0.53108943 + 0.46666178j,
                -0.53108943 - 0.46666178j
            ]

        self.desired_poles = np.asarray(
            desired_poles,
            dtype=complex
        )

        if self.desired_poles.shape != (6,):
            raise ValueError(
                "desired_poles must contain exactly 6 poles."
            )

        if not np.all(np.isfinite(self.desired_poles)):
            raise ValueError(
                "Desired poles must be finite."
            )

        if np.any(self.desired_poles >= 0):
            raise ValueError(
                "All desired poles must be negative."
            )

        if len(np.unique(self.desired_poles)) != 6:
            raise ValueError(
                "Desired poles must be distinct."
            )

        # =====================================
        # 2. Target state
        # =====================================

        if target_state is None:
            target_state = np.zeros(6)

        self.target_state = np.asarray(
            target_state,
            dtype=float
        )

        if self.target_state.shape != (6,):
            raise ValueError(
                "target_state must have shape (6,)."
            )

        if not np.all(np.isfinite(self.target_state)):
            raise ValueError(
                "Target state contains invalid values."
            )

        # =====================================
        # 3. Control saturation
        # =====================================

        self.control_limit = float(control_limit)

        if (
            not np.isfinite(self.control_limit)
            or self.control_limit <= 0
        ):
            raise ValueError(
                "control_limit must be a positive finite number."
            )

        # =====================================
        # 4. Load linear model
        # =====================================

        if model_path is None:

            # Project root:
            # double_inverted_pendulum/

            project_root = Path(
                __file__
            ).resolve().parents[1]

            model_path = (
                project_root
                / "models"
                / "linear"
                / "linear_model.npz"
            )

        model_path = Path(
            model_path
        ).resolve()

        if not model_path.exists():
            raise FileNotFoundError(
                f"Linear model not found: {model_path}"
            )

        model_data = np.load(model_path)

        self.A = np.asarray(
            model_data["A"],
            dtype=float
        )

        self.B = np.asarray(
            model_data["B"],
            dtype=float
        )

        if self.A.shape != (6, 6):
            raise ValueError(
                f"Expected A shape (6, 6), got {self.A.shape}"
            )

        if self.B.shape != (6, 1):
            raise ValueError(
                f"Expected B shape (6, 1), got {self.B.shape}"
            )

        if not (
            np.all(np.isfinite(self.A))
            and np.all(np.isfinite(self.B))
        ):
            raise ValueError(
                "Linear model contains invalid values."
            )

        print("========== Linear Model ==========")
        print("Model path:", model_path)

        print("\nA matrix:")
        print(self.A)

        print("\nB matrix:")
        print(self.B)

        # =====================================
        # 5. Open-loop eigenvalues
        # =====================================

        self.open_loop_eigenvalues = np.linalg.eigvals(
            self.A
        )

        self.open_loop_stable = np.all(
            np.real(self.open_loop_eigenvalues) < 0
        )

        print("\n========== Open-loop Stability ==========")

        for i, eigenvalue in enumerate(
            self.open_loop_eigenvalues,
            start=1
        ):
            print(
                f"Eigenvalue {i}: {eigenvalue:.8f}"
            )

        if self.open_loop_stable:
            print("Open-loop system is asymptotically stable.")
        else:
            print("Open-loop system is unstable.")

        # =====================================
        # 6. Controllability analysis
        # =====================================

        ctrb_matrix = ct.ctrb(
            self.A,
            self.B
        )

        self.ctrb_rank = np.linalg.matrix_rank(
            ctrb_matrix
        )

        self.system_order = self.A.shape[0]

        print("\n========== Controllability Analysis ==========")

        print(
            "Controllability matrix shape:",
            ctrb_matrix.shape
        )

        print(
            "Controllability rank:",
            self.ctrb_rank
        )

        print(
            "System order:",
            self.system_order
        )

        if self.ctrb_rank != self.system_order:
            raise ValueError(
                "System is not completely controllable: "
                f"rank={self.ctrb_rank}, "
                f"order={self.system_order}."
            )

        print(
            "Result: System is completely controllable."
        )

        # =====================================
        # 7. Pole placement
        # =====================================

        self.K = np.asarray(
            ct.place(
                self.A,
                self.B,
                self.desired_poles
            ),
            dtype=float
        )

        # =====================================
        # 8. Closed-loop system
        # =====================================

        self.A_cl = (
            self.A - self.B @ self.K
        )

        self.closed_loop_eigenvalues = np.linalg.eigvals(
            self.A_cl
        )

        # =====================================
        # 9. Verify closed-loop stability
        # =====================================

        self.closed_loop_stable = np.all(
            np.real(self.closed_loop_eigenvalues) < 0
        )

        if not self.closed_loop_stable:
            raise RuntimeError(
                "Pole placement failed: "
                "closed-loop system is not asymptotically stable."
            )

        # Verify pole placement accuracy
        pole_error = np.max(
            np.abs(
                np.sort_complex(self.closed_loop_eigenvalues)
                - np.sort_complex(self.desired_poles)
            )
        )

        print("\n========== Pole Placement ==========")

        print("Desired poles:")
        print(self.desired_poles)

        print("\nFeedback gain K:")
        print(self.K)

        print("\nClosed-loop eigenvalues:")
        print(self.closed_loop_eigenvalues)

        print("\nMaximum pole placement error:")
        print(f"{pole_error:.3e}")

        print("\nControl force limit:")
        print(f"+/- {self.control_limit} N")

        print(
            "\nClosed-loop system is asymptotically stable."
        )

        print("\n========== Controller Initialized ==========")

    # =====================================
    # 10. Extract MuJoCo state
    # =====================================

    def get_state(self, data, model):
        """
        Extract the system state from MuJoCo.

        State:
            [x, dx, theta1, dtheta1, theta2, dtheta2]

        theta1:
            First hinge angle.

        theta2:
            Second hinge angle relative to the first pole.
        """

        cart_joint_id = model.joint(
            "cart_slide"
        ).id

        hinge1_joint_id = model.joint(
            "hinge1"
        ).id

        hinge2_joint_id = model.joint(
            "hinge2"
        ).id

        # Position addresses
        cart_qpos = model.jnt_qposadr[
            cart_joint_id
        ]

        hinge1_qpos = model.jnt_qposadr[
            hinge1_joint_id
        ]

        hinge2_qpos = model.jnt_qposadr[
            hinge2_joint_id
        ]

        # Velocity addresses
        cart_dof = model.jnt_dofadr[
            cart_joint_id
        ]

        hinge1_dof = model.jnt_dofadr[
            hinge1_joint_id
        ]

        hinge2_dof = model.jnt_dofadr[
            hinge2_joint_id
        ]

        state = np.array([
            data.qpos[cart_qpos],
            data.qvel[cart_dof],

            data.qpos[hinge1_qpos],
            data.qvel[hinge1_dof],

            data.qpos[hinge2_qpos],
            data.qvel[hinge2_dof]

        ], dtype=float)

        if not np.all(np.isfinite(state)):
            raise ValueError(
                "MuJoCo state contains invalid values."
            )

        return state

    # =====================================
    # 11. Compute control input
    # =====================================

    def compute_control(self, state):
        """
        State-feedback control law:

            u = -K @ (state - target_state)

        Control input:
            u: Cart force (N)

        Control saturation:
            -control_limit <= u <= control_limit
        """

        state = np.asarray(
            state,
            dtype=float
        )

        if state.shape != (6,):
            raise ValueError(
                "state must have shape (6,)."
            )

        if not np.all(np.isfinite(state)):
            raise ValueError(
                "State contains invalid values."
            )

        # State error
        error = (
            state - self.target_state
        )

        # State feedback
        u = -float(
            (self.K @ error).item()
        )

        if not np.isfinite(u):
            raise FloatingPointError(
                "Control input is not finite."
            )

        # Actuator saturation
        u = np.clip(
            u,
            -self.control_limit,
            self.control_limit
        )

        return float(u)

    # =====================================
    # 12. Control interface
    # =====================================

    def control(self, data, model):
        """
        Read MuJoCo state and calculate control force.

        Returns:
            u: Control force (N).
            state: Current state vector.
        """

        state = self.get_state(
            data,
            model
        )

        u = self.compute_control(
            state
        )

        return u, state
