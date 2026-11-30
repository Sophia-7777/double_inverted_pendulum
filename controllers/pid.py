import numpy as np


class PIDController:
    """
    Weighted-error PID controller for a double inverted pendulum.

    State vector:
        [x, dx, theta1, dtheta1, theta2, dtheta2]

    Control law:
        u = -(Kp * e + Ki * integral(e) + Kd * de/dt)

    The controller uses absolute angles for both pendulums.
    """

    def __init__(
        self,
        kp=100.0,
        ki=0.0,
        kd=20.0,
        weights=None,
        target_state=None,
        control_limit=20.0,
        integral_limit=10.0
    ):
        """
        Parameters
        ----------
        kp, ki, kd : float
            PID gains.

        weights : array-like
            Weights for cart position, first pole angle,
            and second pole angle.

        target_state : array-like
            Desired six-dimensional state.

        control_limit : float
            Maximum absolute control force (N).

        integral_limit : float
            Maximum absolute integral error.
        """

        self.kp = float(kp)
        self.ki = float(ki)
        self.kd = float(kd)

        # Weights: [cart position, theta1, theta2]
        if weights is None:
            weights = [0.2, 1.0, 0.5]

        self.weights = np.asarray(weights, dtype=float)

        if self.weights.shape != (3,):
            raise ValueError("weights must have shape (3,)")

        # Target state:
        # [x, dx, theta1, dtheta1, theta2, dtheta2]
        if target_state is None:
            target_state = np.zeros(6)

        self.target_state = np.asarray(
            target_state, dtype=float
        )

        if self.target_state.shape != (6,):
            raise ValueError("target_state must have shape (6,)")

        self.control_limit = float(control_limit)
        self.integral_limit = float(integral_limit)

        # Integral state
        self.integral_error = 0.0

        # Last calculated values, useful for debugging
        self.last_error = 0.0
        self.last_control = 0.0

    def reset(self):
        """Reset the integral state before a new experiment."""

        self.integral_error = 0.0
        self.last_error = 0.0
        self.last_control = 0.0

    def get_state(self, data, model):
        """
        Extract the absolute-coordinate state from MuJoCo.

        MuJoCo hinge2 is relative to hinge1.
        The controller uses absolute angles.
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

        # Convert relative angle to absolute angle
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

    def compute_error(self, state):
        """
        Calculate weighted position and angle error,
        together with its time derivative.
        """

        error = state - self.target_state

        wx, w1, w2 = self.weights

        e = (
            wx * error[0]
            + w1 * error[2]
            + w2 * error[4]
        )

        de = (
            wx * error[1]
            + w1 * error[3]
            + w2 * error[5]
        )

        return float(e), float(de)

    def compute_control(self, state, dt):
        """
        Calculate PID control force with actuator saturation
        and conditional-integration anti-windup.

        Parameters
        ----------
        state : ndarray
            Current six-dimensional state.

        dt : float
            Controller sampling time (s).

        Returns
        -------
        u : float
            Saturated control force (N).
        """

        state = np.asarray(state, dtype=float)

        if state.shape != (6,):
            raise ValueError("state must have shape (6,)")

        if dt <= 0:
            raise ValueError("dt must be positive")

        # Calculate weighted error and error derivative
        e, de = self.compute_error(state)

        # Proportional and derivative terms
        p_term = self.kp * e
        d_term = self.kd * de

        # Candidate integral update
        candidate_integral = np.clip(
            self.integral_error + e * dt,
            -self.integral_limit,
            self.integral_limit
        )

        i_term_candidate = self.ki * candidate_integral

        # Calculate unsaturated control
        u_candidate = -(
            p_term + i_term_candidate + d_term
        )

        # Conditional integration anti-windup:
        # Only integrate when it does not drive the actuator
        # further into saturation.
        saturated_high = u_candidate > self.control_limit
        saturated_low = u_candidate < -self.control_limit

        if (
            not saturated_high and not saturated_low
        ) or (
            saturated_high and e < 0
        ) or (
            saturated_low and e > 0
        ):
            self.integral_error = candidate_integral

        # Recalculate control using accepted integral state
        i_term = self.ki * self.integral_error

        u = -(p_term + i_term + d_term)

        # Actuator saturation
        u = np.clip(
            u,
            -self.control_limit,
            self.control_limit
        )

        self.last_error = e
        self.last_control = float(u)

        return float(u)

    def control(self, data, model):
        """
        Read MuJoCo state and calculate PID control force.

        Returns
        -------
        u : float
            Saturated control force (N).

        state : ndarray
            Current six-dimensional state.
        """

        state = self.get_state(data, model)

        dt = model.opt.timestep

        u = self.compute_control(state, dt)

        return u, state