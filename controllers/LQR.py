import numpy as np
import control as ct
import os
import mujoco

class LQRController:

    def __init__(self, model_path=None):

        # 加载线性化模型
        if model_path is None:
            base_dir = os.path.dirname(
                os.path.dirname(os.path.abspath(__file__))
            )

            model_path = os.path.join(
                base_dir,
                "models",
                "linear",
                "linear_model.npz"
            )

        model = np.load(model_path)

        self.A = model["A"]
        self.B = model["B"]

        # LQR 权重矩阵
        Q = np.diag([
            10,    # cart position
            1,     # cart velocity
            100,   # theta1
            1,     # theta1 velocity
            100,   # theta2
            1      # theta2 velocity
        ])

        R = np.array([[1.0]])

        # LQR 求解
        self.K, self.S, self.E = ct.lqr(
            self.A,
            self.B,
            Q,
            R
        )

        print("========== LQR Controller ==========")
        print("Feedback gain K:")
        print(self.K)

        print("\nClosed-loop eigenvalues:")
        print(self.E)

        print("\nControl limit: +/- 10 N")

        self.control_limit = 10.0

    def get_state(self, data, model):
        """
        从 MuJoCo 中读取双倒立摆状态。

        状态顺序：
        [x, dx, theta1, dtheta1, theta2, dtheta2]
        """

        cart_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, "cart_slide"
        )

        hinge1_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, "hinge1"
        )

        hinge2_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, "hinge2"
        )

        x = data.qpos[model.jnt_qposadr[cart_id]]
        dx = data.qvel[model.jnt_dofadr[cart_id]]

        theta1 = data.qpos[model.jnt_qposadr[hinge1_id]]
        dtheta1 = data.qvel[model.jnt_dofadr[hinge1_id]]

        theta2 = data.qpos[model.jnt_qposadr[hinge2_id]]
        dtheta2 = data.qvel[model.jnt_dofadr[hinge2_id]]

        return np.array([
            x, dx,
            theta1, dtheta1,
            theta2, dtheta2
        ], dtype=np.float64)
    def compute_control(self, state, target_state=None):

        if target_state is None:
            target_state = np.zeros(6)

        error = state - target_state

        u = -self.K @ error

        u = np.clip(
            u,
            -self.control_limit,
            self.control_limit
        )

        return float(u[0])
        

if __name__ == "__main__":

    controller = LQRController()

    print("\nLQR controller initialized successfully.")