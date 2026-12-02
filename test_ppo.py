import time
import numpy as np
import mujoco
import mujoco.viewer
import cv2
from stable_baselines3 import PPO
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

# =========================
# 1. 加载 MuJoCo 模型和 PPO
# =========================
XML_PATH = "mujoco/double_inverted_pendulum_2.xml"
PPO_PATH = "ppo/ppo_double_pendulum_2.zip"

model = mujoco.MjModel.from_xml_path(XML_PATH)
data = mujoco.MjData(model)

# =========================
# Video recording
# =========================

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

camera.distance = 4
camera.azimuth = 90
camera.elevation = -15
camera.lookat[:] = [0, 0, 0.5]

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

video = cv2.VideoWriter(
    "ppo_simulation.mp4",
    fourcc,
    fps,
    (width, height)
)

if not video.isOpened():
    raise RuntimeError("Failed to create video writer")

dt = model.opt.timestep

# 与训练环境保持一致
control_limit = 10.0
simulation_time = 10.0
max_steps = int(simulation_time / dt)

agent = PPO.load(PPO_PATH, device="cpu")


# =========================
# 2. 设置初始状态
# =========================
# 状态顺序：
# [x, x_dot, theta1, theta1_dot, theta2, theta2_dot]

z0 = np.array([
    0.2, 0.0,
    0.1, 0.0,
    0.1, 0.0
], dtype=np.float64)


# 小车位置
data.qpos[0] = z0[0]

# 第一摆角度
data.qpos[1] = z0[2]

# 第二摆相对角度
data.qpos[2] = z0[4] - z0[2]

# 小车速度
data.qvel[0] = z0[1]

# 第一摆角速度
data.qvel[1] = z0[3]

# 第二摆相对角速度
data.qvel[2] = z0[5] - z0[3]

mujoco.mj_forward(model, data)


# =========================
# 3. 状态读取函数
# =========================
def get_state(data):

    x = data.qpos[0]
    x_dot = data.qvel[0]

    theta1 = data.qpos[1]
    theta1_dot = data.qvel[1]

    # 第二摆绝对角度和角速度
    theta2 = data.qpos[1] + data.qpos[2]
    theta2_dot = data.qvel[1] + data.qvel[2]

    return np.array([
        x,
        x_dot,
        theta1,
        theta1_dot,
        theta2,
        theta2_dot
    ], dtype=np.float32)


# =========================
# 4. PPO 控制仿真
# =========================
history = []

print("Starting PPO simulation...")
print(f"Initial state: {z0}")

terminated = False
truncated = False

with mujoco.viewer.launch_passive(model, data) as viewer:

    for step in range(max_steps):

        # 获取当前状态
        state = get_state(data)

        # 注意：
        # 训练环境没有进行观测归一化
        # 因此测试时直接使用原始状态
        obs = state

        # PPO 离散动作预测
        action, _ = agent.predict(
            obs,
            deterministic=True
        )

        action = int(np.asarray(action).item())

        # 与训练环境保持一致
        if action == 0:
            u = -10.0
        elif action == 1:
            u = 10.0
        else:
            raise ValueError(f"Invalid action: {action}")

        # 输入控制力
        data.ctrl[0] = u

        # MuJoCo 物理仿真
        mujoco.mj_step(model, data)

        # =========================
        # Record video frame
        # =========================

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

        # 读取更新后的状态
        next_state = get_state(data)

        x, dx, theta1, dtheta1, theta2, dtheta2 = next_state

        # 与训练环境保持一致的终止条件
        terminated = bool(
            abs(x) > 2.4
            or abs(theta1) > np.deg2rad(12)
            or abs(theta2) > np.deg2rad(12)
        )

        truncated = bool(
            step + 1 >= max_steps
        )

        # 保存数据
        history.append([
            data.time,
            x,
            theta1,
            theta2,
            dx,
            dtheta1,
            dtheta2,
            u,
            action
        ])

        # 每 100 个物理步打印一次状态
        if step % 100 == 0:
            print(
                f"t={data.time:.3f}s | "
                f"x={x:.4f} | "
                f"theta1={theta1:.4f} | "
                f"theta2={theta2:.4f} | "
                f"action={action} | "
                f"force={u:.1f}N"
            )

        # 每 10 个物理步刷新一次 Viewer
        if step % 10 == 0:
            viewer.sync()
            time.sleep(10 * dt)

        # 终止条件
        if terminated:
            print(
                f"Episode terminated at t={data.time:.3f}s"
            )
            break

        if truncated:
            print("Episode reached maximum simulation time.")
            break

        if not viewer.is_running():
            break

video.release()
renderer.close()

print("Video saved: ppo_simulation.mp4")
print("Simulation finished.")


# =========================
# 5. 保存仿真数据
# =========================
history = np.asarray(history, dtype=np.float64)

if len(history) > 0:

    np.savez(
        "ppo_test_results.npz",
        time=history[:, 0],
        x=history[:, 1],
        theta1=history[:, 2],
        theta2=history[:, 3],
        x_dot=history[:, 4],
        theta1_dot=history[:, 5],
        theta2_dot=history[:, 6],
        control=history[:, 7],
        action=history[:, 8]
    )

    print("Results saved to ppo_test_results.npz")

    print(f"Final cart position: {history[-1, 1]:.4f} m")
    print(f"Final theta1: {history[-1, 2]:.4f} rad")
    print(f"Final theta2: {history[-1, 3]:.4f} rad")

    print(
        f"Maximum control force: "
        f"{np.max(np.abs(history[:, 7])):.4f} N"
    )

    print(f"Simulation duration: {history[-1, 0]:.4f} s")

else:
    print("No simulation data recorded.")

# =========================
# 6. Calculate Angle RMSE
# =========================

if len(history) > 0:

    time_data = history[:, 0]

    theta1_data = history[:, 2]
    theta2_data = history[:, 3]

    N = len(theta1_data)

    # Individual Angle RMSE
    rmse_theta1 = np.sqrt(
        np.mean(theta1_data ** 2)
    )

    rmse_theta2 = np.sqrt(
        np.mean(theta2_data ** 2)
    )

    # Combined Angle RMSE
    angle_rmse = np.sqrt(
        np.sum(theta1_data ** 2 + theta2_data ** 2)
        / (2 * N)
    )

    print("\n========== PPO Angle RMSE Results ==========")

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
        # =========================
    # 7. Plot Angle Response
    # =========================

    theta1_deg = np.degrees(theta1_data)
    theta2_deg = np.degrees(theta2_data)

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
        f"PPO Pendulum Angles\n"
        f"Combined RMSE = {np.degrees(angle_rmse):.4f} deg"
    )

    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        "ppo_angle_response.png",
        dpi=300
    )

    plt.close()

    print("Angle response plot saved: ppo_angle_response.png")
