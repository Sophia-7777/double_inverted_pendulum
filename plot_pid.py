import numpy as np
import matplotlib.pyplot as plt

data = np.load("pid_results.npz")

t = data["time"]
x = data["x"]
theta1 = data["theta1"]
theta2 = data["theta2"]
u = data["u"]

# Cart position
plt.figure()
plt.plot(t, x)
plt.xlabel("Time (s)")
plt.ylabel("Position (m)")
plt.title("Cart Position Response")
plt.grid()
plt.show()

# Pendulum angles
plt.figure()
plt.plot(t, theta1, label="Theta 1")
plt.plot(t, theta2, label="Theta 2")
plt.xlabel("Time (s)")
plt.ylabel("Angle (rad)")
plt.title("Pendulum Angle Response")
plt.legend()
plt.grid()
plt.show()

# Control input
plt.figure()
plt.plot(t, u)
plt.xlabel("Time (s)")
plt.ylabel("Control Force (N)")
plt.title("Control Input")
plt.grid()
plt.show()