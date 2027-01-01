# Diagnostic 2-panel plotter rendering the 24-hour inner-loop PI baseline response from logs/pi_baseline.csv.

import pandas as pd  # Loads the 24-hour PI baseline CSV trajectory into a DataFrame.
import matplotlib.pyplot as plt  # Renders and saves the 300 DPI two-panel temperature and modulation figure.

df = pd.read_csv("logs/pi_baseline.csv")  # Reads baseline PI simulation trajectory without modifying the CSV.

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 5), sharex=True)  # Builds stacked temperature and drive axes.

# Top panel: zone air temperature tracking against the constant 21.0 C setpoint.
ax1.plot(df["hour"], df["temp_c"], label="Room Temp (°C)", linewidth=2)
ax1.plot(df["hour"], df["setpoint_c"], "--", label="Setpoint (21.0 °C)", color="tab:red")
ax1.set_ylabel("Temperature (°C)")
ax1.set_title("24-Hour Custom Discrete PI Closed-Loop Response")
ax1.legend()
ax1.grid(True, alpha=0.3)

# Bottom panel: step-held heat pump compressor modulation signal u in [0, 1].
ax2.step(df["hour"], df["u_hp"], where="post", label="Heat Pump Signal u", color="tab:orange", linewidth=2)
ax2.set_xlabel("Simulation Time (Hours)")
ax2.set_ylabel("Modulation u [0–1]")
ax2.set_ylim(-0.05, 1.1)
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("logs/pi_trajectory.png", dpi=300)  # Exports high-resolution diagnostic PNG.
print("Saved logs/pi_trajectory.png")
