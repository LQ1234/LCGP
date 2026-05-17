"""
Move the real SO-101 arm to the zero position and visualize in MuJoCo.
"""

import time
import numpy as np
import mujoco
import mujoco.viewer
from lerobot.robots.so_follower.config_so_follower import SO101FollowerConfig
from lerobot.robots.so_follower.so_follower import SO101Follower

'''
lerobot-calibrate \
    --robot.type=so101_follower \
    --robot.port=/dev/tty.usbmodem5A7A0158161 \
    --robot.id=main_follower
'''

follower_cfg = SO101FollowerConfig(
    port="/dev/tty.usbmodem5A7A0158161",
    id="main_follower",
    use_degrees=True,
)

robot = SO101Follower(follower_cfg)
robot.connect(calibrate=True)

print("Connected. Current position:")
obs = robot.get_observation()
for k, v in obs.items():
    print(f"  {k}: {v:.1f}")

# Move to zero position gradually
zero_action = {
    "shoulder_pan.pos": -5.0,
    "shoulder_lift.pos": 0.0,
    "elbow_flex.pos": 3,
    "wrist_flex.pos": 0.0,
    "wrist_roll.pos": 0.0,
    "gripper.pos": 0.0,
}

print("\nMoving to zero position...")
robot.send_action(zero_action)
time.sleep(3)

print("At zero position:")
obs = robot.get_observation()
for k, v in obs.items():
    print(f"  {k}: {v:.1f}")

# Visualize in MuJoCo
print("\nOpening MuJoCo viewer at zero position...")
import os
m = mujoco.MjModel.from_xml_path(os.path.join(os.path.dirname(__file__), 'data', 'model', 'scene.xml'))
d = mujoco.MjData(m)

# Set zero config
d.qpos[:] = 0.0
d.qpos[5] = 0.0  # gripper
mujoco.mj_forward(m, d)

with mujoco.viewer.launch_passive(m, d) as viewer:
    print("MuJoCo viewer open. Close viewer window to release torque and exit.")
    while viewer.is_running():
        mujoco.mj_step(m, d)
        viewer.sync()
        time.sleep(0.02)

robot.disconnect()
print("Done.")
