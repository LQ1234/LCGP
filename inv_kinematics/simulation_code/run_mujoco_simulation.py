"""
Basic MuJoCo simulation test for the SO-101 arm.

Moves from a starting pose to zero and back, following Assignment 4.
"""

import time
import mujoco
import mujoco.viewer
from so101_mujoco_utils import (
    set_initial_pose, send_position_command, move_to_pose, hold_position
)

m = mujoco.MjModel.from_xml_path('../model/scene.xml')
d = mujoco.MjData(m)

starting_position = {
    'shoulder_pan': -45.0,
    'shoulder_lift': 45.0,
    'elbow_flex': -45.0,
    'wrist_flex': 90.0,
    'wrist_roll': 0.0,
    'gripper': 50
}

zero_position = {
    'shoulder_pan': 0.0,
    'shoulder_lift': 0.0,
    'elbow_flex': 0.0,
    'wrist_flex': 0.0,
    'wrist_roll': 0.0,
    'gripper': 0
}

set_initial_pose(d, starting_position)

with mujoco.viewer.launch_passive(m, d) as viewer:
    # Hold starting position briefly
    hold_position(m, d, viewer, starting_position, 1.0)

    # Move to zero position over 2.0 seconds
    move_to_pose(m, d, viewer, zero_position, 2.0)

    # Hold zero position for 2.0 seconds
    hold_position(m, d, viewer, zero_position, 2.0)

    # Return to starting position over 2.0 seconds
    move_to_pose(m, d, viewer, starting_position, 2.0)

    # Hold final position
    hold_position(m, d, viewer, starting_position, 2.0)

    print("Simulation complete!")
