"""
Hardware configuration for the SO-101 arms.

NOTE: Do not run this code without hardware connected.
The arms are already calibrated with these configs.
"""

from lerobot.common.robot_devices.robots.configs import SO101FollowerConfig, SO101LeaderConfig

follower_cfg = SO101FollowerConfig(
    port="/dev/tty.usbmodem5A7A0158161",
    id="main_follower",
    use_degrees=False,
)

leader_cfg = SO101LeaderConfig(
    port="/dev/tty.usbmodem5A7A0158891",
    id="main_leader",
    use_degrees=False,
)
