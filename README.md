# Peg-in-Hole Assembly on Syncro 5 (Gazebo)

A ROS2 + Ignition Gazebo simulation of vision-guided peg-in-hole assembly with the 6-DOF Addverb Syncro 5 arm. The arm sees the peg and the hole with an RGB-D camera, picks up the peg, and inserts it into the hole.

## What this project does

1. **Perception** finds the peg and the hole from the RGB-D camera.
2. **Pick and place**  picks the peg, moves above the hole, and inserts it.


## Requirements

- Ubuntu 22.04
- ROS2 Humble

- ros2_control and ros2_controllers
- `pymoveit2`
- Python packages: `numpy` <<FILL: add open3d / scikit-learn / opencv, whichever perception_pkg imports>>

## Installation

1.  Create a workspace and clone this repo:
   ```bash
   mkdir -p ~/cobot_ros2_ws
   cd ~/cobot_ros2_ws
   git clone https://github.com/RishikaIITJ/Simulation_of_PegInHole_Assembly_on_Syncro5.git .
   ```
2. Install the remaining dependencies:
   ```bash
   rosdep install --from-paths src --ignore-src -r -y
   ```
3. Build:
   ```bash
   colcon build --symlink-install
   source install/setup.bash
   ```

## How to run

Open each of these in a separate terminal.

1. **Launch Gazebo**:
   ```bash
   cd cobot_ros2_ws
   ros2 launch sim_gazebo addverb_gazebo_launch.py 
   ```
3. **Start perception:**
   ```bash
   cd cobot_ros2_ws
   ros2 run perception_pkg perception_node
   ```
   
4. **Start pick and place:**
   ```bash
   cd cobot_ros2_ws
   ros2 run pick_place_pkg pick_and_place_node
   ```

## Changes made to the original Syncro 5 files

- Camera mounted on the force-torque sensor link.
- All 8 gripper joints added to ros2_control, with a joint group position controller (replacing `<mimic>`).
- SRDF collision pairs disabled for `FT_sensor`/`camera_link` and `camera_link`/`gripper_base_link`.

