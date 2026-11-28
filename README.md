# Peg-in-Hole Assembly on Syncro 5 (ROS2 Simulation)

A ROS2 + Ignition Gazebo simulation of vision-guided peg-in-hole assembly with the 6-DOF Addverb Syncro 5 arm. The arm sees the peg and the hole with an RGB-D camera, plans with MoveIt2, picks up the peg, and inserts it into the hole.

Built on the Syncro 5 description and MoveIt files from: <<FILL: link to the original repo>>

## What this project does

1. **Perception** finds the peg and the hole from the RGB-D camera.
   - The table plane is fitted with RANSAC.
   - The peg is found as a 3D point cluster above the table plane (DBSCAN clustering).
   - The hole is found as a dark blob in the RGB image, and its 3D position is recovered by casting the blob's pixel centre onto the fitted plane.
   - Both are published as TF frames (`perceived_peg`, `perceived_hole`) in the `world` frame.
2. **Pick and place** reads those TFs, plans with MoveIt2 (via `pymoveit2`), picks the peg, moves above the hole, and inserts it.
3. **Gripper control** drives all 8 gripper joints through ros2_control, because Ignition Fortress does not support `<mimic>` joints.

## Repository structure

```
src/
  perception_pkg/        peg and hole detection (RANSAC + DBSCAN)
  pick_place_pkg/        pick-and-place and insertion logic
  syncro/                arm description and MoveIt2 config
  syncro_gripper/        arm + gripper config
  syncro_gripper_ft/     arm + gripper + force-torque sensor + camera config
```
<<FILL: fix this list to match your actual folders>>

## Requirements

- Ubuntu 22.04
- ROS2 Humble
- Ignition Gazebo Fortress
- MoveIt2
- ros2_control and ros2_controllers
- `pymoveit2`
- Python packages: `numpy` <<FILL: add open3d / scikit-learn / opencv, whichever perception_pkg imports>>

## Installation

1. Install the ROS packages:
   ```bash
   sudo apt update
   sudo apt install ros-humble-moveit ros-humble-ros2-control ros-humble-ros2-controllers \
                    ros-humble-ros-gz ros-humble-ign-ros2-control
   ```
2. Create a workspace and clone this repo:
   ```bash
   mkdir -p ~/cobot_ros2_ws
   cd ~/cobot_ros2_ws
   git clone https://github.com/RishikaIITJ/Simulation_of_PegInHole_Assembly_on_Syncro5.git .
   ```
3. Install `pymoveit2` into `src/` if it is not already there:
   ```bash
   cd src
   git clone https://github.com/AndrejOrsula/pymoveit2.git
   cd ..
   ```
4. Install the remaining dependencies:
   ```bash
   rosdep install --from-paths src --ignore-src -r -y
   ```
5. Build:
   ```bash
   colcon build --symlink-install
   source install/setup.bash
   ```

## How to run

Open each of these in a separate terminal. In every terminal, run `source ~/cobot_ros2_ws/install/setup.bash` first.

1. **Start the simulation** (Gazebo, arm, gripper, camera, controllers):
   ```bash
   ros2 launch <<FILL: package>> <<FILL: simulation launch file>>
   ```
2. **Start MoveIt2:**
   ```bash
   ros2 launch <<FILL: package>> <<FILL: moveit launch file>>
   ```
3. **Start perception:**
   ```bash
   ros2 run perception_pkg <<FILL: perception node>>
   ```
   Check that `perceived_peg` and `perceived_hole` show up:
   ```bash
   ros2 run tf2_ros tf2_echo world perceived_peg
   ```
4. **Start pick and place:**
   ```bash
   ros2 run pick_place_pkg <<FILL: pick-and-place node>>
   ```

## Perception parameters

| Parameter | Value | Meaning |
|---|---|---|
| `stride` | 2 | Use every 2nd point of the cloud |
| `dbscan_eps` | 0.015 | Cluster distance in metres |
| `min_cluster_size` | 8 | Smallest cluster counted as an object |

## Troubleshooting

- **`NO_IK_SOLUTION`:** the target may be outside the arm's reachable workspace, or the perceived position is off. Compare the ground-truth object TF with `perceived_peg` to tell which one it is.
- **`STATUS_ABORTED` from MoveIt:** make sure every node uses `use_sim_time:=true`.
- **TF "frame does not exist" warnings right at startup:** harmless; they stop once the buffer fills.
- **Planning hangs:** `pick_place_pkg` runs a `MultiThreadedExecutor` spin thread so that `wait_until_executed()` doesn't deadlock. Don't remove it.

## Changes made to the original Syncro 5 files

- Camera mounted on the force-torque sensor link with `rpy="0 -1.5708 0"` so the camera's +X axis points along the gripper reach direction.
- All 8 gripper joints added to ros2_control, with a joint group position controller (replacing `<mimic>`).
- SRDF collision pairs disabled for `FT_sensor`/`camera_link` and `camera_link`/`gripper_base_link`.

## Author

Rishika, B.Tech Mechanical Engineering, IIT Jodhpur
GitHub: [RishikaIITJ](https://github.com/RishikaIITJ)
