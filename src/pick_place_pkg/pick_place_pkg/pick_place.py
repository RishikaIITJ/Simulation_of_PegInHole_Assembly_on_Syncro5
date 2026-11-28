#!/usr/bin/env python3
import time
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from std_msgs.msg import Empty
from std_msgs.msg import Float64MultiArray
from control_msgs.action import FollowJointTrajectory
from trajectory_msgs.msg import JointTrajectoryPoint
from tf2_ros import Buffer, TransformListener

from pick_place_pkg.ik_solver import ik_poe, fk_poe, M

JOINT_NAMES = ["Joint_1", "Joint_2", "Joint_3", "Joint_4", "Joint_5", "Joint_6"]
HOME_THETA = np.zeros(6)

APPROACH_HEIGHT = 0.08
GRASP_HEIGHT_OFFSET = 0.005
PLACE_HEIGHT_OFFSET = 0.03

R_DOWN = M[0:3, 0:3]

GRIPPER_JOINTS = [
    'gripper_finger_joint', 'left_link_2_joint', 'left_link_3_joint', 'left_link_4_joint',
    'right_link_1_joint', 'right_link_2_joint', 'right_link_3_joint', 'right_link_4_joint'
]

MIMIC_MULT = [1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0, -1.0]

GRIPPER_OPEN = -1.1  
GRIPPER_CLOSED = 0.15

class IKPickAndPlace(Node):
    def __init__(self):
        super().__init__('ik_pick_and_place_node')

        self._client = ActionClient(
            self, FollowJointTrajectory,
            '/arm_controller/follow_joint_trajectory'
        )

        self.attach_pub = self.create_publisher(Empty, '/cylinder_attach', 10)
        self.detach_pub = self.create_publisher(Empty, '/cylinder_detach', 10)
        self.gripper_pub = self.create_publisher(Float64MultiArray, '/gripper_controller/commands', 10)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.current_theta = HOME_THETA.copy()

    def get_frame_position(self, frame_name, timeout=10.0):
        self.get_logger().info(f'Waiting for TF frame: {frame_name}')
        start = time.time()
        while time.time() - start < timeout:
            try:
                tf = self.tf_buffer.lookup_transform(
                    'base_link', frame_name, rclpy.time.Time()
                )
                p = tf.transform.translation
                return np.array([p.x, p.y, p.z])
            except Exception:
                rclpy.spin_once(self, timeout_sec=0.2)
        raise RuntimeError(f'Never received TF frame: {frame_name}')

    def solve_ik_multistart(self, position, label, attempts=6):
        
        TRG = np.eye(4)
        TRG[0:3, 0:3] = R_DOWN
        TRG[0:3, 3] = position

        TEG = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0.25],
            [0, 0, 0, 1]
        ])

        TGE=  np.linalg.inv(TEG)
  
        Td = TRG@TGE

        best_theta = None
        best_dist = None

        seeds = [self.current_theta.copy()]
        rng = np.random.default_rng(42)
        for _ in range(attempts - 1):
            seeds.append(rng.uniform(-np.pi, np.pi, 6))

        for seed in seeds:
            theta, converged = ik_poe(Td, seed.copy())
            if not converged:
                continue
            # wrap-aware distance from current pose, to avoid big unnecessary swings
            diff = (theta - self.current_theta + np.pi) % (2 * np.pi) - np.pi
            dist = np.linalg.norm(diff)
            if best_dist is None or dist < best_dist:
                best_dist = dist
                best_theta = theta

        if best_theta is None:
            self.get_logger().error(f'IK FAILED for {label} at {position} after {attempts} attempts.')
            return None

        self.get_logger().info(f'IK converged for {label}: {np.round(best_theta, 4)}')
        return best_theta

    def send_trajectory(self, theta, label, duration_sec=3.0):
        if not self._client.wait_for_server(timeout_sec=5.0):
            self.get_logger().error('Action server not available: /arm_controller/follow_joint_trajectory')
            return False

        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = JOINT_NAMES
        point = JointTrajectoryPoint()
        point.positions = theta.tolist()
        point.time_from_start.sec = int(duration_sec)
        point.time_from_start.nanosec = int((duration_sec % 1) * 1e9)
        goal.trajectory.points = [point]

        self.get_logger().info(f'Sending trajectory: {label}')
        future = self._client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, future)
        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().error(f'Goal rejected: {label}')
            return False

        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)
        self.current_theta = theta.copy()   # only update AFTER a real, executed move
        time.sleep(0.5)
        return True

    def move_to(self, position, label):
        theta = self.solve_ik_multistart(position, label)
        if theta is None:
            self.get_logger().error(f'Skipping "{label}" — no valid IK solution found.')
            return False
        return self.send_trajectory(theta, label)

    def move_to_joint(self, theta, label):
        self.send_trajectory(theta, label)

    def attach_cylinder(self):
        self.get_logger().info('Attaching cylinder to gripper')
        self.attach_pub.publish(Empty())
        time.sleep(0.5)

    def detach_cylinder(self):
        self.get_logger().info('Detaching cylinder from gripper')
        self.detach_pub.publish(Empty())
        time.sleep(0.5)
    def set_gripper(self, finger_value):
        msg = Float64MultiArray()
        msg.data = [finger_value * m for m in MIMIC_MULT]
        self.gripper_pub.publish(msg)
        time.sleep(1.0)

    def run_sequence(self):
        self.move_to_joint(HOME_THETA, 'home')

        cyl_pos = self.get_frame_position('perceived_cylinder')
        hole_pos = self.get_frame_position('perceived_hole')

        pre_grasp = cyl_pos + np.array([0, 0, APPROACH_HEIGHT])
        grasp = cyl_pos + np.array([0, 0, GRASP_HEIGHT_OFFSET])
        pre_place = hole_pos + np.array([0, 0, APPROACH_HEIGHT])
        place = hole_pos + np.array([0, 0, PLACE_HEIGHT_OFFSET])

        self.move_to(pre_grasp, 'pre-grasp (above cylinder)')
        self.move_to(grasp, 'grasp (at cylinder)')
        self.set_gripper(GRIPPER_CLOSED)
        self.attach_cylinder()
        self.move_to(pre_grasp, 'lift')
        self.move_to_joint(HOME_THETA, 'home')

        self.move_to(pre_place, 'pre-place (above hole)')
        self.move_to(place, 'place (insert into hole)')
        self.detach_cylinder()
        self.set_gripper(GRIPPER_OPEN)
        self.move_to(pre_place, 'retreat')
        self.move_to_joint(HOME_THETA, 'home')

        self.get_logger().info('Pick and place sequence complete.')


def main():
    rclpy.init()
    node = IKPickAndPlace()
    node.run_sequence()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
