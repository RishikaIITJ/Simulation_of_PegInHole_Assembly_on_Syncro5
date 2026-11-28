import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.actions import RegisterEventHandler, TimerAction
from launch_ros.actions import Node
import xacro


def generate_launch_description():

    pkg_description = get_package_share_directory('addverb_cobot_description')
    pkg_ros_gz_sim = get_package_share_directory('ros_gz_sim')

    xacro_file = os.path.join(pkg_description, 'urdf', 'syncro.urdf.xacro')
    robot_description_config = xacro.process_file(
	    xacro_file,
	    mappings={
		'gazebo_collision': 'true'
	    }
	)
    robot_description = {'robot_description': robot_description_config.toxml()}

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_ros_gz_sim, 'launch', 'gz_sim.launch.py')
        ),
        launch_arguments={'gz_args': 'empty.sdf'}.items()
    )

    robot_state_publisher_node = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        output='screen',
        parameters=[robot_description]
    )

    spawn_entity = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=['-topic', 'robot_description', '-name', 'syncro_arm'],
        output='screen'
    )

    joint_state_broadcaster_spawner = Node(
	package='controller_manager',
	executable='spawner',
	arguments=['joint_state_broadcaster'],
	output='screen'
    )

    arm_controller_spawner = Node(
        package='controller_manager',
	executable='spawner',
	arguments=['arm_controller'],
	output='screen'
   )

    gripper_controller_spawner = Node(
        package='controller_manager',
        executable='spawner',
        arguments=['gripper_controller'],
        output='screen'
   )

    camera_bridge = Node(
	package='ros_gz_bridge',
	executable='parameter_bridge',
	arguments=[
		'/world/empty/model/syncro_arm/link/Link_6/sensor/rgbd_camera/image@sensor_msgs/msg/Image[ignition.msgs.Image',
		'/world/empty/model/syncro_arm/link/Link_6/sensor/rgbd_camera/depth_image@sensor_msgs/msg/Image[ignition.msgs.Image',
		'/world/empty/model/syncro_arm/link/Link_6/sensor/rgbd_camera/camera_info@sensor_msgs/msg/CameraInfo[ignition.msgs.CameraInfo',
		'/world/empty/model/syncro_arm/link/Link_6/sensor/rgbd_camera/points@sensor_msgs/msg/PointCloud2[ignition.msgs.PointCloudPacked',
	    ],
       output='screen'
   )

   
    delayed_controllers = RegisterEventHandler(
        event_handler=OnProcessExit(
            target_action=spawn_entity,
            on_exit=[
              TimerAction(
              period = 3.0,
              actions = [
                    joint_state_broadcaster_spawner,
                    arm_controller_spawner,
                    gripper_controller_spawner]
                    )
                    ]
        )
    )

    return LaunchDescription([
	    gazebo,
	    robot_state_publisher_node,
	    spawn_entity,
	    delayed_controllers,
	    camera_bridge,
	
  ])
