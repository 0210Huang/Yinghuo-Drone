"""Full mission launch (requires explicit target_letter; flight_enabled defaults to false).

Run MAVROS separately first and verify telemetry before launching this file.
To enable real flight after ground checks, explicitly pass:
    debug_mode:=false flight_enabled:=true target_letter:=<A|B|C|D>
"""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share_dir = Path(get_package_share_directory('robot_vision'))
    default_params = str(share_dir / 'config' / 'mission_params.yaml')

    return LaunchDescription([
        DeclareLaunchArgument('params_file', default_value=default_params),
        DeclareLaunchArgument('target_letter', description='Target landing letter: A, B, C, or D'),
        DeclareLaunchArgument('camera_yaw_deg', default_value='0.0'),
        DeclareLaunchArgument('debug_mode', default_value='true'),
        DeclareLaunchArgument('flight_enabled', default_value='false'),
        DeclareLaunchArgument('publish_debug', default_value='false'),
        Node(
            package='robot_vision',
            executable='camera_node',
            name='camera_node',
            output='screen',
            parameters=[LaunchConfiguration('params_file')],
        ),
        Node(
            package='robot_vision',
            executable='line_node',
            name='line_node',
            output='screen',
            parameters=[
                LaunchConfiguration('params_file'),
                {'publish_debug': LaunchConfiguration('publish_debug')},
            ],
        ),
        Node(
            package='robot_vision',
            executable='landing_node',
            name='landing_node',
            output='screen',
            parameters=[
                LaunchConfiguration('params_file'),
                {'publish_debug': LaunchConfiguration('publish_debug')},
            ],
        ),
        Node(
            package='robot_vision',
            executable='mission_node',
            name='mission_node',
            output='screen',
            parameters=[
                LaunchConfiguration('params_file'),
                {
                    'target_letter': LaunchConfiguration('target_letter'),
                    'camera_yaw_deg': LaunchConfiguration('camera_yaw_deg'),
                    'debug_mode': LaunchConfiguration('debug_mode'),
                    'flight_enabled': LaunchConfiguration('flight_enabled'),
                },
            ],
        ),
    ])
