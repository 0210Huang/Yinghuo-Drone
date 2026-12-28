"""Ground vision & mission debug launch (ZERO PX4/MAVROS flight commands).

Starts camera_node, line_node, landing_node, and mission_node in strict
debug_mode=True, flight_enabled=False. Requires explicit target_letter (A/B/C/D).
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
        DeclareLaunchArgument('device', default_value='/dev/video1'),
        DeclareLaunchArgument('pixel_format', default_value='YUYV'),
        Node(
            package='robot_vision',
            executable='camera_node',
            name='camera_node',
            output='screen',
            parameters=[
                LaunchConfiguration('params_file'),
                {
                    'device': LaunchConfiguration('device'),
                    'pixel_format': LaunchConfiguration('pixel_format'),
                },
            ],
        ),
        Node(
            package='robot_vision',
            executable='line_node',
            name='line_node',
            output='screen',
            parameters=[LaunchConfiguration('params_file'), {'publish_debug': True}],
        ),
        Node(
            package='robot_vision',
            executable='landing_node',
            name='landing_node',
            output='screen',
            parameters=[LaunchConfiguration('params_file'), {'publish_debug': True}],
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
                    'debug_mode': True,
                    'flight_enabled': False,
                },
            ],
        ),
    ])
