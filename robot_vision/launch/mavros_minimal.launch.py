"""Launch installed MAVROS with the M20261211-07 complete AGL plugin list.

Keep this file beside mavros_minimal_plugins.yaml. No package build is needed.
The installed node.launch namespace default and px4_config.yaml are retained.
The mission node requests ALTITUDE at 20 Hz after connection; no CLI rate call.
"""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import AnyLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    mavros_share = Path(get_package_share_directory('mavros'))
    plugin_list = Path(__file__).resolve().with_name('mavros_minimal_plugins.yaml')
    if not plugin_list.is_file():
        raise FileNotFoundError(f'Keep the plugin YAML beside this launcher: {plugin_list}')

    return LaunchDescription([
        DeclareLaunchArgument(
            'fcu_url', default_value='serial:///dev/ttyUSB0:921600'),
        DeclareLaunchArgument('gcs_url', default_value=''),
        DeclareLaunchArgument('tgt_system', default_value='1'),
        DeclareLaunchArgument('tgt_component', default_value='1'),
        IncludeLaunchDescription(
            AnyLaunchDescriptionSource(str(mavros_share / 'launch' / 'node.launch')),
            launch_arguments={
                'fcu_url': LaunchConfiguration('fcu_url'),
                'gcs_url': LaunchConfiguration('gcs_url'),
                'tgt_system': LaunchConfiguration('tgt_system'),
                'tgt_component': LaunchConfiguration('tgt_component'),
                'fcu_protocol': 'v2.0',
                'pluginlists_yaml': str(plugin_list),
                'config_yaml': str(mavros_share / 'launch' / 'px4_config.yaml'),
            }.items(),
        ),
    ])
