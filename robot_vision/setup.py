from glob import glob
import os
from setuptools import find_packages, setup

package_name = 'robot_vision'

setup(
    name=package_name,
    version='1.0.0',
    packages=find_packages(exclude=['tests']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
        (os.path.join('share', package_name, 'models', 'abcd_svm'), glob('models/abcd_svm/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Firefly Drone Team',
    maintainer_email='student@example.com',
    description='Firefly drone line following and SVM target letter landing package (ROS 2 Jazzy + MAVROS).',
    license='MIT',
    tests_require=['unittest'],
    entry_points={
        'console_scripts': [
            'camera_node = robot_vision.camera_node:main',
            'line_node = robot_vision.line_node:main',
            'landing_node = robot_vision.landing_node:main',
            'mission_node = robot_vision.mission_node:main',
            'offline_debug = robot_vision.offline_debug:main',
        ],
    },
)
