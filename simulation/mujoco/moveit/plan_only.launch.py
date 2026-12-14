"""Run the orchard MoveIt 2 planner in its own ROS namespace."""

import sys
from pathlib import Path

from launch import LaunchDescription
from launch_ros.actions import Node

sys.path.insert(0, str(Path(__file__).resolve().parent))
from planning_model import ARM_ACCELERATION_LIMIT, ARM_JOINTS, GROUP, NAMESPACE, robot_descriptions


def generate_launch_description():
    urdf, srdf = robot_descriptions()
    ompl = {
        'planning_plugin': 'ompl_interface/OMPLPlanner',
        'request_adapters': (
            'default_planner_request_adapters/AddTimeOptimalParameterization '
            'default_planner_request_adapters/FixWorkspaceBounds'),
        'planner_configs': {'RRTConnect': {'type': 'geometric::RRTConnect', 'range': 0.0}},
        GROUP: {
            'planner_configs': ['RRTConnect'],
            'projection_evaluator': 'joints(joint1,joint2)',
            'longest_valid_segment_fraction': 0.001,
        },
    }
    parameters = {
        'robot_description': urdf,
        'robot_description_semantic': srdf,
        'robot_description_kinematics': {GROUP: {
            'kinematics_solver': 'kdl_kinematics_plugin/KDLKinematicsPlugin',
            'kinematics_solver_timeout': 0.1,
        }},
        'robot_description_planning': {'joint_limits': {
            name: {'has_acceleration_limits': True, 'max_acceleration': ARM_ACCELERATION_LIMIT} for name in ARM_JOINTS
        }},
        'planning_pipelines': ['ompl'],
        'default_planning_pipeline': 'ompl',
        'ompl': ompl,
        'allow_trajectory_execution': False,
        'moveit_manage_controllers': False,
        'disable_capabilities': (
            'move_group/MoveGroupExecuteService '
            'move_group/MoveGroupExecuteTrajectoryAction'),
    }
    return LaunchDescription([
        Node(package='moveit_ros_move_group', executable='move_group', namespace=NAMESPACE,
             name='move_group', output='screen', parameters=[parameters],
             remappings=[('/joint_states', 'joint_states')]),
    ])
