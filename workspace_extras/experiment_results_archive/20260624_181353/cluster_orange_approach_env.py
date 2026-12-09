#!/usr/bin/env python3
"""
cluster_orange_approach_env.py

MDP version of OrangeApproachEnv.

WHAT CHANGED vs orange_approach_env.py, and WHY
-----------------------------------------------
1. One episode = one CLUSTER of N oranges (not a single orange).
   -> spawns a small cluster; the agent must clear it.

2. SUCCESS IS NO LONGER TERMINAL.  (this is the single lever)
   On a successful pick we remove that orange, LEAVE THE ARM WHERE IT
   ENDED, advance to the next orange, and CONTINUE the same episode.
   -> the pose chosen for orange i sets the arm config from which
      orange i+1 must be reached, so choices now have in-episode
      downstream consequences. That is what makes this a genuine MDP
      rather than a (contextual) bandit, and what justifies a value-
      based RL method (Double DQN) over a one-shot classifier.

3. Hard-reset-to-home happens ONCE PER EPISODE (cluster start) only.
   Within an episode the arm carries over between picks naturally,
   because step() never resets it.

4. IK is now SEEDED from the current joint state via /compute_ik, and
   the goal is sent in JOINT space (nearest solution) instead of as a
   raw Cartesian pose. This removes 360-degree base spins, keeps
   motions short/deterministic, and stops IK noise from corrupting the
   carried-over joint observation. (See note on collision scoring below.)

5. Next-target selection is NEAREST-BY-DISTANCE from the current tool0
   position (via TF), not spawn order. This is what makes "the pose I
   chose for orange i" actually determine which orange is easiest to
   reach next.

6. Reward is FLAT (+10 per pick, no step-count decay) and kept flat
   DELIBERATELY. The headline experiment is a gamma-sweep
   (gamma = 0, 0.5, 0.9, 0.99, 1.0): with gamma < 1, a +10 collected
   sooner is worth more than the same +10 collected later, so the
   discount factor alone already creates pressure to clear the cluster
   efficiently -- with no hand-tuned shaping term. Adding a per-step
   penalty would inject a SECOND, gamma-independent pressure toward
   speed, contaminating the sweep: you'd no longer be able to attribute
   any efficiency gain purely to foresight. At gamma = 1 the agent is
   genuinely indifferent between a fast and a slow clear (both net the
   same total reward) -- that is the correct, predicted behaviour at
   that corner, not a bug, and it's included in the sweep deliberately
   as the "indifferent to speed" reference point.

The observation shape (15) and action space (13) are UNCHANGED, so the
existing MaskedDQN / training / masking code works without modification.
The 3 "orange" dims now hold the CURRENT TARGET orange.

Launch order:
  T1: ros2 launch orange_rl ur5e_gazebo.launch.py
  T2: ros2 launch ur_moveit_config ur_moveit.launch.py ur_type:=ur5e use_sim_time:=true
  T3: python3 train_*.py   (pointing at this env)
"""

import gymnasium as gym
import numpy as np
import rclpy
from sensor_msgs.msg import JointState
from gazebo_msgs.srv import SpawnEntity, DeleteEntity
from moveit_msgs.action import MoveGroup
from moveit_msgs.srv import GetPositionIK
from moveit_msgs.msg import (
    Constraints, JointConstraint, PlanningScene, CollisionObject,
    AttachedCollisionObject, PositionIKRequest, RobotState
)
from geometry_msgs.msg import PoseStamped, Pose
from shape_msgs.msg import SolidPrimitive
from rclpy.action import ActionClient
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from builtin_interfaces.msg import Duration
from tf2_ros import Buffer, TransformListener

import time


class ClusterOrangeApproachEnv(gym.Env):

    JOINT_NAMES = [
        "shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
        "wrist_1_joint", "wrist_2_joint", "wrist_3_joint",
    ]

    def __init__(self, n_oranges=4, cluster_radius=0.18):
        super().__init__()

        # ── Cluster config ───────────────────────────────────────
        self.N_ORANGES = n_oranges          # oranges per episode (cluster)
        self.CLUSTER_RADIUS = cluster_radius  # spread of oranges around centre (m)

        # ── Action space (unchanged) ─────────────────────────────
        self.N_POSES = 12
        self.action_space = gym.spaces.Discrete(self.N_POSES + 1)  # +1 skip

        # ── Observation space (unchanged shape) ──────────────────
        # 3 (CURRENT TARGET xyz) + 6 (joint angles) + 6 (collision flags)
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(15,), dtype=np.float32
        )

        # ── Cluster state ────────────────────────────────────────
        self.oranges = []          # list of dicts: {name, pos, picked}
        self.target_idx = None     # index of current target in self.oranges
        self.orange_position = None  # current target xyz (kept for compatibility
                                     # with _get_candidate_pose / action_masks)

        self.step_count = 0
        self.max_steps = 60
        self._consecutive_failures = 0
        self._has_initialized = False
        
         # IK-aware masking cache + timing instrumentation
        self._cached_ik_mask = np.ones(self.N_POSES, dtype=bool)
        self._mask_config = None   # joint config the cached mask was computed from
        self._ik_mask_timings = []   # seconds spent per masking sweep
        self._episode_masking_overhead = 0.0

        # ── ROS2 ─────────────────────────────────────────────────
        if not rclpy.ok():
            rclpy.init()
        self._node = rclpy.create_node('cluster_orange_approach_env')

        self._joint_positions = np.zeros(6, dtype=np.float32)
        self._joint_sub = self._node.create_subscription(
            JointState, '/joint_states', self._joint_callback, 10)

        self._move_client = ActionClient(self._node, MoveGroup, '/move_action')
        self._scene_pub = self._node.create_publisher(PlanningScene, '/planning_scene', 10)
        self._spawn_client = self._node.create_client(SpawnEntity, '/spawn_entity')
        self._delete_client = self._node.create_client(DeleteEntity, '/delete_entity')
        self._ik_client = self._node.create_client(GetPositionIK, '/compute_ik')
        self._joint_traj_pub = self._node.create_publisher(
            JointTrajectory, '/joint_trajectory_controller/joint_trajectory', 10)

        # ── TF (used for nearest-orange selection) ───────────────
        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self._node)

        self._node.get_logger().info('Waiting for MoveIt2...')
        self._move_client.wait_for_server()
        self._node.get_logger().info('MoveIt2 connected. ClusterOrangeApproachEnv ready')

    # ── ROS plumbing ─────────────────────────────────────────────
    def _joint_callback(self, msg):
        for i, name in enumerate(self.JOINT_NAMES):
            if name in msg.name:
                self._joint_positions[i] = msg.position[msg.name.index(name)]

    def _spin_once(self):
        rclpy.spin_once(self._node, timeout_sec=0.1)

    def _get_joint_angles(self):
        return self._joint_positions.copy()

    def _get_tool0_position(self):
        """Current tool0 xyz in base_link frame, via TF. Falls back to
        the active target's own position (or a workspace-centre guess)
        if TF isn't ready yet, e.g. on the very first call before any
        transform has been published."""
        try:
            t = self._tf_buffer.lookup_transform(
                'base_link', 'tool0', rclpy.time.Time())
            return np.array([
                t.transform.translation.x,
                t.transform.translation.y,
                t.transform.translation.z,
            ], dtype=np.float32)
        except Exception:
            if self.orange_position is not None:
                return self.orange_position
            return np.array([0.5, 0.0, 0.5], dtype=np.float32)

    # ── Episode lifecycle ────────────────────────────────────────
    def reset(self, seed=None, options=None):
        """Start a new episode = a new cluster."""
        super().reset(seed=seed)
        self.step_count = 0
        self._consecutive_failures = 0
        self._episode_masking_overhead = 0.0

        self._delete_cluster()              # clear any previous cluster

        # Home at every cluster start. The sequential dependency we care
        # about is WITHIN a cluster, between picks -- not across clusters.
        # Resetting per cluster keeps episodes i.i.d.
        self._hard_reset_to_home()
        self._has_initialized = True

        self._spawn_cluster()
        self._select_next_target()          # sets self.target_idx / orange_position
        self._update_planning_scene()
        time.sleep(1.0)                     # let Gazebo settle
        self._spin_once()
        return self._get_observation(), {}

    def step(self, action):
        """
        action 0-11: approach pose for the CURRENT target orange
        action 12:   skip the current target
        """
        self.step_count += 1
        truncated = self.step_count >= self.max_steps

        # ── Skip current orange ──────────────────────────────────
        if action == self.N_POSES:
            reward = -0.5
            self._consecutive_failures = 0
            if self.target_idx is not None:
                self.oranges[self.target_idx]["resolved"] = True
            self._advance_after_resolved()
            terminated = self._cluster_cleared()
            self._spin_once()
            return self._get_observation(), reward, terminated, truncated, {"skipped": True}

        target_pose = self._get_candidate_pose(action)

        # ── Pre-motion feasibility (own cheap check) ─────────────
        if not self._is_pose_feasible(target_pose):
            reward = -1.0
            self._consecutive_failures += 1
            terminated = False
            if self._consecutive_failures >= 4:
                # stuck on this orange — give up on it, move on
                if self.target_idx is not None:
                    self.oranges[self.target_idx]["resolved"] = True
                self._advance_after_resolved()
                self._consecutive_failures = 0
                terminated = self._cluster_cleared()
            self._spin_once()
            return self._get_observation(), reward, terminated, truncated, {}

        # ── Execute (seeded-IK joint goal) ───────────────────────
        success, collision = self._execute_approach(target_pose)

        if collision:
            # Unrecoverable safety failure -> end the episode.
            reward = -10.0
            terminated = True
            self._spin_once()
            return self._get_observation(), reward, terminated, truncated, {}

        if success:
            # KEY CHANGE: do NOT terminate. Remove orange, keep arm pose,
            # advance to the next target, continue the episode.
            reward = 10.0
            self._consecutive_failures = 0
            self._remove_current_orange()            # delete from Gazebo + scene
            self._advance_after_resolved()
            terminated = self._cluster_cleared()
            self._update_planning_scene()            # remaining oranges only
            self._spin_once()
            return self._get_observation(), reward, terminated, truncated, {}

        # ── Planning failure (no motion) ─────────────────────────
        reward = -0.1
        self._consecutive_failures += 1
        terminated = False
        if self._consecutive_failures >= 4:
            self._advance_after_resolved()
            self._consecutive_failures = 0
            terminated = self._cluster_cleared()
        self._spin_once()
        return self._get_observation(), reward, terminated, truncated, {}

    # ── Cluster bookkeeping ──────────────────────────────────────
    def _cluster_cleared(self):
        """True when no resolved-pending oranges remain to target."""
        return all(o["resolved"] for o in self.oranges) or self.target_idx is None

    def _select_next_target(self):
        """Point target_idx / orange_position at the NEAREST not-yet-resolved
        orange to the current tool0 position (via TF). 'Resolved' covers
        both successfully picked oranges and abandoned ones, so a stuck
        orange can never be re-selected and deadlock the episode."""
        candidates = [i for i, o in enumerate(self.oranges) if not o["resolved"]]
        if not candidates:
            self.target_idx = None
            return
        self._spin_once()  # ensure TF is as fresh as practical
        tool0_pos = self._get_tool0_position()
        dists = [np.linalg.norm(self.oranges[i]["pos"] - tool0_pos) for i in candidates]
        self.target_idx = candidates[int(np.argmin(dists))]
        self.orange_position = self.oranges[self.target_idx]["pos"].astype(np.float32)
        self._cached_ik_mask = self._compute_ik_feasibility_mask()

    def _advance_after_resolved(self):
        """Called after a skip / give-up / pick: choose the next target."""
        self._select_next_target()

    def _remove_current_orange(self):
        """Mark current orange picked + resolved and delete it from Gazebo."""
        if self.target_idx is None:
            return
        o = self.oranges[self.target_idx]
        o["picked"] = True
        o["resolved"] = True
        self._delete_entity(o["name"])

    # ── Observation ──────────────────────────────────────────────
    def _get_observation(self):
        """[current_target_xyz(3), joints(6), collision_flags(6)] = 15."""
        if self.orange_position is None:
            target_xyz = np.zeros(3, dtype=np.float32)
        else:
            target_xyz = self.orange_position
        return np.concatenate([
            target_xyz,
            self._get_joint_angles(),
            self._get_collision_map(),
        ]).astype(np.float32)

    # ── Geometry (unchanged) ─────────────────────────────────────
    def _get_candidate_pose(self, action_index):
        approach_dist = 0.22
        poses_per_ring = 4
        angle_step = 2 * np.pi / poses_per_ring
        if action_index < 4:
            angle = angle_step * action_index
            pose_z = self.orange_position[2]
        elif action_index < 8:
            angle = angle_step * (action_index - 4)
            pose_z = self.orange_position[2] + 0.10
        else:
            angle = angle_step * (action_index - 8)
            pose_z = self.orange_position[2] - 0.10
        pose_x = self.orange_position[0] + approach_dist * np.cos(angle)
        pose_y = self.orange_position[1] + approach_dist * np.sin(angle)
        return np.array([pose_x, pose_y, pose_z])

    def _get_approach_orientation(self, pose):
        direction = self.orange_position - pose
        norm = np.linalg.norm(direction)
        if norm < 1e-6:
            return 0.0, 0.0, 0.0, 1.0
        direction = direction / norm
        z_axis = np.array([0.0, 0.0, 1.0])
        axis = np.cross(z_axis, direction)
        axis_norm = np.linalg.norm(axis)
        if axis_norm < 1e-6:
            return (0.0, 0.0, 0.0, 1.0) if np.dot(z_axis, direction) > 0 else (1.0, 0.0, 0.0, 0.0)
        axis = axis / axis_norm
        angle = np.arccos(np.clip(np.dot(z_axis, direction), -1.0, 1.0))
        s = np.sin(angle / 2)
        return (float(axis[0]*s), float(axis[1]*s), float(axis[2]*s), float(np.cos(angle/2)))

    # ── Cluster spawning ─────────────────────────────────────────
    def _spawn_cluster(self):
        """Spawn N oranges around a random in-workspace cluster centre."""
        self.oranges = []
        centre = self._sample_cluster_centre()
        placed = 0
        attempts = 0
        while placed < self.N_ORANGES and attempts < 200:
            attempts += 1
            offset = self.np_random.uniform(-self.CLUSTER_RADIUS, self.CLUSTER_RADIUS, size=3)
            pos = (centre + offset).astype(np.float32)
            if not self._is_in_workspace(pos) or pos[2] < 0.25:
                continue
            # avoid two oranges overlapping
            if any(np.linalg.norm(pos - o["pos"]) < 0.08 for o in self.oranges):
                continue
            name = f"orange_{placed}"
            if self._spawn_orange(name, pos):
                self.oranges.append({"name": name, "pos": pos, "picked": False, "resolved": False})
                placed += 1

    def _sample_cluster_centre(self):
        for _ in range(200):
            c = np.array([
                self.np_random.uniform(0.42, 0.66),
                self.np_random.uniform(-0.25, 0.25),
                self.np_random.uniform(0.40, 0.70),
            ], dtype=np.float32)
            if self._is_in_workspace(c):
                return c
        return np.array([0.55, 0.0, 0.55], dtype=np.float32)

    def _spawn_orange(self, name, pos):
        sdf = """
        <sdf version='1.6'>
          <model name='%s'>
            <static>true</static>
            <link name='link'>
              <visual name='visual'>
                <geometry><sphere><radius>0.04</radius></sphere></geometry>
                <material><ambient>1 0.5 0 1</ambient><diffuse>1 0.5 0 1</diffuse></material>
              </visual>
              <collision name='collision'>
                <geometry><sphere><radius>0.04</radius></sphere></geometry>
              </collision>
            </link>
          </model>
        </sdf>""" % name

        if not self._spawn_client.wait_for_service(timeout_sec=5.0):
            self._node.get_logger().error('spawn_entity service unavailable')
            return False
        req = SpawnEntity.Request()
        req.name = name
        req.xml = sdf
        req.initial_pose.position.x = float(pos[0])
        req.initial_pose.position.y = float(pos[1])
        req.initial_pose.position.z = float(pos[2])
        req.initial_pose.orientation.w = 1.0
        future = self._spawn_client.call_async(req)
        rclpy.spin_until_future_complete(self._node, future, timeout_sec=5.0)
        return future.result() is not None

    def _delete_entity(self, name):
        if not self._delete_client.wait_for_service(timeout_sec=3.0):
            return False
        req = DeleteEntity.Request()
        req.name = name
        future = self._delete_client.call_async(req)
        rclpy.spin_until_future_complete(self._node, future, timeout_sec=3.0)
        return True

    def _delete_cluster(self):
        for o in self.oranges:
            self._delete_entity(o["name"])
        self.oranges = []

    # ── Planning scene: ALL remaining oranges + gripper ──────────
    def _update_planning_scene(self):
        time.sleep(0.2)
        scene = PlanningScene()
        scene.is_diff = True

        # remaining (unpicked) oranges as collision objects
        for o in self.oranges:
            obj = CollisionObject()
            obj.header.frame_id = "base_link"
            obj.id = f"col_{o['name']}"
            if o["picked"]:
                obj.operation = CollisionObject.REMOVE
            else:
                shape = SolidPrimitive()
                shape.type = SolidPrimitive.SPHERE
                shape.dimensions = [0.04]
                p = Pose()
                p.position.x, p.position.y, p.position.z = map(float, o["pos"])
                p.orientation.w = 1.0
                obj.primitives.append(shape)
                obj.primitive_poses.append(p)
                obj.operation = CollisionObject.ADD
            scene.world.collision_objects.append(obj)

        # gripper attached collision object
        g = AttachedCollisionObject()
        g.link_name = "tool0"
        g.object.header.frame_id = "tool0"
        g.object.id = "gripper"
        gs = SolidPrimitive()
        gs.type = SolidPrimitive.BOX
        gs.dimensions = [0.09, 0.071, 0.144]
        gp = Pose()
        gp.position.z = 0.072
        gp.orientation.w = 1.0
        g.object.primitives.append(gs)
        g.object.primitive_poses.append(gp)
        g.object.operation = CollisionObject.ADD
        g.touch_links = ["wrist_3_link", "flange", "tool0"]
        scene.robot_state.attached_collision_objects.append(g)

        self._scene_pub.publish(scene)
        time.sleep(0.5)

    # ── Motion: SEEDED IK -> joint-space goal ────────────────────
    
    def _solve_ik_seeded(self, pose, qx, qy, qz, qw, timeout_sec=1.0, log_debug=True):
        """
        Query /compute_ik seeded from the CURRENT joint state so the
        returned solution is the one nearest to where the arm already is.
        Returns 6 joint positions (JOINT_NAMES order) or None.

        timeout_sec: IK solver timeout. Use the default (1.0s) for the
        real commanded motion; use a shorter value (e.g. 0.3s) for the
        masking-feasibility sweep, where only a yes/no answer is needed.
        log_debug: suppress per-call logging during the 12-candidate
        masking sweep to avoid log spam; keep it on for the real move.
        """
        if not self._ik_client.wait_for_service(timeout_sec=2.0):
            if log_debug:
                self._node.get_logger().error('DEBUG: /compute_ik service NOT FOUND')
            return None
        if log_debug:
            self._node.get_logger().info('DEBUG: /compute_ik service found, sending request')

        sec = int(timeout_sec)
        nanosec = int((timeout_sec - sec) * 1e9)

        req = GetPositionIK.Request()
        ik = PositionIKRequest()
        ik.group_name = "ur_manipulator"
        ik.ik_link_name = "tool0"
        ik.avoid_collisions = True
        ik.timeout = Duration(sec=sec, nanosec=nanosec)

        seed = RobotState()
        seed.joint_state.name = list(self.JOINT_NAMES)
        seed.joint_state.position = [float(v) for v in self._joint_positions]
        ik.robot_state = seed

        ps = PoseStamped()
        ps.header.frame_id = "base_link"
        ps.header.stamp = self._node.get_clock().now().to_msg()
        ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = map(float, pose)
        ps.pose.orientation.x = qx
        ps.pose.orientation.y = qy
        ps.pose.orientation.z = qz
        ps.pose.orientation.w = qw
        ik.pose_stamped = ps

        req.ik_request = ik
        future = self._ik_client.call_async(req)
        rclpy.spin_until_future_complete(
            self._node, future, timeout_sec=max(3.0, timeout_sec + 1.0))
        res = future.result()
        if res is None:
            if log_debug:
                self._node.get_logger().error('DEBUG: IK future.result() is None (timed out)')
            return None
        if res.error_code.val != 1:
            if log_debug:
                self._node.get_logger().error(
                    f'DEBUG: IK error_code={res.error_code.val} (-31=NO_IK_SOLUTION, 1=SUCCESS)')
            return None
        if log_debug:
            self._node.get_logger().info('DEBUG: IK solution found successfully')

        name_to_pos = dict(zip(res.solution.joint_state.name,
                               res.solution.joint_state.position))
        try:
            return [float(name_to_pos[n]) for n in self.JOINT_NAMES]
        except KeyError:
            return None
            
    def _compute_ik_feasibility_mask(self):
        """
        For the CURRENT target orange, sweep all 12 candidate poses and
        check IK feasibility from the CURRENT joint configuration. This
        is what makes masking aware of IK/collision infeasibility, not
        just workspace bounds. Cached by _select_next_target() so this
        expensive sweep runs once per target orange, not once per step.
        Uses a shorter IK timeout (0.3s) than the real commanded motion,
        since this only needs a yes/no feasibility answer.
        """
        self._mask_config = self._joint_positions.copy() #to record the config at the moment of the sweep. 
        sweep_start = time.time()
        feasible = np.ones(self.N_POSES, dtype=bool)

        for i in range(self.N_POSES):
            pose = self._get_candidate_pose(i)
            qx, qy, qz, qw = self._get_approach_orientation(pose)
            solution = self._solve_ik_seeded(
                pose, qx, qy, qz, qw, timeout_sec=0.6, log_debug=False
            )
            feasible[i] = solution is not None

        elapsed = time.time() - sweep_start
        self._ik_mask_timings.append(elapsed)
        self._episode_masking_overhead += elapsed
        self._node.get_logger().info(
            f'IK feasibility mask computed in {elapsed:.3f}s '
            f'({np.sum(feasible)}/{self.N_POSES} feasible)')
        return feasible        

    def _execute_approach(self, pose):
        """Plan+execute to the seeded-IK joint solution for `pose`."""
        qx, qy, qz, qw = self._get_approach_orientation(pose)
        joint_solution = self._solve_ik_seeded(pose, qx, qy, qz, qw, timeout_sec=0.6)

        # NOTE on collision scoring: avoid_collisions=True means an in-collision
        # goal returns None here, which we treat as a planning failure (-0.1),
        # NOT as the -10 collision branch. If you want collisions to keep their
        # own -10 signal, run IK with avoid_collisions=False and let MoveIt's
        # planner return GOAL_IN_COLLISION (-12) at plan time instead.
        if joint_solution is None:
            return False, False

        goal = MoveGroup.Goal()
        goal.request.group_name = "ur_manipulator"
        goal.request.planner_id = "ESTkConfigDefault"
        goal.request.num_planning_attempts = 3
        goal.request.allowed_planning_time = 5.0
        goal.request.max_velocity_scaling_factor = 0.5
        goal.request.max_acceleration_scaling_factor = 0.5

        jc_set = Constraints()
        for name, q in zip(self.JOINT_NAMES, joint_solution):
            jc = JointConstraint()
            jc.joint_name = name
            jc.position = q
            jc.tolerance_above = 0.01
            jc.tolerance_below = 0.01
            jc.weight = 1.0
            jc_set.joint_constraints.append(jc)
        goal.request.goal_constraints.append(jc_set)

        future = self._move_client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self._node, future, timeout_sec=15.0)
        gh = future.result()
        if gh is None or not gh.accepted:
            return False, False

        rf = gh.get_result_async()
        rclpy.spin_until_future_complete(self._node, rf, timeout_sec=20.0)
        if rf.result() is None:
            self._node.get_logger().warn('Result future timed out -> planning failure')
            return False, False
        result = rf.result().result

        if result.error_code.val == 1:
            return True, False     # success
        elif result.error_code.val == -12:
            return False, True     # collision (only if avoid_collisions=False)
        else:
            return False, False    # planning failed

    def _hard_reset_to_home(self):
        time.sleep(0.3)
        msg = JointTrajectory()
        msg.joint_names = list(self.JOINT_NAMES)
        pt = JointTrajectoryPoint()
        pt.positions = [0.0, -1.5707, 0.0, -1.5707, 0.0, 0.0]
        pt.time_from_start = Duration(sec=3)
        msg.points.append(pt)
        self._joint_traj_pub.publish(msg)
        time.sleep(4.0)

    # ── Workspace / masking (unchanged logic) ────────────────────
    def _is_in_workspace(self, pos):
        d = np.sqrt(pos[0]**2 + pos[1]**2 + pos[2]**2)
        return 0.15 < d < 0.95

    def _get_collision_map(self):
        # TODO: real planning-scene queries. With a cluster, the remaining
        # oranges are now obstacles, so this is where their proximity would
        # eventually be encoded.
        return np.zeros(6, dtype=np.float32)

    def action_masks(self) -> np.ndarray:
        """Combines workspace-bounds masking (always available) with the
        cached IK-feasibility sweep computed once per target orange in
        _select_next_target(). This is what makes masking aware of the
        actual reachability constraint, not just gross workspace bounds."""
        masks = np.ones(self.N_POSES + 1, dtype=bool)
        for i in range(self.N_POSES):
            pose = self._get_candidate_pose(i)
            if pose[0] < 0.1 or pose[0] > 0.85:
                masks[i] = False
            if pose[1] < -0.6 or pose[1] > 0.6:
                masks[i] = False
            if pose[2] < 0.15 or pose[2] > 0.85:
                masks[i] = False

        # (b) recompute-on-motion: the cached IK mask is only valid for the
        # configuration it was swept from. If the arm has moved since, re-sweep.
        # No movement -> no re-sweep, so this is free in the common case.
        if (self._mask_config is None or
                not np.allclose(self._joint_positions, self._mask_config, atol=1e-4)):
            self._cached_ik_mask = self._compute_ik_feasibility_mask()

        masks[:self.N_POSES] = masks[:self.N_POSES] & self._cached_ik_mask
        masks[self.N_POSES] = True  # skip always legal
        return masks

    def _is_pose_feasible(self, pose):
        d = np.sqrt(pose[0]**2 + pose[1]**2 + pose[2]**2)
        if not (0.15 < d < 0.95):
            return False
        if pose[2] < 0.15:
            return False
        return True
        
    def get_episode_masking_overhead(self):
        """Total wall-clock seconds this episode spent computing IK
        feasibility masks, for reporting masking's deployment-time cost
        separately from motion/planning time."""
        return self._episode_masking_overhead    

    def close(self):
        self._delete_cluster()
        self._node.destroy_node()
