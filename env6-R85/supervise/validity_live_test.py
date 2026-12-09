#!/usr/bin/env python3
"""R87 live test (user, 2026-11-16: "go ahead"): does /check_state_validity see the attached gripper?
For each posture: the request as _goal_config_valid builds it (joint state only, is_diff False) vs the
proposed fix (is_diff True: keep the scene's attached gripper, override the joints). Postures: the 9
start states logged at rejections in the 6-R85 smokes (MoveIt said: start state in collision, arm vs
gripper), plus home and park (expected valid both ways). Empty scene apart from the robot, gripper,
camera / net / apron / basket boxes that the env publishes (no tree)."""
import time
import numpy as np
import rclpy
from moveit_msgs.srv import GetStateValidity
from orange_rl.cluster_full_tree_env import ClusterFullTreeEnv

LOGGED = [
    [0.2556, -1.3185, 2.5226, -3.9064, 1.3385, -0.1077],
    [0.8006, -1.2949, 2.0144, -3.2724, 0.8653, -0.4072],
    [0.8034, -1.2977, 2.0121, -3.2637, 0.8731, -0.4186],
    [1.3589, -1.4971, -2.7292, 0.6495, -1.3782, 0.0888],
    [-1.5535, -2.0757, 2.7028, -3.2833, 1.5632, -0.0026],
    [-1.5569, -2.0979, 2.7077, -3.2823, 1.5666, -0.0033],
    [-1.5588, -2.1078, 2.7093, -3.2828, 1.5725, -0.005],
    [-1.586, -2.243, 2.7383, -3.3389, 1.5213, 0.0039],
    [-1.5876, -2.2487, 2.7397, -3.3428, 1.5187, 0.0044],
]


def check(env, q, is_diff):
    req = GetStateValidity.Request()
    req.group_name = "ur_manipulator"
    req.robot_state.joint_state.name = list(env.JOINT_NAMES)
    req.robot_state.joint_state.position = [float(v) for v in q]
    req.robot_state.is_diff = bool(is_diff)
    fut = env._state_validity_client.call_async(req)
    rclpy.spin_until_future_complete(env._node, fut, timeout_sec=5.0)
    res = fut.result()
    if res is None:
        return None, []
    pairs = sorted({tuple(sorted((c.contact_body_1, c.contact_body_2))) for c in res.contacts})
    return bool(res.valid), pairs


def main():
    if not rclpy.ok():
        rclpy.init()
    env = ClusterFullTreeEnv(use_ik_mask=True, with_foliage=True)
    env._update_planning_scene()          # publishes the scene with the attached gripper
    time.sleep(2.0)
    assert env._state_validity_client.wait_for_service(timeout_sec=10.0), "no /check_state_validity"
    rows = [("home", list(env.HOME_JOINTS)), ("park", list(env.DEPOSIT_JOINTS))] + \
           [(f"logged {k + 1}", q) for k, q in enumerate(LOGGED)]
    print("posture     | as now (joints only)            | fix (is_diff True)")
    n_now_valid = n_fix_invalid = n_logged = 0
    for name, q in rows:
        v0, c0 = check(env, q, False)
        v1, c1 = check(env, q, True)
        print(f"{name:11s} | valid {v0!s:5} {c0[:2]!s:24.24} | valid {v1!s:5} {c1[:3]}")
        if name.startswith("logged"):
            n_logged += 1
            n_now_valid += bool(v0)
            n_fix_invalid += (v1 is False)
    print(f"\nlogged rejected postures: {n_logged}; judged VALID by the current request: {n_now_valid}; "
          f"judged INVALID with is_diff True: {n_fix_invalid}")
    print("DIAGNOSIS " + ("CONFIRMED" if n_now_valid == n_logged and n_fix_invalid >= 1 else "NOT CONFIRMED (read the table)"))


if __name__ == "__main__":
    main()
