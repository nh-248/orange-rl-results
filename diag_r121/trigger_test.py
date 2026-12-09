#!/usr/bin/env python3
"""R122 trigger test (user 2026-11-29 "Yes, run the test"; ROBUSTNESS_PLAN 0d). Isolated diagnostic, not a result.
The arm holds HOME. Phases: B1 control (no spawn/delete) -> A (spawn + delete ONE fruit-like model, the env's fruit
SDF, 100 times at about the env's rate) -> C (10 bursts: 40 fruit spawned, then deleted) -> B2 control.
Recorded: /joint_states (all samples, phase-stamped) -> trigger_test.npz; a per-phase summary on stdout:
share of 0.5 s windows whose max |q - q_home| > 0.02 rad (holding-error episodes), max speed, peak-to-peak.
Pre-set reading: the hypothesis is CONFIRMED if A or C shows holding-error windows and B1/B2 show none."""
import sys
import time

import numpy as np
import rclpy
from gazebo_msgs.srv import DeleteEntity, SpawnEntity
from rclpy.node import Node
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from builtin_interfaces.msg import Duration

NAMES = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint', 'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']
HOME = np.array([0.0, -1.5707, 0.0, -1.5707, 0.0, 0.0])
R = 0.0325
SDF = ("<sdf version='1.6'><model name='%s'><static>true</static><link name='link'>"
       "<visual name='visual'><geometry><sphere><radius>%.4f</radius></sphere></geometry></visual>"
       "<collision name='collision'><geometry><sphere><radius>%.4f</radius></sphere></geometry></collision>"
       "</link></model></sdf>")
OUT = sys.argv[1] if len(sys.argv) > 1 else '/home/eue/agri_ws/experiment_results/diag_r121/logs/trigger_test.npz'


class T(Node):
    def __init__(self):
        super().__init__('trigger_test')
        self.t, self.q, self.v, self.ph = [], [], [], []
        self.phase = 'setup'
        self.create_subscription(JointState, '/joint_states', self.cb, 100)
        self.pub = self.create_publisher(JointTrajectory, '/joint_trajectory_controller/joint_trajectory', 10)
        self.spawn = self.create_client(SpawnEntity, '/spawn_entity')
        self.delete = self.create_client(DeleteEntity, '/delete_entity')

    def cb(self, m):
        try:
            idx = [list(m.name).index(n) for n in NAMES]
        except ValueError:
            return
        self.t.append(time.time())
        self.q.append([m.position[i] for i in idx])
        self.v.append([m.velocity[i] for i in idx] if len(m.velocity) == len(m.name) else [np.nan] * 6)
        self.ph.append(self.phase)

    def spin_for(self, s):
        end = time.time() + s
        while time.time() < end:
            rclpy.spin_once(self, timeout_sec=0.01)

    def call(self, client, req, timeout=10.0):
        f = client.call_async(req)
        end = time.time() + timeout
        while not f.done() and time.time() < end:
            rclpy.spin_once(self, timeout_sec=0.01)
        return f.result()

    def hold_home(self):
        jt = JointTrajectory()
        jt.joint_names = NAMES
        p = JointTrajectoryPoint()
        p.positions = [float(x) for x in HOME]
        p.time_from_start = Duration(sec=3, nanosec=0)
        jt.points = [p]
        self.pub.publish(jt)

    def spawn_one(self, name, xyz):
        r = SpawnEntity.Request()
        r.name, r.xml = name, SDF % (name, R, R)
        r.initial_pose.position.x, r.initial_pose.position.y, r.initial_pose.position.z = map(float, xyz)
        r.initial_pose.orientation.w = 1.0
        return self.call(self.spawn, r)

    def delete_one(self, name):
        r = DeleteEntity.Request()
        r.name = name
        return self.call(self.delete, r)


def summary(node):
    t = np.array(node.t); q = np.array(node.q); ph = np.array(node.ph)
    print(f'samples {len(t)}  ({len(t) / max(t[-1] - t[0], 1e-9):.0f} Hz)')
    for name in ('B1', 'A', 'C', 'B2'):
        m = ph == name
        if not m.any():
            continue
        tt, qq = t[m], q[m]
        err = np.abs(qq - HOME).max(1)
        sp = np.abs(np.diff(qq, axis=0)).max(1) / np.maximum(np.diff(tt), 1e-4)
        w = np.floor((tt - tt[0]) / 0.5).astype(int)
        bad = [k for k in np.unique(w) if err[w == k].max() > 0.02]
        print(f'{name:3s} {tt[-1] - tt[0]:6.1f} s  windows {len(np.unique(w)):4d}  holding-error windows (> 0.02 rad) '
              f'{len(bad):4d}  max err {err.max():.4f} rad  max speed {np.nanmax(sp):7.3f} rad/s  '
              f'peak-to-peak {np.ptp(qq, axis=0).max():.4f} rad')


def main():
    rclpy.init()
    n = T()
    for c in (n.spawn, n.delete):
        if not c.wait_for_service(timeout_sec=30.0):
            print('service unavailable'); return 1
    n.hold_home(); n.spin_for(6.0)
    n.phase = 'B1'; n.spin_for(60.0)
    n.phase = 'A'
    rng = np.random.default_rng(0)
    for k in range(100):                                   # about the env's rate: spawn, ~0.3 s, delete, ~0.3 s
        nm = f'trig_orange_{k}'
        n.spawn_one(nm, (0.45 + 0.2 * rng.uniform(), 0.55 + 0.3 * rng.uniform(), 0.7 + 0.3 * rng.uniform()))
        n.spin_for(0.3)
        n.delete_one(nm)
        n.spin_for(0.3)
    n.phase = 'C'
    for b in range(10):                                    # a tree's worth: 40 spawned, then deleted
        names = [f'trig_tree_{b}_{k}' for k in range(40)]
        for k, nm in enumerate(names):
            n.spawn_one(nm, (0.35 + 0.4 * rng.uniform(), 0.5 + 0.5 * rng.uniform(), 0.6 + 0.5 * rng.uniform()))
        n.spin_for(1.0)
        for nm in names:
            n.delete_one(nm)
        n.spin_for(2.0)
    n.phase = 'B2'; n.spin_for(60.0)
    np.savez(OUT, t=np.array(n.t), q=np.array(n.q), v=np.array(n.v), ph=np.array(n.ph), home=HOME)
    summary(n)
    print(f'saved {OUT}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
