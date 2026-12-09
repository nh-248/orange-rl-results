"""Technical drawing of the simulated rig (offline: no ROS node, no Gazebo):
UR5e + 2FG7 boxes + wrist camera (body + view cone) + global camera (view cone) + a validation tree (seed 9000).
All geometry from the code the simulator uses (vision_model, wrist_camera, config/rig.yaml)."""
import sys, types
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.optimize import least_squares

sys.path.insert(0, "/home/eue/agri_ws/src/orange_rl/offline_checks")
from orange_rl import vision_model as vm
from orange_rl import wrist_camera as wcam
from orange_rl.cluster_full_tree_perception_env import ClusterFullTreePerceptionEnv as PE

OUT = sys.argv[1]
SEED = 9000
HOME = np.array([0.0, -1.5707, 0.0, -1.5707, 0.0, 0.0])
PARK = np.array([0.0369, -1.6532, 1.7463, -1.6639, -1.5708, -1.5339])


class _Node:
    def get_logger(self):
        return types.SimpleNamespace(warn=lambda m: None, info=lambda m: None, error=lambda m: None, debug=lambda m: None)


def make(cls, seed):
    e = object.__new__(cls)
    e.with_foliage, e.np_random, e._branch_uid = True, np.random.default_rng(seed), 0
    e.trunk, e.primary_branches, e.branches, e.oranges = None, [], [], []
    e._node, e.target_idx, e.orange_position, e.N_POSES = _Node(), None, None, 12
    e.BRANCH_LENGTH, e.BRANCH_RADIUS = 0.26, 0.010
    e.DEPOSIT_ENABLED, e.attempts = False, 0
    e._teardown_previous = lambda: None
    for n in ("_spawn_trunk", "_spawn_primary", "_spawn_branch", "_spawn_orange", "_home_state_valid"):
        setattr(e, n, lambda *a, **k: True)
    for n in ("_spin_once", "_show_foliage_in_gazebo"):
        setattr(e, n, lambda *a, **k: None)
    e._update_planning_scene = lambda: None
    e._camera, e._scene_version = None, 0
    e._joint_positions = HOME.copy()
    e._spawn_cluster()
    return e


env = make(PE, SEED)
G = vm.tree_geometry(env)
fruit = G["fruit"]
R_FRUIT = 0.0325

# ── a pre-grasp pose: fingers_horizontal approach toward the fruit nearest the robot, 5 cm stand-off ──
tgt = fruit[np.argmin(np.abs(np.linalg.norm(fruit[:, :2], axis=1) - 0.55) + np.abs(fruit[:, 2] - 0.55))]
appr = np.array([tgt[0], tgt[1], 0.0]); appr /= np.linalg.norm(appr)        # horizontal, from the base
tip_goal = tgt - appr * (R_FRUIT + 0.05)
GL = vm.GRIPPER_LEN


def resid(q):
    o, R = vm.ur5e_tool0(q)
    tip = o + R[:, 2] * GL
    return np.concatenate([(tip - tip_goal) * 10, R[:, 2] - appr, (-R[:, 1]) - np.array([0, 0, 1.0])])


best = None
for pan in np.linspace(-np.pi, np.pi, 13):
    for q0 in (PARK, HOME):
        q0 = q0.copy(); q0[0] = pan
        r = least_squares(resid, q0)
        S_ = vm.ur5e_skeleton(r.x)
        if S_[4, 2] < S_[2, 2] + 0.15:          # keep elbow-up solutions only (as the planner's poses)
            continue
        if best is None or r.cost < best.cost:
            best = r
Q = best.x
o_, R_ = vm.ur5e_tool0(Q)
print("tip error m", np.linalg.norm(o_ + R_[:, 2] * GL - tip_goal), "z.appr", R_[:, 2] @ appr, "-y.up", -R_[2, 1])

wc = wcam.WristCamera()
gc = vm.GlobalCamera()          # current rig.yaml


def frustum(c, fwd, right, down, hfov, vfov, near, far):
    th, tv = np.tan(hfov / 2), np.tan(vfov / 2)
    def ring(d):
        return [c + d * (fwd + sx * th * right + sy * tv * down) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    return ring(near), ring(far)


def draw_frustum(ax, c, fwd, right, down, hfov, vfov, near, far, col, label):
    n, f = frustum(c, fwd, right, down, hfov, vfov, near, far)
    faces = [[n[i], n[(i + 1) % 4], f[(i + 1) % 4], f[i]] for i in range(4)] + [f]
    ax.add_collection3d(Poly3DCollection(faces, facecolor=col, alpha=0.05, edgecolor=col, linewidth=0.6))
    for p in f:
        ax.plot(*np.array([c, p]).T, color=col, lw=0.8, alpha=0.7)
    ax.plot(*np.array([c, c + fwd * far]).T, color=col, lw=1.2, ls="--", label=label)


def box_faces(o, R, lo, hi):
    xs = [(lo[0], hi[0])[i] for i in (0, 1)]
    cs = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    W = o + cs @ R.T
    idx = [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]
    return [[W[i] for i in f] for f in idx]


def cyl(ax, p0, p1, r, col, n=10):
    a = p1 - p0; L = np.linalg.norm(a); a /= L
    u = np.cross(a, [0, 0, 1.0]) if abs(a[2]) < 0.9 else np.cross(a, [1.0, 0, 0]); u /= np.linalg.norm(u)
    v = np.cross(a, u)
    t = np.linspace(0, 2 * np.pi, n)
    s = np.linspace(0, L, 2)
    T, S = np.meshgrid(t, s)
    X = p0[:, None, None] + a[:, None, None] * S + r * (u[:, None, None] * np.cos(T) + v[:, None, None] * np.sin(T))
    ax.plot_surface(X[0], X[1], X[2], color=col, linewidth=0, shade=True, alpha=0.95)


def clip(p0, p1, lo, hi):
    """Segment p0-p1 cut to the box [lo, hi] (Liang-Barsky), or None."""
    if lo is None:
        return p0, p1
    d = p1 - p0; t0, t1 = 0.0, 1.0
    for k in range(3):
        if abs(d[k]) < 1e-12:
            if p0[k] < lo[k] or p0[k] > hi[k]:
                return None
            continue
        a, b = (lo[k] - p0[k]) / d[k], (hi[k] - p0[k]) / d[k]
        a, b = min(a, b), max(a, b); t0, t1 = max(t0, a), min(t1, b)
        if t0 >= t1:
            return None
    return p0 + t0 * d, p0 + t1 * d


def sphere(ax, c, r, col):
    u, v = np.mgrid[0:2 * np.pi:12j, 0:np.pi:8j]
    ax.plot_surface(c[0] + r * np.cos(u) * np.sin(v), c[1] + r * np.sin(u) * np.sin(v), c[2] + r * np.cos(v),
                    color=col, linewidth=0, shade=True)


def scene(ax, q, cone_far_wrist=0.6, cone_far_global=1.9, title="", box=(None, None), first_link=0):
    blo, bhi = box
    inside = lambda p: blo is None or (np.all(p >= blo) and np.all(p <= bhi))
    # desk top (z = -0.15 per rig.yaml: base 15 cm above the desk top -> draw a thin plate)
    # arm
    S = vm.ur5e_skeleton(q)
    # UR5e links as solid tubes through the sim's link centre-lines (radii approximate, from the UR5e drawings)
    RAD = [0.076, 0.062, 0.056, 0.050, 0.042, 0.046, 0.046, 0.046]
    for k in range(first_link, 8):
        seg = clip(S[k], S[k + 1], blo, bhi)
        if seg is not None:
            cyl(ax, seg[0], seg[1], RAD[k], "#8e99a4" if k % 2 else "#a9b3bc", n=16)
    for k in (1, 2, 3, 4, 5, 6, 7):
        if k > first_link and inside(S[k]):
            sphere(ax, S[k], RAD[min(k, 7)] * 1.02, "#3b5d7a")      # joint housings (blue caps, as on the UR5e)
    ax.plot([], [], color="#a9b3bc", lw=6, label="UR5e")
    # gripper
    for o, R, lo, hi in wc.gripper_boxes(q):
        ax.add_collection3d(Poly3DCollection(box_faces(o, R, lo, hi), facecolor="#9aa3ab", edgecolor="#333", lw=0.3, alpha=0.95))
    # wrist camera body + cone
    o, R, lo, hi = wc.body_box(q)
    ax.add_collection3d(Poly3DCollection(box_faces(o, R, lo, hi), facecolor="#1f6fd1", edgecolor="#0b2e5c", lw=0.4))
    c, Rc = wc.pose(q)
    m = wc.mount
    draw_frustum(ax, c, Rc[:, 2], Rc[:, 0], Rc[:, 1], np.deg2rad(m["hfov_deg"]), np.deg2rad(m["vfov_deg"]),
                 m["depth_range"][0], cone_far_wrist, "#1f6fd1", "wrist camera view (D435i 69.4°×42.5°)")
    # global camera
    if blo is None:
      ax.scatter(*gc.c, color="#c2410c", s=60, marker="s", depthshade=False, label="global camera")
    if blo is None:
      draw_frustum(ax, gc.c, gc.forward, gc.right, gc.down, gc.hfov, gc.vfov, gc.depth[0], cone_far_global,
                 "#c2410c", "global camera view (same lens)")
    # tree
    p0, p1, r = G["wood"]
    kcol = {0: "#5b3a1e", 1: "#7a4f2a", 2: "#a07040"}
    for a, b, rr, k in zip(p0, p1, r, G["wood_kind"]):
        seg = clip(a, b, blo, bhi)
        if seg is not None and np.linalg.norm(seg[1] - seg[0]) > 1e-3:
            cyl(ax, seg[0], seg[1], rr, kcol[int(k)])
    for f in fruit:
        if inside(f):
            sphere(ax, f, R_FRUIT, "#f28c18")
    ax.plot([], [], color="#7a4f2a", lw=4, label="tree wood (trunk / scaffold / lateral)")
    ax.scatter([], [], color="#f28c18", s=40, label="oranges (65 mm)")
    # base
    if blo is None:
        cyl(ax, np.array([0, 0, -0.01]), np.array([0, 0, 0.0]), 0.12, "#555")
        ax.text(0, 0, -0.06, "robot base", fontsize=7, ha="center")
        ax.text(*(gc.c + [0, 0, 0.06]), "global cam", fontsize=7, color="#c2410c", ha="center")
    ax.text(*(c + Rc[:, 1] * -0.10 + Rc[:, 0] * 0.05), "wrist cam", fontsize=7, color="#1f6fd1", ha="center")
    ax.set_title(title, fontsize=10)


def limits(ax, pts, pad=0.08):
    lo, hi = pts.min(0) - pad, pts.max(0) + pad
    mid, half = (lo + hi) / 2, (hi - lo).max() / 2
    ax.set_xlim(mid[0] - half, mid[0] + half); ax.set_ylim(mid[1] - half, mid[1] + half); ax.set_zlim(mid[2] - half, mid[2] + half)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel("x (m)", fontsize=7); ax.set_ylabel("y (m)  → tree", fontsize=7); ax.set_zlabel("z (m)", fontsize=7)
    ax.tick_params(labelsize=6)


fig = plt.figure(figsize=(16, 8.2), dpi=150)
ax1 = fig.add_subplot(1, 2, 1, projection="3d")
scene(ax1, Q, cone_far_wrist=0.45, cone_far_global=1.25, title="Whole rig: global camera, UR5e at a pre-grasp pose, tree (validation tree 9000)")
allp = np.vstack([vm.ur5e_skeleton(Q), fruit, G["wood"][0], G["wood"][1], gc.c[None]])
limits(ax1, allp)
ax1.view_init(elev=22, azim=-125)
ax1.legend(loc="upper left", fontsize=7, framealpha=0.9)

ax2 = fig.add_subplot(1, 2, 2, projection="3d")
o, Rt = vm.ur5e_tool0(Q)
cc = o + Rt[:, 2] * 0.08
blo, bhi = cc - 0.17, cc + 0.17
scene(ax2, Q, cone_far_wrist=0.3, cone_far_global=0.0, box=(blo, bhi), first_link=5,
      title="Close-up: 2FG7 gripper with the wrist camera (blue) on top")
limits(ax2, np.vstack([blo, bhi]), pad=0.0)
az = np.rad2deg(np.arctan2(appr[1], appr[0])) - 70      # from the side, a little behind the gripper
ax2.view_init(elev=28, azim=az)
fig.text(0.5, 0.015, "Offline drawing from the simulator's geometry (vision_model.ur5e_skeleton, wrist_camera.py, config/rig.yaml, "
         "tree builder of the camera env). The arm is drawn as tubes on the link centre-lines (link radii approximate), the gripper as the 2FG7 boxes used for contact. "
         "View cones cut short for readability (real depth window 0.2–3.0 m).", ha="center", fontsize=7.5, color="#444")
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(OUT, bbox_inches="tight")
print("saved", OUT, "target fruit", np.round(tgt, 3))
