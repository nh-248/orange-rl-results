import sys, numpy as np, rosbag2_py
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import JointState
from control_msgs.msg import JointTrajectoryControllerState
bag = sys.argv[1]; out = sys.argv[2]
r = rosbag2_py.SequentialReader()
r.open(rosbag2_py.StorageOptions(uri=bag, storage_id='mcap'), rosbag2_py.ConverterOptions('cdr', 'cdr'))
ORDER = ['shoulder_pan_joint','shoulder_lift_joint','elbow_joint','wrist_1_joint','wrist_2_joint','wrist_3_joint']
js_t, js_p, js_v, js_s = [], [], [], []
cs_t, cs_ref, cs_fb, cs_err = [], [], [], []
for topic, data, t in iter(lambda: r.read_next() if r.has_next() else None, None):
    if topic == '/joint_states':
        m = deserialize_message(data, JointState)
        idx = [m.name.index(n) for n in ORDER]
        js_t.append(t); js_s.append(m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec)
        js_p.append([m.position[i] for i in idx]); js_v.append([m.velocity[i] for i in idx] if len(m.velocity) else [np.nan]*6)
    else:
        m = deserialize_message(data, JointTrajectoryControllerState)
        idx = [list(m.joint_names).index(n) for n in ORDER]
        cs_t.append(t)
        ref = m.reference.positions if len(m.reference.positions) else m.desired.positions
        cs_ref.append([ref[i] for i in idx] if len(ref) else [np.nan]*6)
        cs_fb.append([m.feedback.positions[i] for i in idx]); cs_err.append([m.error.positions[i] for i in idx])
np.savez_compressed(out, js_t=np.array(js_t), js_s=np.array(js_s), js_p=np.array(js_p), js_v=np.array(js_v),
                    cs_t=np.array(cs_t), cs_ref=np.array(cs_ref), cs_fb=np.array(cs_fb), cs_err=np.array(cs_err))
print('ok', len(js_t), len(cs_t))
