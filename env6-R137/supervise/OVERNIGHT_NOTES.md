
## 2026-12-09 (agri-ws-17, noted 14:20): train_c1_ll_d auto-restart, no action needed
- 02:01 GazeboLinkLost in train_c1_ll_d: the Gazebo spawn service was unreachable 3 times; "simulation not processing" at step 1437/5000. Infrastructure, not code.
- supervise.sh restarted Gazebo and MoveIt (attempt 1 of 6). The trainer resumed from its checkpoint at 1003/5000 (tree 147), so about 434 steps (~1.5 h) were redone.
- Earlier, on 2026-12-08 at ~16:25: a machine crash. train_c1_ll_b resumed at 4003/5000; agri-ws-54 relaunched the chain.
- For R149: note BOTH resumes (b from 4003, d from 1003). Both reload the checkpoint zip and replay buffer.
