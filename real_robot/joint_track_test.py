"""
real_robot/joint_track_test.py  --  Can one joint actually reach a commanded position?

Diagnoses the "policy commands a target, arm stalls a few degrees short" failure
(seen on shoulder_lift: commanded 16.5, stuck at 24.4 for 300 steps).

Put the arm in the pose where it stalls (by hand, torque off), then press ENTER.
Torque is enabled AT THE CURRENT POSE (no jump), then the joint is commanded to
present + each offset in turn, held 2 s, and the reached position is printed.
All other joints hold where they are.  Support the arm when it ends: torque is
released on exit.

    python real_robot/joint_track_test.py --joint shoulder_lift --offsets -4 -8 4 8
"""
import argparse
import time

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

p = argparse.ArgumentParser()
p.add_argument("--robot_port", default="COM4")
p.add_argument("--robot_id", default="my_awesome_follower_arm")
p.add_argument("--joint", default="shoulder_lift")
p.add_argument("--offsets", type=float, nargs="+", default=[-4, -8, 4, 8])
p.add_argument("--hold_s", type=float, default=2.0)
p.add_argument("--p", type=int, default=None,
               help="P_Coefficient for --joint only (lerobot default 16). Try 32 to see if the stall goes away.")
args = p.parse_args()
assert all(abs(o) <= 10 for o in args.offsets), "keep offsets within +-10 deg"

robot = SO101Follower(SO101FollowerConfig(port=args.robot_port, id=args.robot_id))
robot.connect(calibrate=False)
robot.bus.disable_torque()

def report(tag):
    j = args.joint
    vals = {r: robot.bus.read(r, j, normalize=False) for r in
            ("P_Coefficient", "I_Coefficient", "Max_Torque_Limit", "Torque_Limit",
             "Present_Temperature", "Present_Load", "Present_Voltage")}
    print(f"[{tag}] {j}: " + "  ".join(f"{k}={v}" for k, v in vals.items()))

if args.p is not None:
    robot.bus.write("P_Coefficient", args.joint, args.p)   # torque is off: EEPROM/RAM write is allowed
report("before")
try:
    input(f"Torque OFF. Put the arm where it stalls, hold it, press ENTER to enable torque here ...")
    present = robot.bus.sync_read("Present_Position")
    robot.bus.sync_write("Goal_Position", present)
    robot.bus.enable_torque()
    base = dict(present)
    print("start pose:", {k: round(v, 1) for k, v in base.items()})
    for off in args.offsets:
        goal = dict(base); goal[args.joint] = base[args.joint] + off
        robot.bus.sync_write("Goal_Position", goal)
        time.sleep(args.hold_s)
        now = robot.bus.sync_read("Present_Position")[args.joint]
        print(f"  {args.joint}: goal {goal[args.joint]:7.2f}  reached {now:7.2f}  "
              f"error {now - goal[args.joint]:+6.2f}   (offset {off:+.0f})")
        robot.bus.sync_write("Goal_Position", base)
        time.sleep(args.hold_s)
    goal = dict(base); goal[args.joint] = base[args.joint] + min(args.offsets)
    robot.bus.sync_write("Goal_Position", goal); time.sleep(args.hold_s)
    report(f"holding offset {min(args.offsets):+.0f}")    # load while straining at the worst target
    robot.bus.sync_write("Goal_Position", base); time.sleep(args.hold_s)
finally:
    input("Done. SUPPORT THE ARM, then press ENTER to release torque ...")
    robot.disconnect()
