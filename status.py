"""Real-time (read-only) training monitor: reward + loss + progress.

Reads the latest TensorBoard event file only. No GPU, no impact on training.

    watch -n 5 ~/My_unitree_go2_gym/run_go2_stand.sh status
"""
import glob
import os
import sys

from tensorboard.backend.event_processing import event_accumulator

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(REPO_DIR, "logs", "go2_stand")
TOTAL = 50000

runs = sorted(glob.glob(ROOT + "/*/"), key=os.path.getmtime)
if not runs:
    print("no runs found")
    sys.exit(0)
run = runs[-1]

ea = event_accumulator.EventAccumulator(run, size_guidance={"scalars": 0})
ea.Reload()


def series(tag):
    tags = ea.Tags().get("scalars", [])
    return ea.Scalars(tag) if tag in tags else []


def last(tag):
    ev = series(tag)
    return ev[-1].value if ev else None


rw = series("Train/mean_reward")
if not rw:
    print("no reward data yet")
    sys.exit(0)
last_rw = rw[-1]

elapsed = last_rw.wall_time - rw[0].wall_time
rate = last_rw.step / elapsed if elapsed > 0 else 0.0
eta = (TOTAL - last_rw.step) / rate if rate > 0 else 0.0

print(f"run      : {os.path.basename(run.rstrip('/'))}")
print(f"iteration: {last_rw.step} / {TOTAL}  ({100.0 * last_rw.step / TOTAL:.1f}%)")
print(f"speed    : {rate * 60:.1f} it/min   elapsed {elapsed / 3600:.2f} h   ETA {eta / 3600:.2f} h")
print("-" * 62)
print(f"reward   : {last_rw.value:.3f}")
for tag, label in [
    ("Loss/value_function", "value_loss"),
    ("Loss/surrogate", "surrogate "),
    ("Loss/entropy", "entropy   "),
    ("Loss/learning_rate", "lr        "),
    ("Loss/mean_kl_loss", "kl        "),
]:
    v = last(tag)
    if v is not None:
        print(f"{label}: {v:.6g}")
print("-" * 62)
el = last("Train/mean_episode_length")
if el is not None:
    print(f"ep_len   : {el:.0f}")
for tag, label in [
    ("Episode/rew_body_orientation_handstand", "hand_orient"),
    ("Episode/rew_base_height_handstand", "hand_height"),
    ("Episode/rew_gait_handstand", "hand_gait  "),
    ("Episode/rew_stand_still_handstand", "hand_still "),
    ("Episode/rew_com_over_feet_handstand", "hand_com   "),
    ("Episode/rew_tracking_lin_vel", "track_lin  "),
]:
    v = last(tag)
    if v is not None:
        print(f"{label}: {v:.4f}")
