# Inspect the five pre-closure fruit-drop anomalies

On the 4090, activate the existing AM-Bench environment and run:

    cd ~/AMBench/ambench
    git switch intrinsic_coupling
    git pull --ff-only origin intrinsic_coupling
    source ~/AMBench/activate_ambench.sh
    bash scripts/intrinsic_coupling/replay_anomalies.sh isolated

Five archived fixed cases are selected by exact ID. Each new simulation
records actual Isaac RGB from the side scene camera (includes the floor)
and the existing wrist camera, at 30 fps from reset through retain.
The overlay includes simulation time, phase, fruit height in new and
archived trajectories, and measured finger force. Reset-frame force is
a placeholder before the first step. No original result is overwritten.

Per case:
- scene_camera.mp4 and ee_camera.mp4
- diagnosis.json (first preclosure displacement/drop and finger-contact
  timestamps, reset error, original/replay success and reproduction flag)
- replay_trajectory.csv and archived_vs_replay.png

Default output is flight-grasp-error-v3/anomaly-videos/isolated-TIMESTAMP.
The source plan and full archived trajectory files must remain on the
4090. The original run.py and v3 source hashes are untouched. Cameras
and rendering cadence are new, so re-simulation is not original footage.
The isolated sequence replays selected cases in original relative order
but skips intervening cases. A reset bug dependent on previous episodes
might therefore not reproduce.

If necessary, run the original group prefix in original order:
    bash scripts/intrinsic_coupling/replay_anomalies.sh history

For the supplied plan this runs 132 near-fixed and 152 far-fixed
episodes (284 total), only recording the five target cases. Rendering can
still change reproducibility. Optional PAIRED=1 includes five corresponding
floating cases, EE_VIEW=0 records only side view; combine with isolated
first to avoid an unnecessarily large historical prefix.
    PAIRED=1 bash scripts/intrinsic_coupling/replay_anomalies.sh isolated
    EE_VIEW=0 bash scripts/intrinsic_coupling/replay_anomalies.sh isolated

The overlay and archived_vs_replay plot allow distinguishing a falling
fruit during settle from one displaced during approach/closure. No finger
contact before a drop is not proof that another robot link never touched
the fruit. The fixed-joint warning is not itself proof of initialization
failure. These are diagnostic replays, not replacements for the original
statistical trials. Do not discard originals based on replay outcomes.
