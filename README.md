# MuJoCo arm: learning reinforcement learning

A step-by-step robotics reinforcement learning project using Gymnasium Reacher-v5.

## Current progress

`random_arm.py` moves a two-joint arm using random actions and prints its observation and action spaces. No training has been added yet.

## Run on Windows PowerShell

Tested setup: Python 3.13.13 and Gymnasium 1.4.0.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe random_arm.py
```

## Planned learning steps

- Understand observations, actions, rewards, and episodes.
- Train with PPO using Stable-Baselines3.
- Compare the trained policy against random actions.
- Experiment with motor-effort penalties and observation noise.
