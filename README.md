# MuJoCo arm: learning reinforcement learning

A step-by-step robotics reinforcement learning project using Gymnasium Reacher-v5 and Stable-Baselines3 PPO. A two-joint arm learns to move its fingertip toward a target while paying a penalty for motor commands.

## Setup on Windows PowerShell

Used with Python 3.13.13, Gymnasium 1.4.0, and Stable-Baselines3 2.9.0.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run the following commands from the project folder with the virtual environment active, or replace `python` with `.\.venv\Scripts\python.exe`.
## Demonstration

![PPO holding-policy reaching the Reacher target](demo.gif)
## Scripts and run order

| Command | Purpose |
| --- | --- |
| `python random_arm.py` | Display random actions, observations, and first-step reward components |
| `python train_arm.py` | Train PPO from scratch for 20,480 steps; save `ppo_reacher.zip` |
| `python continue_arm.py` | Resume that model to 120,832 total steps; save `ppo_reacher_longer.zip` |
| `python train_low_effort.py` | Train a fresh policy for 120,832 steps with motor penalty weight 0.1; save `ppo_reacher_low_effort.zip` |
| `python train_holding.py` | Continue the 500k backup with a near-target holding reward; save `ppo_reacher_holding.zip` |
| `python record_demo.py` | Record `demo.gif` from the holding-policy model |
| `python compare_arm.py` | Compare random actions and all saved policies |
| `python watch_arm.py` | Display the holding-policy model over ten episodes |
| `python noise_arm.py` | Test the holding policy with noisy fingertip-offset measurements |
| `python ablation_arm.py` | Test the holding policy with fingertip offsets or joint speeds replaced by zero observations |
| `python evaluate_reaching.py --max-steps 50` | Measure reaching over 100 standard episodes |
| `python evaluate_reaching.py --max-steps 200` | Measure reaching over 100 longer episodes |

The training scripts use seed 42 and CPU execution, except where the continuation script resumes the saved learner's existing training state. Each episode lasts 50 steps. PPO collects batches of 2,048 steps, so the initial 20,000-step request runs to 20,480 steps. Evaluation never updates the policy.

Model ZIP files and the virtual environment are excluded from Git. Train the models in the order above before running comparison, watching, or noise evaluation. Re-running a training script overwrites its corresponding model file.

## Evaluation checkpoint

Ten episodes per controller, using matching environment seeds 1000 through 1009. Random actions use action-space seed 12345; PPO uses deterministic prediction. Every controller is scored with motor penalty weight 1.0 during evaluation, regardless of its training reward.

| Controller | Mean episode return | Mean fingertip distance (cm) | Mean squared-command sum |
| --- | ---: | ---: | ---: |
| Random | -42.804 | 21.43 | 0.6417 |
| PPO, first run | -14.246 | 19.14 | 0.0935 |
| PPO, longer run | -7.822 | 15.22 | 0.0043 |
| PPO, 500k steps | -4.861 | 9.10 | 0.0062 |
| PPO, holding reward | -4.734 | 8.58 | 0.0088 |
| PPO, lower motor penalty | -64.351 | 16.93 | 1.1177 |

Distance is averaged over all post-action steps, rather than only at episode end. The squared-command sum is `action[0]**2 + action[1]**2`; it measures command size, not physical energy. Continuing the original-penalty policy from 120k to 500k total steps improved mean fingertip distance substantially in this experiment. The lower-penalty policy used stronger commands and visibly spun rapidly, without improving average distance over the longer original-penalty policies.

## Observation-noise checkpoint

The holding-reward model was evaluated without retraining. Independent zero-mean Gaussian noise was added only to observation indices 8 and 9 (fingertip minus target, in metres). All other observations stayed accurate. Distances were measured from the uncorrupted observations. Noise generators use seeds 2000 through 2009, and each noise level uses the same ten environment seeds.

| Noise standard deviation per axis | Mean return | Mean true distance (cm) |
| --- | ---: | ---: |
| 0 cm | -4.734 | 8.58 |
| 1 cm | -4.707 | 8.51 |
| 3 cm | -4.640 | 8.33 |

These noise levels had little effect in this small test. The differences are too small to establish robustness or conclude that sensor noise improves reaching.

## Observation ablation checkpoint

The holding-reward model was evaluated over ten episodes under three observation conditions. Replacing fingertip-offset readings with zeros reduced performance, while replacing joint-speed readings with zeros caused substantially more degradation.

| Observation condition | Mean return | Mean true fingertip distance |
| --- | ---: | ---: |
| Accurate observations | -4.734 | 8.58 cm |
| Fingertip offsets set to zero | -5.487 | 10.35 cm |
| Joint speeds set to zero | -10.132 | 17.50 cm |

## 100-episode reaching checkpoint

The longer original-penalty model was evaluated over 100 episodes for each episode duration. Reaching within 3 cm was counted when the post-action fingertip distance reached that threshold at least once. Holding was counted when the final ten post-action steps were all within 3 cm.

| Episode duration | Mean final distance | Reached 3 cm at least once | Held 3 cm for final 10 steps | Mean final joint-speed norm |
| --- | ---: | ---: | ---: | ---: |
| 50 steps / 1 second, 120k model | 10.50 cm | 10/100 | 2/100 | 0.927 rad/s |
| 200 steps / 4 seconds, 120k model | 10.77 cm | 18/100 | 6/100 | 0.129 rad/s |
| 50 steps / 1 second, 500k model | 5.63 cm | 22/100 | 16/100 | 0.714 rad/s |
| 200 steps / 4 seconds, 500k model | 7.46 cm | 46/100 | 14/100 | 0.878 rad/s |
| 50 steps / 1 second, holding model | 4.88 cm | 63/100 | 37/100 | 0.937 rad/s |
| 200 steps / 4 seconds, holding model | 8.56 cm | 68/100 | 26/100 | 1.514 rad/s |

## Limits and next step

These are exploratory results from one training seed per setting and ten evaluation starts, without confidence intervals. The original-penalty model was trained in two sessions, while the lower-penalty model was trained continuously; this also limits attributing differences solely to the reward weight. Installed dependency versions, hardware, and random-number state can affect reproduction.

The observation-ablation and 100-episode checks were exploratory tests of one saved policy and seed range. They do not establish statistical robustness or generalize to different targets, policies, or sensor failures. The 500k holding checkpoint improved the 50-step result substantially: it reached within 3 cm in 63/100 episodes and held within 3 cm for the final 10 steps in 37/100 episodes. The 200-step holding result reached the threshold in 68/100 episodes, while holding for the final 10 steps in 26/100.
