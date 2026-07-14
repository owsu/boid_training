"""
train_cohesion.py
------------------
Trains a small flocking-cohesion policy with A2C in PyTorch, matching the
sketch in the notes:

  obs  = own velocity (vx,vy,vz)
       + relative position to the K nearest neighbours, sorted by distance
       + relative position to a moving "leader" point
  act  = rotation delta (rx,ry,rz) applied to heading + speed up/slow down

Two actor heads are trained jointly and mixed at a fixed ratio:
  - shared_actor      : one set of weights, 20% of the final action
  - individual_actor   : one set of weights, 80% of the final action
(both are "shared across boids" in the parameter-sharing sense — see the
README section printed at the bottom of this file for why 250 fully
separate per-boid networks isn't the practical reading of "individual".)

Reward is a bell-curve around an ideal spacing d0: reward is high when a
boid's nearest neighbours are "close" (near d0), and drops off both when
neighbours are too far AND when they are too close (crowding), exactly the
"R up = close, R down = far or too close" note.

Output: cohesion_weights.json — plain weight/bias arrays, no torch/tf
required to read them, so the browser side (TensorFlow.js) just has to
build a matching MLP and load the numbers in.
"""

import json
import math
import time


import torch

print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0))
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)

# ----------------------------------------------------------------------
# Environment / task constants (kept close to the existing three.js sim)
# ----------------------------------------------------------------------
N          = 40      # number of boids during training
K          = 5        # nearest neighbours observed
BOUNDS     = 15.0     # matches flockParams.BOUNDS
MIN_Y      = 2.0
D0         = 2.5      # ideal neighbour spacing (reward peak)
SIGMA      = 1.2       # width of the reward bell curve
SEP_RADIUS = 1.2       # hard "too close" zone, extra penalty inside this
MIN_SPEED  = 0.02
MAX_SPEED  = 0.12
ROT_SCALE  = 0.30      # how much one action step can turn the heading
ACCEL_SCALE = 0.01     # how much one action step can change speed
MIX_SHARED = 0.20      # weight of the shared actor in the final action
MIX_INDIV  = 0.80      # weight of the individual actor in the final action

EPISODES   = 500
EP_LEN     = 60
GAMMA      = 0.95
LR         = 5e-4
ENTROPY_COEF = 0.001
LOG_STD_START = -0.5   # wide exploration early
LOG_STD_END   = -1.6   # narrower, more exploit, by the end

OBS_DIM = 3 + 3 * K + 3   # own vel + K neighbour offsets + leader offset
ACT_DIM = 4               # rx, ry, rz, speed_delta

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ----------------------------------------------------------------------
# Actor / critic networks
# ----------------------------------------------------------------------
class Actor(nn.Module):
    def __init__(self, obs_dim=OBS_DIM, act_dim=ACT_DIM, hidden=64):
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, act_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return torch.tanh(self.fc3(x))   # bounded action in [-1, 1]


class Critic(nn.Module):
    def __init__(self, obs_dim=OBS_DIM, hidden=64):
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x).squeeze(-1)


shared_actor = Actor().to(device)
indiv_actor  = Actor().to(device)
critic       = Critic().to(device)

params = list(shared_actor.parameters()) + list(indiv_actor.parameters()) + list(critic.parameters())
optim  = torch.optim.Adam(params, lr=LR)


# ----------------------------------------------------------------------
# Vectorized boid environment (all N boids stepped together on the GPU/CPU)
# ----------------------------------------------------------------------
def reset_env():
    positions = torch.empty(N, 3).uniform_(-1, 1)
    positions[:, 0] *= 10
    positions[:, 2] *= 10
    positions[:, 1] = torch.empty(N).uniform_(MIN_Y, MIN_Y + 5)
    velocities = torch.empty(N, 3).uniform_(-0.05, 0.05)
    return positions, velocities


def leader_position(t):
    # slow circle, matches "add leader positions" note
    ang = t * 0.05
    return torch.tensor(
        [6.0 * math.cos(ang), 6.0, 6.0 * math.sin(ang)],
        device=device
    )


def compute_obs(positions, velocities, leader_pos):
    diff = positions.unsqueeze(1) - positions.unsqueeze(0)          # (N,N,3)
    dist = diff.norm(dim=-1)
    dist = dist + torch.eye(N, device=device) * 1e6                                 # ignore self
    knn_dist, knn_idx = torch.topk(dist, K, largest=False, dim=1)    # (N,K)
    neighbour_pos = positions[knn_idx]                               # (N,K,3)
    rel_pos = neighbour_pos - positions.unsqueeze(1)                 # (N,K,3)
    leader_rel = leader_pos.unsqueeze(0) - positions                 # (N,3)
    obs = torch.cat([velocities, rel_pos.reshape(N, -1), leader_rel], dim=-1)
    return obs, knn_dist


def step_env(positions, velocities, action):
    speed = velocities.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    direction = velocities / speed

    rot_delta = action[:, 0:3] * ROT_SCALE
    new_dir = direction + rot_delta
    new_dir = new_dir / new_dir.norm(dim=-1, keepdim=True).clamp_min(1e-6)

    speed_delta = action[:, 3:4] * ACCEL_SCALE
    new_speed = (speed + speed_delta).clamp(MIN_SPEED, MAX_SPEED)

    velocities = new_dir * new_speed
    positions = positions + velocities

    # bounds, same reflect-and-clamp behaviour as the JS sim
    below_min_x = positions[:, 0] < -BOUNDS
    above_max_x = positions[:, 0] > BOUNDS
    below_min_z = positions[:, 2] < -BOUNDS
    above_max_z = positions[:, 2] > BOUNDS
    below_min_y = positions[:, 1] < MIN_Y
    above_max_y = positions[:, 1] > BOUNDS

    positions = torch.empty(N, 3, device=device).uniform_(-1, 1)
    positions[:, 0] *= 10
    positions[:, 2] *= 10
    positions[:, 1] = torch.empty(N, device=device).uniform_(MIN_Y, MIN_Y + 5)

    velocities = torch.empty(N, 3, device=device).uniform_(-0.05, 0.05)

    return positions, velocities


def compute_reward(knn_dist):
    bell = torch.exp(-((knn_dist - D0) ** 2) / (2 * SIGMA ** 2))     # (N,K) peaks at d0
    cohesion = bell.mean(dim=1)
    too_close = F.relu(SEP_RADIUS - knn_dist).mean(dim=1)
    reward = cohesion - 1.5 * too_close
    return reward


# ----------------------------------------------------------------------
# Training loop (A2C, full-episode returns)
# ----------------------------------------------------------------------
def run_episode(log_std):
    positions, velocities = reset_env()
    log_probs, values, rewards, entropies = [], [], [], []

    for t in range(EP_LEN):
        leader_pos = leader_position(t)
        obs, knn_dist = compute_obs(positions, velocities, leader_pos)

        mean_action = MIX_SHARED * shared_actor(obs) + MIX_INDIV * indiv_actor(obs)
        std = torch.full_like(mean_action, math.exp(log_std))
        dist = torch.distributions.Normal(mean_action, std)
        action = dist.rsample().clamp(-1.5, 1.5)
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)

        value = critic(obs)

        # environment dynamics are not differentiated through (this is
        # policy-gradient A2C, not a differentiable simulator) — detach
        # before stepping so autograd's graph doesn't grow across time.
        positions, velocities = step_env(positions.detach(), velocities.detach(), action.detach())
        reward = compute_reward(knn_dist)

        log_probs.append(log_prob)
        values.append(value)
        rewards.append(reward)
        entropies.append(entropy)

    return (torch.stack(log_probs), torch.stack(values),
            torch.stack(rewards), torch.stack(entropies))


def train():
    start = time.time()
    reward_history = []
    for ep in range(1, EPISODES + 1):
        # anneal exploration: wide early, narrow later
        progress = ep / EPISODES
        log_std = LOG_STD_START + (LOG_STD_END - LOG_STD_START) * progress

        log_probs, values, rewards, entropies = run_episode(log_std)   # (T, N)

        # discounted returns per boid, computed backwards through time
        returns = torch.zeros_like(rewards)
        running = torch.zeros(N, device=device)
        for t in reversed(range(EP_LEN)):
            running = rewards[t] + GAMMA * running
            returns[t] = running

        advantage = (returns - values).detach()
        advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-6)

        actor_loss = -(log_probs * advantage).mean() - ENTROPY_COEF * entropies.mean()
        critic_loss = F.mse_loss(values, returns)
        loss = actor_loss + 0.5 * critic_loss

        optim.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optim.step()

        if ep % 20 == 0 or ep == 1:
            avg_r = rewards.mean().item()
            reward_history.append(avg_r)
            print(f"ep {ep:4d}/{EPISODES}  avg_reward {avg_r:.4f}  "
                  f"actor_loss {actor_loss.item():.4f}  critic_loss {critic_loss.item():.4f}  "
                  f"({time.time() - start:.1f}s)")

    print(f"training done in {time.time() - start:.1f}s")
    first_half = sum(reward_history[:len(reward_history)//4]) / max(1, len(reward_history)//4)
    last_half = sum(reward_history[-len(reward_history)//4:]) / max(1, len(reward_history)//4)
    print(f"avg reward first 25% of training: {first_half:.4f}")
    print(f"avg reward last  25% of training: {last_half:.4f}")


# ----------------------------------------------------------------------
# Export: dump the two actor nets (not the critic — inference-only) to a
# plain JSON file that a browser can read with zero ML libraries needed
# beyond a tiny matmul, or straight into TensorFlow.js Sequential models.
# ----------------------------------------------------------------------
def export_weights(path="cohesion_weights.json"):
    def dump(net):
        layers = []
        for layer in [net.fc1, net.fc2, net.fc3]:
            layers.append({
                "w": layer.weight.detach().cpu().numpy().tolist(),   # (out, in)
                "b": layer.bias.detach().cpu().numpy().tolist(),     # (out,)
            })
        return layers

    payload = {
        "meta": {
            "k_neighbors": K,
            "obs_dim": OBS_DIM,
            "act_dim": ACT_DIM,
            "mix_shared": MIX_SHARED,
            "mix_individual": MIX_INDIV,
            "rot_scale": ROT_SCALE,
            "accel_scale": ACCEL_SCALE,
            "min_speed": MIN_SPEED,
            "max_speed": MAX_SPEED,
            "bounds": BOUNDS,
            "min_y": MIN_Y,
            "activation_hidden": "relu",
            "activation_output": "tanh",
        },
        "shared_actor": dump(shared_actor),
        "individual_actor": dump(indiv_actor),
    }
    with open(path, "w") as f:
        json.dump(payload, f, separators=(",", ":"))
    print(f"wrote {path}")


if __name__ == "__main__":
    train()
    export_weights()