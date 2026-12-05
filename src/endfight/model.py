"""Shared visual and player-state encoder for categorical Tianshou PPO."""

import torch
from torch import nn
from tianshou.algorithm.modelfree.ppo import PPO
from tianshou.algorithm.modelfree.reinforce import ProbabilisticActorPolicy
from tianshou.algorithm.optim import AdamOptimizerFactory


class Encoder(nn.Module):
    def __init__(self, channels, state_dim):
        super().__init__()
        self.visual = nn.Sequential(
            nn.Conv2d(channels, 32, 8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
        )
        self.shared = nn.Sequential(nn.Linear(1024 + state_dim, 256), nn.ReLU())

    def forward(self, obs):
        device = self.shared[0].weight.device
        rgb = torch.as_tensor(obs["rgb"], device=device).float() / 255.0
        state = torch.as_tensor(obs["state"], device=device).float()
        return self.shared(torch.cat((self.visual(rgb), state), dim=1))


class Actor(nn.Module):
    def __init__(self, encoder, n_actions):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(256, n_actions)

    def forward(self, obs, state=None, info=None):
        return self.head(self.encoder(obs)), state


class Critic(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(256, 1)

    def forward(self, obs):
        return self.head(self.encoder(obs))


def build_ppo(observation_space, action_space, config, device):
    encoder = Encoder(
        observation_space["rgb"].shape[0], observation_space["state"].shape[0]
    )
    actor = Actor(encoder, action_space.n).to(device)
    critic = Critic(encoder).to(device)
    policy = ProbabilisticActorPolicy(
        actor=actor,
        dist_fn=lambda logits: torch.distributions.Categorical(logits=logits),
        action_space=action_space,
        observation_space=observation_space,
        deterministic_eval=True,
        action_scaling=False,
        action_bound_method=None,
    )
    return PPO(
        policy=policy,
        critic=critic,
        optim=AdamOptimizerFactory(lr=config["lr"]),
        max_batchsize=config["batch_size"],
        advantage_normalization=True,
        return_scaling=False,
        **{
            k: config[k]
            for k in (
                "gamma",
                "gae_lambda",
                "eps_clip",
                "vf_coef",
                "ent_coef",
                "max_grad_norm",
            )
        },
    )


@torch.no_grad()
def choose_action(algorithm, observation, greedy=False):
    batched = {key: value[None] for key, value in observation.items()}
    logits, _ = algorithm.policy.actor(batched)
    return int(
        logits.argmax(1).item()
        if greedy
        else algorithm.policy.dist_fn(logits).sample().item()
    )
