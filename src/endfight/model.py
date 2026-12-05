"""Shared visual and player-state encoder for categorical Tianshou PPO."""

import torch
from torch import nn
from tianshou.algorithm.modelfree.ppo import PPO
from tianshou.algorithm.modelfree.reinforce import ProbabilisticActorPolicy
from tianshou.algorithm.optim import AdamOptimizerFactory


class Encoder(nn.Module):
    def __init__(self, channels, state_dim, small=False):
        super().__init__()
        first, last, self.width = (16, 32, 128) if small else (32, 64, 256)
        self.visual = nn.Sequential(
            nn.Conv2d(channels, first, 8, stride=4),
            nn.ReLU(),
            nn.Conv2d(first, last, 4, stride=2),
            nn.ReLU(),
            nn.Conv2d(last, last, 3, stride=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
        )
        self.shared = nn.Sequential(
            nn.Linear(last * 16 + state_dim, self.width), nn.ReLU()
        )

    def forward(self, obs):
        device = self.shared[0].weight.device
        rgb = torch.as_tensor(obs["rgb"], device=device).float() / 255.0
        state = torch.as_tensor(obs["state"], device=device).float()
        return self.shared(torch.cat((self.visual(rgb), state), dim=1))


class Actor(nn.Module):
    def __init__(self, encoder, n_actions):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(encoder.width, n_actions)

    def forward(self, obs, state=None, info=None):
        return self.head(self.encoder(obs)), state


class MixtureActor(nn.Module):
    """A continuous mixture of four categorical action distributions."""

    def __init__(self, encoder, n_actions):
        super().__init__()
        self.encoder = encoder
        self.router = nn.Sequential(
            nn.Linear(encoder.width, 64), nn.ReLU(), nn.Linear(64, 4)
        )
        self.experts = nn.ModuleList(
            nn.Linear(encoder.width, n_actions) for _ in range(4)
        )

    def distribution(self, obs):
        encoded = self.encoder(obs)
        gates = self.router(encoded).log_softmax(dim=-1)
        experts = torch.stack(
            [head(encoded) for head in self.experts], dim=1
        ).log_softmax(dim=-1)
        log_policy = torch.logsumexp(gates.unsqueeze(-1) + experts, dim=1)
        return log_policy, gates.exp()

    def forward(self, obs, state=None, info=None):
        return self.distribution(obs)[0], state


def build_actor(channels, state_dim, n_actions, architecture="dense"):
    if architecture not in {"dense", "moe", "small"}:
        raise ValueError(f"Unknown actor architecture {architecture!r}")
    encoder = Encoder(channels, state_dim, small=architecture == "small")
    return (MixtureActor if architecture == "moe" else Actor)(encoder, n_actions)


def frozen_actor(state, channels, state_dim, n_actions, device):
    actor = build_actor(
        channels, state_dim, n_actions, state["config"].get("architecture", "dense")
    )
    if "actor" in state:
        weights = state["actor"]
    else:
        prefix = "policy.actor."
        weights = {
            k[len(prefix) :]: v
            for k, v in state["algorithm"].items()
            if k.startswith(prefix)
        }
    actor.load_state_dict(weights)
    return actor.to(device).eval().requires_grad_(False)


class Critic(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(256, 1)

    def forward(self, obs):
        return self.head(self.encoder(obs))


def build_ppo(observation_space, action_space, config, device):
    architecture = config.get("architecture", "dense")
    if architecture not in {"dense", "moe"}:
        raise ValueError(f"Unknown PPO architecture {architecture!r}")
    reference = build_actor(
        observation_space["rgb"].shape[0],
        observation_space["state"].shape[0],
        action_space.n,
    )
    critic = Critic(reference.encoder)
    actor = reference
    if architecture == "moe":
        # The paired seed gives both policies the same initial encoder and critic.
        actor = MixtureActor(reference.encoder, action_space.n)
        with torch.no_grad():
            for head in actor.experts:
                head.weight.mul_(0.05).add_(reference.head.weight)
                head.bias.mul_(0.05).add_(reference.head.bias)
    actor.to(device)
    critic.to(device)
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
