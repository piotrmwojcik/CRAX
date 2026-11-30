"""Reward CPPO: PPO whose advantages come from a contrastive (InfoNCE) critic.

  - networks: actor, phi(s, a) and psi(s_f) encoders
  - kernel: geometric future sampling and self-normalised kernel Q
  - train: training loop with the standard CRAX train() interface
"""

from training.agents.reward_cppo.train import train
from training.agents.reward_cppo import kernel, networks

__all__ = ['train', 'kernel', 'networks']
