from collections.abc import Sequence

import torch
from isaaclab.managers.reward_manager import RewardManager


class MultiRewardManager(RewardManager):
    """A reward manager with support for dynamic reward term grouping.

    Overrides the `compute` method to return a tensor where the first column is the
    sum of all ungrouped terms, and each subsequent column corresponds to the sum
    of terms in a specified group.
    """

    def __init__(self, cfg: object, env):
        super().__init__(cfg, env)

    def compute(self, dt: float, *groups: Sequence[str]) -> torch.Tensor:
        """Computes and groups the reward signals based on the specified groupings.

        Args:
            dt: The simulation timestep of the environment.
            *groups: Zero or more sequences of reward term names. Each sequence
                defines a group to be summed together.

        Returns:
            A tensor of shape (num_envs, K), where K = 1 + len(groups). The first
            column contains the sum of all ungrouped reward terms, while the
            subsequent columns contain the sum for each specified group.

        Examples:
            `compute(dt)`: Returns `[N, 1]` with the total reward.
            `compute(dt, ["A"])`: Returns `[N, 2]` with `[others, A]`.
            `compute(dt, ["A", "B"])`: Returns `[N, 2]` with `[others, A+B]`.
            `compute(dt, ["A"], ["B"])`: Returns `[N, 3]` with `[others, A, B]`.
        """

        term_values: dict[str, torch.Tensor] = {}
        for term_idx, (name, term_cfg) in enumerate(zip(self._term_names, self._term_cfgs)):
            if term_cfg.weight == 0.0:
                self._step_reward[:, term_idx] = 0.0
                continue
            value = term_cfg.func(self._env, **term_cfg.params) * term_cfg.weight * dt
            term_values[name] = value
            self._episode_sums[name] += value
            self._step_reward[:, term_idx] = value / dt

        grouped_term_names = {term_name for group in groups for term_name in group}

        output_columns = []
        base_reward = torch.zeros(self.num_envs, device=self.device)
        for name, value in term_values.items():
            if name not in grouped_term_names:
                base_reward += value
        output_columns.append(base_reward)

        for group in groups:
            group_reward = torch.zeros(self.num_envs, device=self.device)
            for term_name in group:
                if term_name in term_values:
                    group_reward += term_values[term_name]
            output_columns.append(group_reward)

        return torch.stack(output_columns, dim=1)
