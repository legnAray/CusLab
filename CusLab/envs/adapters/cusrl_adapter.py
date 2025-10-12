from typing import Optional

from cusrl.template import Environment
from cusrl.utils.typing import ArrayType, Slice

from CusLab.envs.adapters.unified_vec_env import UnifiedVecEnv


class CusrlAdapter(Environment):
    def __init__(self, unified_env: UnifiedVecEnv):
        self.env = unified_env

        super().__init__(
            num_instances=self.env.num_envs,
            observation_dim=self.env.observation_dim,
            action_dim=self.env.action_dim,
            state_dim=self.env.state_dim,
            **self.env.spec_config,
        )
        self.device = self.env.device

    def reset(self, *, indices: Optional[ArrayType | Slice] = None) -> tuple:
        obs, state, info = self.env.reset(env_ids=indices)
        return obs, state, {}

    def step(self, action: ArrayType) -> tuple:
        obs, state, rewards, terminated, truncated, info = self.env.step(action)
        return obs, state, rewards, terminated, truncated, {}

    def get_metrics(self) -> dict[str, float]:
        return self.env.get_metrics()

    def state_dict(self) -> dict[str, ArrayType]:
        return {}

    def load_state_dict(self, state_dict: dict[str, ArrayType]):
        pass
