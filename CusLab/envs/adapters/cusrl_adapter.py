import torch
from cusrl.template import Environment
from cusrl.utils.typing import ArrayType, Slice

from CusLab.envs.adapters.unified_vec_env import UnifiedVecEnv


class CusrlAdapter(Environment):
    def __init__(self, unified_env: UnifiedVecEnv):
        self.env = unified_env
        spec_config = dict(self.env.spec_config)
        spec_config.setdefault("final_state_is_missing", True)
        super().__init__(
            num_instances=self.env.num_envs,
            observation_dim=self.env.observation_dim,
            action_dim=self.env.action_dim,
            state_dim=self.env.state_dim,
            **spec_config,
        )
        self.device = self.env.device

    def reset(self, *, indices: ArrayType | Slice | None = None) -> tuple:
        if indices is None:
            obs, state, info = self.env.reset()
            self.env.episode_length_buf.random_(int(self.env.max_episode_length))
        else:
            if isinstance(indices, slice):
                indices = torch.arange(self.env.num_envs, device=self.device)[indices]
            if not isinstance(indices, torch.Tensor):
                indices = torch.as_tensor(indices, device=self.device)
            if indices.dtype == torch.bool:
                indices = indices.nonzero(as_tuple=False).flatten()
            env_ids = indices.to(device=self.device, dtype=torch.long)
            obs, state, info = self.env._reset_internal(env_ids)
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
