from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Sequence, Tuple, TypeAlias, TypeVar

import numpy as np
import torch

ArrayType: TypeAlias = torch.Tensor | np.ndarray


class UnifiedVecEnv(ABC):
    def __init__(self, num_envs: int, action_dim: int, device: str, **kwargs):
        self.num_envs = num_envs
        self.action_dim = action_dim
        self.device = torch.device(device)
        self.spec_config = kwargs
        self.autoreset = self.spec_config.get("autoreset", False)
        self.max_episode_length = self.spec_config.get("max_episode_length", 1000)
        self.timestep = self.spec_config.get("timestep", None)

        self._obs_buf: Optional[torch.Tensor] = None
        self._state_buf: Optional[torch.Tensor] = None

    @property
    @abstractmethod
    def observation_dim(self) -> int:
        """The dimension of the observation space."""
        raise NotImplementedError

    @property
    @abstractmethod
    def state_dim(self) -> int:
        """The dimension of the state space (can be the same as observation_dim)."""
        raise NotImplementedError

    def _init_buffers_if_needed(self):
        if self._obs_buf is None:
            self._obs_buf = torch.zeros(
                (self.num_envs, self.observation_dim),
                device=self.device,
                dtype=torch.float32,
            )
            self._state_buf = torch.zeros((self.num_envs, self.state_dim), device=self.device, dtype=torch.float32)
            print(f"--- Buffers initialized with obs_dim={self.observation_dim}, state_dim={self.state_dim} ---")
        return

    @abstractmethod
    def _reset_internal(self, env_ids: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        raise NotImplementedError

    @abstractmethod
    def _step_internal(self, actions: torch.Tensor) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Dict[str, Any],
    ]:
        raise NotImplementedError

    def reset(self, env_ids: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        self._init_buffers_if_needed()
        obs, state, info = self._reset_internal(env_ids)

        indices = slice(None) if env_ids is None else env_ids

        if obs.shape[0] == self.num_envs:
            self._obs_buf[:] = obs
        else:
            self._obs_buf[indices] = obs
        if state is not None:
            if state.shape[0] == self.num_envs:
                self._state_buf[:] = state
            else:
                self._state_buf[indices] = state

        return self._obs_buf.clone(), self._state_buf.clone(), info

    def step(self, actions: torch.Tensor) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Dict[str, Any],
    ]:
        self._init_buffers_if_needed()
        obs, state, rewards, terminated, truncated, info = self._step_internal(actions)
        if self.autoreset:
            reset_env_ids = (terminated.squeeze(-1) | truncated.squeeze(-1)).nonzero(as_tuple=False).flatten()
            if len(reset_env_ids) > 0:
                reset_obs, reset_state, reset_info = self._reset_internal(reset_env_ids)
                obs[reset_env_ids] = reset_obs
                state[reset_env_ids] = reset_state
                info.update(reset_info)

        self._obs_buf[:] = obs
        self._state_buf[:] = state
        return obs, state, rewards, terminated, truncated, info

    @abstractmethod
    def get_observations(self) -> Tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    @abstractmethod
    def get_metrics(self) -> dict[str, float]:
        raise NotImplementedError

    def state_dict(self) -> dict[str, ArrayType]:
        return {}

    def load_state_dict(self, state_dict: dict[str, ArrayType]):
        pass
