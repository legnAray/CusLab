from typing import TYPE_CHECKING

from CusLab.envs.adapters.unified_vec_env import UnifiedVecEnv

if TYPE_CHECKING:
    from CusLab.envs.b2 import B2BaseEnv, B2BaseEnvCusrlCfg


class TaskRegistry:
    def __init__(self):
        self.task_classes = {}
        self.env_cfgs = {}
        self.rslrl_cfgs = {}
        self.cusrl_cfgs = {}

    def register(
        self,
        name: str,
        task_class: UnifiedVecEnv,
        env_cfg: "B2BaseEnv",
        rslrl_cfg: None,
        cusrl_cfg: "B2BaseEnvCusrlCfg",
    ):
        self.task_classes[name] = task_class
        self.env_cfgs[name] = env_cfg
        self.rslrl_cfgs[name] = rslrl_cfg
        self.cusrl_cfgs[name] = cusrl_cfg

    def get_task_class(self, name: str) -> UnifiedVecEnv:
        return self.task_classes[name]

    def get_cfgs(self, name) -> tuple["B2BaseEnv", None, "B2BaseEnvCusrlCfg"]:
        env_cfg = self.env_cfgs[name]
        rslrl_cfg = self.rslrl_cfgs[name]
        cusrl_cfg = self.cusrl_cfgs[name]
        return env_cfg, rslrl_cfg, cusrl_cfg


# make global task registry
task_registry = TaskRegistry()
