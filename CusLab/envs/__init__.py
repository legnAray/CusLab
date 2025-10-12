# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
# Original code is licensed under BSD-3-Clause.
#
# Copyright (c) 2025-2026, The Legged Lab Project Developers.
# All rights reserved.
# Modifications are licensed under BSD-3-Clause.
#
# This file contains code derived from Isaac Lab Project (BSD-3-Clause license)
# with modifications by Legged Lab Project (BSD-3-Clause license).

from CusLab.envs.b2_base.b2_base_env import B2BaseEnv
from CusLab.envs.b2_base.b2_base_env_cfg import B2BaseEnvCfg, B2BaseEnvCusrlCfg
from CusLab.envs.g1_base.g1_base_env import G1BaseEnv
from CusLab.envs.g1_base.g1_base_env_cfg import G1BaseEnvCfg, G1BaseEnvCusrlCfg
from CusLab.utils.task_registry import task_registry

task_registry.register("g1_base", G1BaseEnv, G1BaseEnvCfg(), None, G1BaseEnvCusrlCfg())
task_registry.register("b2_base", B2BaseEnv, B2BaseEnvCfg(), None, B2BaseEnvCusrlCfg())
