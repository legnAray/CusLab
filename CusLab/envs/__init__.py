from CusLab.envs.aliengo import (
    AliengoBaseEnv,
    AliengoBaseEnvCfg,
    AliengoBaseEnvCusrlCfg,
)
from CusLab.envs.b2 import (
    B2BaseEnv,
    B2BaseEnvCfg,
    B2BaseEnvCusrlCfg,
    B2HeightmapEnv,
    B2HeightmapEnvCfg,
    B2HeightmapEnvCusrlAttnCfg,
    B2HeightmapEnvCusrlCfg,
)
from CusLab.envs.g1 import (
    G1BaseEnv,
    G1BaseEnvCfg,
    G1BaseEnvCusrlCfg,
    G1BydmimicEnv,
    G1BydmimicEnvCfg,
    G1BydmimicEnvCusrlCfg,
)
from CusLab.envs.go2 import Go2BaseEnv, Go2BaseEnvCfg, Go2BaseEnvCusrlCfg
from CusLab.utils.task_registry import task_registry

task_registry.register("aliengo_base", AliengoBaseEnv, AliengoBaseEnvCfg(), None, AliengoBaseEnvCusrlCfg())

task_registry.register("b2_base", B2BaseEnv, B2BaseEnvCfg(), None, B2BaseEnvCusrlCfg())
task_registry.register("b2_heightmap", B2HeightmapEnv, B2HeightmapEnvCfg(), None, B2HeightmapEnvCusrlCfg())
task_registry.register("b2_heightmap_attn", B2HeightmapEnv, B2HeightmapEnvCfg(), None, B2HeightmapEnvCusrlAttnCfg())

task_registry.register("g1_base", G1BaseEnv, G1BaseEnvCfg(), None, G1BaseEnvCusrlCfg())
task_registry.register("g1_bydmimic", G1BydmimicEnv, G1BydmimicEnvCfg(), None, G1BydmimicEnvCusrlCfg())

task_registry.register("go2_base", Go2BaseEnv, Go2BaseEnvCfg(), None, Go2BaseEnvCusrlCfg())
