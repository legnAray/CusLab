from collections.abc import Sequence

from isaaclab.sensors.ray_caster import RayCaster, RayCasterCfg
from isaaclab.utils import configclass


class MyRayCaster(RayCaster):
    def reset(self, env_ids: Sequence[int] | None = None):
        super().reset(env_ids)
        if env_ids is None:
            env_ids = slice(None)
        # resample the drift (especially the z component)
        self.drift[env_ids, 0] = self.drift[env_ids, 0].uniform_(*self.cfg.drift_range)
        self.drift[env_ids, 1] = self.drift[env_ids, 1].uniform_(*self.cfg.drift_range)
        self.drift[env_ids, 2] = self.drift[env_ids, 2].uniform_(
            *(self.cfg.drift_range[0] * 0.1, self.cfg.drift_range[1] * 0.1)
        )


@configclass
class MyRayCasterCfg(RayCasterCfg):

    class_type: type = MyRayCaster
