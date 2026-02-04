from collections.abc import Sequence

from isaaclab.sensors.ray_caster import RayCaster, RayCasterCfg
from isaaclab.utils import configclass


class MyRayCaster(RayCaster):
    def reset(self, env_ids: Sequence[int] | None = None):
        super().reset(env_ids)
        if env_ids is None:
            env_ids = slice(None)
        # resample the drift with optional per-axis ranges
        if self.cfg.ray_cast_drift_range is not None:
            drift_range = self.cfg.ray_cast_drift_range
            self.drift[env_ids, 0] = self.drift[env_ids, 0].uniform_(*drift_range.get("x", self.cfg.drift_range))
            self.drift[env_ids, 1] = self.drift[env_ids, 1].uniform_(*drift_range.get("y", self.cfg.drift_range))
            self.drift[env_ids, 2] = self.drift[env_ids, 2].uniform_(*drift_range.get("z", self.cfg.drift_range))
        else:
            self.drift[env_ids, 0] = self.drift[env_ids, 0].uniform_(*self.cfg.drift_range)
            self.drift[env_ids, 1] = self.drift[env_ids, 1].uniform_(*self.cfg.drift_range)
            self.drift[env_ids, 2] = self.drift[env_ids, 2].uniform_(
                *(self.cfg.drift_range[0] * 0.1, self.cfg.drift_range[1] * 0.1)
            )


@configclass
class MyRayCasterCfg(RayCasterCfg):

    class_type: type = MyRayCaster
    ray_cast_drift_range: dict[str, tuple[float, float]] | None = None
