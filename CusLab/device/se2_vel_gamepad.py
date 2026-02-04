import weakref
from collections.abc import Callable
from dataclasses import dataclass

import carb
import carb.input
import numpy as np
import omni
import torch
from isaaclab.devices.device_base import DeviceBase


@dataclass
class Se2VelGamepadCfg:
    v_x_range: tuple = (1.0, 1.0)
    v_y_range: tuple = (1.0, 1.0)
    omega_z_range: tuple = (1.0, 1.0)
    dead_zone: float = 0.01
    sim_device: str | torch.device = "cpu"


class Se2VelGamepad(DeviceBase):
    def __init__(
        self,
        cfg: Se2VelGamepadCfg,
    ):
        super().__init__()  # no retargeter for now
        carb_settings_iface = carb.settings.get_settings()
        carb_settings_iface.set_bool("/persistent/app/omniverse/gamepadCameraControl", False)
        self.v_x_range = cfg.v_x_range
        self.v_y_range = cfg.v_y_range
        self.omega_z_range = cfg.omega_z_range
        self.dead_zone = cfg.dead_zone
        self._sim_device = torch.device(cfg.sim_device)
        self._appwindow = omni.appwindow.get_default_app_window()
        self._input = carb.input.acquire_input_interface()
        self._gamepad = self._appwindow.get_gamepad(0)
        self._gamepad_sub = self._input.subscribe_to_gamepad_events(
            self._gamepad,
            lambda event, *args, obj=weakref.proxy(self): obj._on_gamepad_event(event, *args),
        )
        self._create_key_bindings()
        self._base_command_raw = np.zeros([2, 3])
        self._additional_callbacks = dict()

    def __del__(self):
        if hasattr(self, "_input") and self._gamepad_sub is not None:
            self._input.unsubscribe_to_gamepad_events(self._gamepad, self._gamepad_sub)
            self._gamepad_sub = None

    def __str__(self) -> str:
        msg = f"Gamepad Controller for SE(2): {self.__class__.__name__}\n"
        msg += f"\tDevice name: {self._input.get_gamepad_name(self._gamepad)}\n"
        msg += "\t----------------------------------------------\n"
        msg += "\tMove in X-Y plane: left stick\n"
        msg += "\tRotate in Z-axis: right stick\n"
        return msg

    def reset(self):
        # default flags
        self._base_command_raw.fill(0.0)

    def add_callback(self, key: carb.input.GamepadInput, func: Callable):
        self._additional_callbacks[key] = func

    def advance(self) -> torch.Tensor:
        numpy_result = self._resolve_command_buffer(self._base_command_raw)
        return torch.tensor(numpy_result, dtype=torch.float32, device=self._sim_device)

    def _on_gamepad_event(self, event: carb.input.GamepadEvent, *args, **kwargs):
        cur_val = event.value
        if abs(cur_val) < self.dead_zone:
            cur_val = 0
        if event.input in self._INPUT_STICK_VALUE_MAPPING:
            direction, axis, value = self._INPUT_STICK_VALUE_MAPPING[event.input]
            self._base_command_raw[direction, axis] = value * cur_val
        if event.input in self._additional_callbacks:
            self._additional_callbacks[event.input]()
        return True

    def _create_key_bindings(self):
        self._INPUT_STICK_VALUE_MAPPING = {
            carb.input.GamepadInput.LEFT_STICK_UP: (0, 0, abs(self.v_x_range[1])),
            carb.input.GamepadInput.LEFT_STICK_DOWN: (1, 0, abs(self.v_x_range[0])),
            carb.input.GamepadInput.LEFT_STICK_LEFT: (0, 1, abs(self.v_y_range[0])),
            carb.input.GamepadInput.LEFT_STICK_RIGHT: (1, 1, abs(self.v_y_range[1])),
            carb.input.GamepadInput.RIGHT_STICK_LEFT: (0, 2, abs(self.omega_z_range[1])),
            carb.input.GamepadInput.RIGHT_STICK_RIGHT: (1, 2, abs(self.omega_z_range[0])),
        }

    def _resolve_command_buffer(self, raw_command: np.ndarray) -> np.ndarray:
        command_sign = raw_command[1, :] > raw_command[0, :]
        command = raw_command.max(axis=0)
        command[command_sign] *= -1

        return command
