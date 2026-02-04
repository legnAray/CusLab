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
class Se3MixedGamepadCfg:
    v_x_range: tuple = (1.0, 1.0)
    v_y_range: tuple = (1.0, 1.0)
    omega_z_range: tuple = (1.0, 1.0)
    height_range: tuple = (1.0, 1.0)
    pitch_range: tuple = (1.0, 1.0)
    roll_range: tuple = (1.0, 1.0)
    dead_zone: float = 0.01
    height_increment: float = 0.1  # Height increment per D-Pad press.
    sim_device: str | torch.device = "cpu"


class Se3MixedGamepad(DeviceBase):
    """
    Key bindings:
    ====================== ========================= ========================
    Control (recommend)    Key (+ve axis)            Key (-ve axis)
    ====================== ========================= ========================
    X-velocity             left stick up             left stick down
    Y-velocity             left stick right          left stick left
    Yaw-ang-velocity       right stick right         right stick left
    Pitch-ang-position     right stick up            right stick down
    Z-position             D-Pad up                  D-Pad down
    Roll-ang-position      D-Pad right               D-Pad left
    ====================== ========================= ========================
    """

    def __init__(
        self,
        cfg: Se3MixedGamepadCfg,
    ):
        super().__init__()  # no retargeter for now
        carb_settings_iface = carb.settings.get_settings()
        carb_settings_iface.set_bool("/persistent/app/omniverse/gamepadCameraControl", False)
        self.v_x_range = cfg.v_x_range
        self.v_y_range = cfg.v_y_range
        self.omega_z_range = cfg.omega_z_range
        self.height_range = cfg.height_range
        self.pitch_range = cfg.pitch_range
        self.roll_range = cfg.roll_range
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
        self._base_command_raw = np.zeros([2, 6])
        self._additional_callbacks = dict()

        self._current_base_height = self.height_range[1]
        self._height_increment = cfg.height_increment
        self._dpad_up_pressed = False
        self._dpad_down_pressed = False

    def __del__(self):
        if hasattr(self, "_input") and self._gamepad_sub is not None:
            self._input.unsubscribe_to_gamepad_events(self._gamepad, self._gamepad_sub)
            self._gamepad_sub = None

    def __str__(self) -> str:
        msg = f"Gamepad Controller for Extended SE(2): {self.__class__.__name__}\n"
        msg += f"\tDevice name: {self._input.get_gamepad_name(self._gamepad)}\n"
        return msg

    def reset(self):
        self._base_command_raw.fill(0.0)
        self._current_base_height = self.height_range[1]
        self._dpad_up_pressed = False
        self._dpad_down_pressed = False

    def add_callback(self, key: carb.input.GamepadInput, func: Callable):
        self._additional_callbacks[key] = func

    def advance(self) -> torch.Tensor:
        numpy_result = self._resolve_command_buffer(self._base_command_raw)
        numpy_result[4] = self._current_base_height
        return torch.tensor(numpy_result, dtype=torch.float32, device=self._sim_device)

    def _on_gamepad_event(self, event: carb.input.GamepadEvent, *args, **kwargs):
        current_value = event.value
        if abs(current_value) < self.dead_zone:
            current_value = 0
        if event.input in self._INPUT_STICK_VALUE_MAPPING:
            direction, axis, sensitivity = self._INPUT_STICK_VALUE_MAPPING[event.input]
            self._base_command_raw[direction, axis] = sensitivity * current_value
        if event.input in self._INPUT_DPAD_VALUE_MAPPING:
            direction, axis, sensitivity = self._INPUT_DPAD_VALUE_MAPPING[event.input]

            if axis == 4:
                if event.input == carb.input.GamepadInput.DPAD_UP:
                    if current_value > 0.5 and not self._dpad_up_pressed:
                        self._dpad_up_pressed = True
                        self._current_base_height += self._height_increment
                        self._current_base_height = min(self._current_base_height, self.height_range[1])
                    elif current_value <= 0.5:
                        self._dpad_up_pressed = False
                elif event.input == carb.input.GamepadInput.DPAD_DOWN:
                    if current_value > 0.5 and not self._dpad_down_pressed:
                        self._dpad_down_pressed = True
                        self._current_base_height -= self._height_increment
                        self._current_base_height = max(self._current_base_height, self.height_range[0])
                    elif current_value <= 0.5:
                        self._dpad_down_pressed = False
            else:
                if current_value > 0.5:
                    self._base_command_raw[direction, axis] = sensitivity
                    self._base_command_raw[1 - direction, axis] = 0
                else:
                    self._base_command_raw[:, axis] = 0

        if event.input in self._additional_callbacks:
            self._additional_callbacks[event.input]()
        return True

    def _create_key_bindings(self):
        self._INPUT_STICK_VALUE_MAPPING = {
            carb.input.GamepadInput.LEFT_STICK_UP: (0, 0, abs(self.v_x_range[1])),
            carb.input.GamepadInput.LEFT_STICK_DOWN: (1, 0, abs(self.v_x_range[0])),
            carb.input.GamepadInput.LEFT_STICK_RIGHT: (0, 1, abs(self.v_y_range[1])),
            carb.input.GamepadInput.LEFT_STICK_LEFT: (1, 1, abs(self.v_y_range[0])),
            carb.input.GamepadInput.RIGHT_STICK_LEFT: (0, 2, abs(self.omega_z_range[1])),
            carb.input.GamepadInput.RIGHT_STICK_RIGHT: (1, 2, abs(self.omega_z_range[0])),
            carb.input.GamepadInput.RIGHT_STICK_UP: (0, 3, abs(self.pitch_range[1])),
            carb.input.GamepadInput.RIGHT_STICK_DOWN: (1, 3, abs(self.pitch_range[0])),
        }
        self._INPUT_DPAD_VALUE_MAPPING = {
            carb.input.GamepadInput.DPAD_UP: (0, 4, abs(self.height_range[1])),
            carb.input.GamepadInput.DPAD_DOWN: (1, 4, abs(self.height_range[0])),
            carb.input.GamepadInput.DPAD_RIGHT: (0, 5, abs(self.roll_range[1])),
            carb.input.GamepadInput.DPAD_LEFT: (1, 5, abs(self.roll_range[0])),
        }

    def _resolve_command_buffer(self, raw_command: np.ndarray) -> np.ndarray:
        command_sign = raw_command[1, :] > raw_command[0, :]
        command = raw_command.max(axis=0)
        command[command_sign] *= -1

        return command
