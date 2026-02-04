from dataclasses import dataclass
from typing import Sequence

import cusrl
import torch
from cusrl.module import Module, ModuleFactory
from torch import nn


class HeightEncoder(nn.Module):
    """CNN encoder for flattened height scan images."""

    def __init__(
        self,
        height_scan_shape: tuple[int, int],
        output_dim: int = 64,
        conv_channels: Sequence[int] = (8, 16),
        activation_fn: type[nn.Module] = nn.ReLU,
    ):
        super().__init__()
        layers = []
        in_channels = 1
        for out_channels in conv_channels:
            layers.append(nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1))
            layers.append(activation_fn())
            in_channels = out_channels

        self.cnn = cusrl.Cnn(
            layers,
            input_shape=height_scan_shape,
            input_flattened=True,
            flatten_output=True,
            output_dim=output_dim,
        )

    def forward(self, height_scan: torch.Tensor) -> torch.Tensor:
        return self.cnn(height_scan)


@dataclass(slots=True)
class AliengoBaseCriticBackboneFactory(ModuleFactory["AliengoBaseCriticBackbone"]):
    height_scan_shape: tuple[int, int] | None = None
    height_feat_dim: int = 64
    height_conv_channels: Sequence[int] = (8, 16)
    lstm_hidden_size: int = 256
    lstm_num_layers: int = 2
    activation_fn: type[nn.Module] = nn.ReLU

    def __call__(self, input_dim: int | None = None, output_dim: int | None = None):
        if input_dim is None:
            raise ValueError("AliengoBaseCriticBackboneFactory requires input_dim.")
        return AliengoBaseCriticBackbone(
            input_dim=input_dim,
            output_dim=output_dim or self.lstm_hidden_size,
            height_scan_shape=self.height_scan_shape,
            height_feat_dim=self.height_feat_dim,
            height_conv_channels=self.height_conv_channels,
            lstm_hidden_size=self.lstm_hidden_size,
            lstm_num_layers=self.lstm_num_layers,
            activation_fn=self.activation_fn,
        )


class AliengoBaseCriticBackbone(Module):
    """Critic backbone that encodes height scan with CNN before LSTM."""

    Factory = AliengoBaseCriticBackboneFactory

    def __init__(
        self,
        *,
        input_dim: int,
        output_dim: int,
        height_scan_shape: tuple[int, int] | None,
        height_feat_dim: int,
        height_conv_channels: Sequence[int],
        lstm_hidden_size: int,
        lstm_num_layers: int,
        activation_fn: type[nn.Module],
    ):
        super().__init__(input_dim=input_dim, output_dim=output_dim, is_recurrent=True)

        self.height_scan_shape = height_scan_shape
        self.height_scan_dim = 0
        self.height_encoder: HeightEncoder | None = None

        if height_scan_shape is not None:
            candidate_dim = height_scan_shape[0] * height_scan_shape[1]
            if input_dim > candidate_dim:
                self.height_scan_dim = candidate_dim
                self.height_encoder = HeightEncoder(
                    height_scan_shape=height_scan_shape,
                    output_dim=height_feat_dim,
                    conv_channels=height_conv_channels,
                    activation_fn=activation_fn,
                )

        base_input_dim = input_dim - self.height_scan_dim
        if base_input_dim <= 0:
            raise ValueError(
                "Critic input_dim is too small for the configured height scan shape "
                f"(input_dim={input_dim}, height_scan_dim={self.height_scan_dim})."
            )

        lstm_input_dim = base_input_dim + (height_feat_dim if self.height_encoder is not None else 0)
        self.lstm = cusrl.Lstm(
            input_dim=lstm_input_dim,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_num_layers,
            output_dim=output_dim,
        )

    def _build_lstm_input(self, state: torch.Tensor) -> torch.Tensor:
        if self.height_scan_dim <= 0 or self.height_encoder is None:
            return state

        base_state = state[..., :-self.height_scan_dim]
        height_scan = state[..., -self.height_scan_dim :]
        height_feat = self.height_encoder(height_scan)
        return torch.cat([base_state, height_feat], dim=-1)

    def forward(
        self,
        state: torch.Tensor,
        *,
        memory=None,
        done: torch.Tensor | None = None,
        **kwargs,
    ):
        lstm_input = self._build_lstm_input(state)
        return self.lstm(lstm_input, memory=memory, done=done, **kwargs)

    def step_memory(self, state: torch.Tensor, memory=None, **kwargs):
        lstm_input = self._build_lstm_input(state)
        return self.lstm.step_memory(lstm_input, memory=memory, **kwargs)

    def reset_memory(self, memory, done: torch.Tensor | None = None):
        return self.lstm.reset_memory(memory, done=done)
