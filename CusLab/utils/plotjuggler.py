from __future__ import annotations

import json
import time
from typing import Any, Iterable

import numpy as np
import torch


class PlotJugglerPublisher:
    def __init__(self, enable: bool, port: int):
        self.enabled = False
        self._socket = None
        self._context = None
        if not enable:
            return
        try:
            import zmq

            self._context = zmq.Context()
            self._socket = self._context.socket(zmq.PUB)
            self._socket.bind(f"tcp://*:{port}")
            self.enabled = True
            print(f"[INFO] PlotJuggler ZMQ Publisher bound to: tcp://*:{port}")
        except Exception as e:
            print(f"[ERROR] Failed to initialize PlotJuggler ZMQ: {e}")
            self._socket = None
            self._context = None

    def close(self) -> None:
        if self._socket is not None:
            print("[INFO] Closing PlotJuggler ZMQ socket.")
            self._socket.close()
            self._socket = None
        if self._context is not None:
            print("[INFO] Terminating PlotJuggler ZMQ context.")
            self._context.term()
            self._context = None
        self.enabled = False

    def send(
        self,
        *series: tuple[torch.Tensor | np.ndarray | Iterable[float], str],
        payload: dict[str, Any] | None = None,
        timestamp: float | None = None,
    ) -> None:
        if not self.enabled:
            return

        if payload is None and len(series) == 1 and isinstance(series[0], dict):
            payload = series[0]
            series = ()

        if payload is None:
            payload = {}

        if "timestamp" not in payload and (timestamp is not None or series):
            payload["timestamp"] = time.time() if timestamp is None else timestamp

        for item in series:
            if not isinstance(item, tuple) or len(item) != 2:
                raise TypeError("Each series item must be a (values, prefix) or (prefix, values) tuple.")
            first, second = item
            if isinstance(first, str) and not isinstance(second, str):
                prefix = first
                values = second
            elif isinstance(second, str) and not isinstance(first, str):
                values = first
                prefix = second
            else:
                raise TypeError("Series item must contain exactly one string prefix.")
            if not prefix:
                raise ValueError("prefix must be non-empty when sending a value series.")
            value_list = self._to_list(values)
            for i, value in enumerate(value_list):
                payload[f"{prefix}{i}"] = float(value)

        try:
            self._socket.send_string(json.dumps(payload))
        except Exception as e:
            print(f"[ERROR] Failed to send data to PlotJuggler: {e}")

    @staticmethod
    def _to_list(values: torch.Tensor | np.ndarray | Iterable[float]) -> list[float]:
        if isinstance(values, torch.Tensor):
            return values.detach().cpu().tolist()
        if isinstance(values, np.ndarray):
            return values.tolist()
        if np.isscalar(values):
            return [float(values)]
        return list(values)
