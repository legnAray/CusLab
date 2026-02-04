from typing import Dict, Optional

import numpy as np
import torch


class MotionLoader:
    def __init__(self, file_path: str, device: Optional[str] = None):
        print(f"[*] 正在从 {file_path} 加载运动数据集...")

        if device is None:
            self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        self.useful_keys = [
            "joint_pos_increment",
            "joint_vel",
            "root_rotation",
            "default_joint_angles",
        ]

        try:
            data = np.load(file_path, allow_pickle=True)
            self.joint_pos_increment: torch.Tensor = torch.from_numpy(data["joint_pos_increment"]).to(self.device)
            self.joint_vel: torch.Tensor = torch.from_numpy(data["joint_vel"]).to(self.device)
            self.root_rotation: torch.Tensor = torch.from_numpy(data["root_rotation"]).to(self.device)

            self.default_joint_angles: torch.Tensor = torch.from_numpy(data["default_joint_angles"]).to(self.device)

            self.num_frames: int = self.joint_pos_increment.shape[0]

        except FileNotFoundError:
            print(f"[!] 错误: 文件未找到 at '{file_path}'")
            raise
        except Exception as e:
            print(f"[!] 加载数据时发生错误: {e}")
            raise

    def sample(self, batch_size: int) -> Dict[str, torch.Tensor]:

        if self.num_frames == 0:
            print("[!] 警告: 数据集为空，无法采样。")
            return {}

        random_indices = np.random.choice(self.num_frames, size=batch_size, replace=True)

        sampled_data = {
            "joint_pos_increment": self.joint_pos_increment[random_indices],
            "joint_vel": self.joint_vel[random_indices],
            "root_rotation": self.root_rotation[random_indices],
            "default_joint_angles": self.default_joint_angles,
        }

        return sampled_data
