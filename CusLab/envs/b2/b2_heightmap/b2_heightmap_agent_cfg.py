import math
from dataclasses import dataclass

import cusrl
import torch
from torch import nn

cusrl.config.enable_flash_attention(False)
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)


class ElevationEncoder(nn.Module):
    def __init__(
        self,
        input_shape: tuple[int, int],
        hidden_channels: tuple[int, int] = (16, 32),
    ):
        super().__init__()
        self.input_shape = (1, *input_shape)
        self.elevation_layers = nn.Sequential(
            nn.Conv2d(1, hidden_channels[0], kernel_size=3, stride=2, padding=1, padding_mode="replicate"),
            nn.SiLU(),
            nn.Conv2d(hidden_channels[0], hidden_channels[1], stride=2, kernel_size=3),
        )

    def forward(self, input: torch.Tensor, **kwargs) -> torch.Tensor:
        input = input.unflatten(-1, self.input_shape)
        # enable multiple batch dimensions
        batch_dims = input.shape[:-3]
        if batch_dims:
            input = input.flatten(0, -4)

        elevation = input[..., [0], :, :]
        output = self.elevation_layers(elevation)
        if batch_dims:
            output = output.unflatten(0, batch_dims)
        return output


@dataclass
class HybridAttnEncoderFactory(cusrl.ModuleFactory):
    proprioception_dim: int
    elevation_shape: tuple[int, int]
    num_lstm_layers: int = 2
    lstm_hidden_dim: int = 256

    def __call__(self, input_dim: int | None = None, output_dim: int | None = None):
        assert input_dim == self.proprioception_dim + math.prod(self.elevation_shape)
        return GatedHybridAttnEncoder(
            self.proprioception_dim,
            self.elevation_shape,
            num_lstm_layers=self.num_lstm_layers,
            lstm_hidden_dim=self.lstm_hidden_dim,
        )


class GatedHybridAttnEncoder(cusrl.Module):
    def __init__(
        self,
        proprioception_dim: int,
        elevation_shape: tuple[int, int],
        activation_fn: type[nn.Module] = nn.SiLU,
        num_lstm_layers: int = 2,
        lstm_hidden_dim: int = 256,
    ):
        self.proprioception_dim = proprioception_dim
        self.exteroception_dim = math.prod(elevation_shape)
        input_dim = self.proprioception_dim + self.exteroception_dim
        super().__init__(input_dim, lstm_hidden_dim, is_recurrent=True)

        self.proprioception_encoder = cusrl.Mlp(proprioception_dim, hidden_dims=[256, 128], activation_fn=activation_fn)
        self.proprioception_feat_dim = self.proprioception_encoder.output_dim
        self.exteroception_encoder = ElevationEncoder(input_shape=elevation_shape)

        with torch.no_grad():
            dummy_exteroception_feat = self.exteroception_encoder(torch.zeros(1, self.exteroception_dim))
            h_feat, w_feat = dummy_exteroception_feat.shape[-2:]
            dummy_exteroception_tokens = dummy_exteroception_feat.flatten(-2).transpose(-1, -2).flatten(0, -3)
        self.attn_kdim: int = dummy_exteroception_tokens.size(-1)
        self.attn_seqlen = dummy_exteroception_tokens.size(-2)

        self.q_norm = nn.LayerNorm(self.proprioception_feat_dim)
        self.positional_encoding = cusrl.nn.LearnablePositionalEncoding2D(self.attn_kdim, h_feat, w_feat)
        self.kv_norm = nn.LayerNorm(self.attn_kdim)
        self.fusor = cusrl.MultiheadCrossAttention(
            self.proprioception_feat_dim, num_heads=4, kv_dim=self.attn_kdim, batch_first=True
        )
        self.ffn_norm = nn.LayerNorm(self.proprioception_feat_dim)
        self.ffn = cusrl.FeedForward(self.proprioception_feat_dim, activation_fn=cusrl.nn.SwiGlu)

        self.lstm_norm = nn.LayerNorm(self.proprioception_feat_dim)
        self.historical_encoder = cusrl.Lstm(
            self.proprioception_feat_dim, hidden_size=lstm_hidden_dim, num_layers=num_lstm_layers
        )

    def forward(self, input: torch.Tensor, memory=None, done=None, sequential: bool = True):
        proprioception, exteroception = self.split_input(input)
        proprioception_feat = self.proprioception_encoder(proprioception)
        exteroception_feat = self.exteroception_encoder(exteroception)

        proprioception_token = proprioception_feat.flatten(0, -2).unsqueeze(-2)
        exteroception_tokens = self.positional_encoding(exteroception_feat)
        exteroception_tokens = exteroception_tokens.flatten(-2).transpose(-1, -2).flatten(0, -3)

        batch_dims = input.shape[:-1]
        attn_out = self.fusor(self.q_norm(proprioception_token), self.kv_norm(exteroception_tokens))
        fused_feat = (attn_out + proprioception_token).squeeze(-2).unflatten(0, batch_dims)
        fused_feat = fused_feat + self.ffn(self.ffn_norm(fused_feat))
        return self.historical_encoder(self.lstm_norm(fused_feat), memory=memory, done=done, sequential=sequential)

    def split_input(self, input: torch.Tensor):
        return input.split((self.proprioception_dim, self.exteroception_dim), dim=-1)


class B2HeightmapEnvCusrlCfg:
    agent_factory = cusrl.ActorCritic.Factory(
        num_steps_per_update=24,
        actor_factory=cusrl.Actor.Factory(
            backbone_factory=cusrl.Lstm.Factory(hidden_size=256, num_layers=2),
            distribution_factory=cusrl.NormalDist.Factory(),
        ),
        critic_factory=cusrl.Value.Factory(
            backbone_factory=cusrl.Lstm.Factory(hidden_size=256, num_layers=2),
        ),
        optimizer_factory=cusrl.OptimizerFactory(torch.optim.AdamW, defaults=dict(lr=1e-3)),
        sampler=cusrl.AutoMiniBatchSampler(
            num_epochs=5,
            num_mini_batches=4,
        ),
        hooks=[
            cusrl.hook.ModuleInitialization(),
            cusrl.hook.ObservationNormalization(),
            cusrl.hook.ValueComputation(),
            cusrl.hook.GeneralizedAdvantageEstimation(),
            cusrl.hook.AdvantageNormalization(),
            cusrl.hook.ValueLoss(),
            cusrl.hook.SymmetricDataAugmentation(),
            cusrl.hook.OnPolicyPreparation(),
            cusrl.hook.PpoSurrogateLoss(),
            cusrl.hook.EntropyLoss(0.005),
            cusrl.hook.GradientClipping(1.0),
            cusrl.hook.OnPolicyStatistics(cusrl.sampler.AutoMiniBatchSampler()),
            cusrl.hook.AdaptiveLRSchedule(0.015),
        ],
    )


class B2HeightmapEnvCusrlAttnCfg:
    agent_factory = cusrl.ActorCritic.Factory(
        num_steps_per_update=24,
        actor_factory=cusrl.Actor.Factory(
            backbone_factory=HybridAttnEncoderFactory(
                proprioception_dim=49, elevation_shape=(17, 13), lstm_hidden_dim=256, num_lstm_layers=2
            ),
            distribution_factory=cusrl.NormalDist.Factory(),
        ),
        critic_factory=cusrl.Value.Factory(
            backbone_factory=HybridAttnEncoderFactory(
                proprioception_dim=56, elevation_shape=(17, 13), lstm_hidden_dim=256, num_lstm_layers=2
            ),
        ),
        optimizer_factory=cusrl.OptimizerFactory(torch.optim.AdamW, defaults=dict(lr=1e-3)),
        sampler=cusrl.AutoMiniBatchSampler(num_epochs=5, num_mini_batches=4),
        hooks=[
            cusrl.hook.ModuleInitialization(),
            cusrl.hook.ObservationNormalization(),
            cusrl.hook.ValueComputation(),
            cusrl.hook.GeneralizedAdvantageEstimation(),
            cusrl.hook.AdvantageNormalization(),
            cusrl.hook.ValueLoss(),
            cusrl.hook.SymmetricDataAugmentation(),
            cusrl.hook.OnPolicyPreparation(),
            cusrl.hook.PpoSurrogateLoss(),
            cusrl.hook.EntropyLoss(0.005),
            cusrl.hook.GradientClipping(1.0),
            cusrl.hook.OnPolicyStatistics(cusrl.sampler.AutoMiniBatchSampler(num_mini_batches=2)),
            cusrl.hook.AdaptiveLRSchedule(0.012),
        ],
    )
