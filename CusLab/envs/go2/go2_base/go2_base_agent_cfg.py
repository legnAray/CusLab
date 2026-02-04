import cusrl
import torch


class Go2BaseEnvCusrlCfg:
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
