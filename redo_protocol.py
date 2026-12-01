"""Dependency-free provenance for the official ReDo adaptation to PPO."""


REDO_PROTOCOL = {
    "redo_implementation": "dopamine_neuron_recycler_ppo_v1",
    "redo_source_commit": "5873f5494ee0c2d7c016d0ab2ad530354fec59d0",
    "redo_period_unit": "ppo_epoch",
    "redo_activation_batch": "fresh_rollout_without_replacement",
    "redo_reset_initialization": "xavier_uniform_gain1",
    "redo_bias_reset": "zero",
    "redo_optimizer_reset": "affected_weight_and_bias_moments_keep_step",
}
