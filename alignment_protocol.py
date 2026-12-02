"""Dependency-free identifiers for algorithm and benchmark implementation changes."""


CBP_PROTOCOL = {
    'cbp_implementation': 'author_rl_gnt_contribution_v1',
    'cbp_source_path': 'lop/algos/gnt.py',
    'cbp_utility': 'ema_contribution_age_bias_corrected',
    'cbp_activation_batch': 'current_optimizer_minibatch',
    'cbp_replacement_budget': 'eligible_stochastic_below_one_floor_otherwise',
    'cbp_accumulate': False,
    'cbp_reset_initialization': 'lecun_uniform',
    'cbp_initial_network_initialization': 'benchmark_setting',
    'cbp_optimizer_reset': 'none_for_standard_adam_like_author_rl',
    'cbp_reset_order': 'layerwise_incoming_then_outgoing',
    'cbp_shared_head_aggregation': 'all_outgoing_edges_mean',
}

SPECTRAL_PROTOCOL = {
    'spectral_implementation': 'paper_layers_persistent_power_v2',
    'spectral_parameter_coverage': 'all_linear_conv_and_learnable_scales',
    'spectral_estimator': 'persistent_normalized_left_right_power',
    'spectral_scale_penalty': 'sum_scale_minus_one_squared',
    'spectral_bias_penalty': 'l2_norm_power_2k',
    'spectral_warmup_min_iterations': 15,
    'spectral_warmup_max_iterations': 100,
    'spectral_warmup_relative_tolerance': 1e-6,
}


ATARI_SNP_PROTOCOL = {
    'snp_implementation': 'parseval_rl_atari_head_gains_v2',
    'snp_policy_noise_gain': 0.01,
    'snp_value_noise_gain': 1.0,
    'snp_noise_parameter_coverage': 'linear_conv_weights_once_excluding_bias_scales',
}


PION_PROTOCOL = {
    'pion_reference': 'paper_bilateral_no_momentum_ablation',
    'pion_consistent_eps': 1e-12,
    'pion_implementation': 'orthogonal_consistent_no_momentum_v1',
    'pion_update': 'simultaneous_two_sided_multiplicative',
    'pion_consistent_update': 'normalize_first_order_induced_update_rms',
    'pion_orthogonal_momentum': False,
    'pion_alternate_update': False,
    'pion_parameter_coverage': 'hidden_linear_conv_weights_excluding_policy_value_heads',
    'pion_convolution_matrix': 'out_channels_by_flattened_input_kernel',
    'pion_other_parameters': 'benchmark_ppo_adam',
}


# Per-mode override of the update-form/consistent-update/alternate fields. The
# base PION_PROTOCOL carries the bilateral (default) values; these replace them
# for the ablation modes so every saved run records exactly what it did.
PION_MODE_PROTOCOL = {
    'bilateral': {
        'pion_update': 'simultaneous_two_sided_multiplicative',
        'pion_consistent_update': 'normalize_first_order_induced_update_rms',
        'pion_alternate_update': False,
    },
    'left_only': {
        'pion_update': 'left_only_multiplicative',
        'pion_consistent_update': 'normalize_first_order_induced_update_rms',
        'pion_alternate_update': False,
    },
    'right_only': {
        'pion_update': 'right_only_multiplicative',
        'pion_consistent_update': 'normalize_first_order_induced_update_rms',
        'pion_alternate_update': False,
    },
    'alternate': {
        'pion_update': 'alternate_left_right_multiplicative',
        'pion_consistent_update': 'normalize_first_order_induced_update_rms',
        'pion_alternate_update': True,
    },
    'bilateral_no_norm': {
        'pion_update': 'simultaneous_two_sided_multiplicative',
        'pion_consistent_update': False,
        'pion_alternate_update': False,
    },
}


BCD_PROTOCOL = {
    'bcd_implementation': 'factorized_sequential_taylor2_v3',
    'bcd_direction_map': 'taylor2_identity_plus_scaled_skew_plus_half_square',
    'bcd_gradient_source': 'trainable_factor_gradients',
    'bcd_minibatch_refresh': 'after_rotation_and_after_coupling_when_scheduled',
    'bcd_parameter_coverage': 'hidden_linear_excluding_explicit_linear_output',
    'bcd_spectrum_meaning': 'singular_values_if_uncoupled_amplitudes_if_coupled',
}


CAYLEY_PROTOCOL = {
    'cayley_implementation': 'full_bilateral_persistent_reparameterization_v1',
    'cayley_map': 'solve_identity_minus_half_skew_identity_plus_half_skew',
    'cayley_coordinates': 'full_strict_upper_triangular_zero_initialized',
    'cayley_base_weight': 'frozen_initial_weight',
    'cayley_parameter_coverage': 'hidden_linear_conv_weights_excluding_policy_value_heads',
    'cayley_convolution_matrix': 'out_channels_by_flattened_input_kernel',
    'cayley_optimizer': 'benchmark_ppo_adam',
    'cayley_gradient_clipping': 'benchmark_global_trainable_parameter_norm',
    'cayley_consistent_update': False,
    'cayley_sampling': False,
    'cayley_merge_reset': False,
}


def alignment_protocol(benchmark, algorithm='', norm_adv=True, *, pion_exponential=None,
                       pion_mode='bilateral'):
    """Return only fields that apply to the selected benchmark and method."""
    benchmark, algorithm = str(benchmark).lower(), str(algorithm).lower()
    result = {}
    if 'metaworld' in benchmark:
        result.update({
            'metaworld_task_step_protocol': 'exact_change_freq_v2',
            'transition_task_attribution': 'pre_step_source_task_v1',
        })
    if 'procgen' in benchmark or 'atari' in benchmark:
        result.update({
            'task_boundary_protocol': 'old_task_bootstrap_cut_gae_v1',
            'advantage_normalization_scope': (
                ('rollout' if 'procgen' in benchmark else 'minibatch')
                if norm_adv else 'disabled'
            ),
        })
    if algorithm in ('cbp', 'continual_backprop'):
        result.update(CBP_PROTOCOL)
    if algorithm in ('spectral', 'spectral_reg'):
        result.update(SPECTRAL_PROTOCOL)
    if 'atari' in benchmark and algorithm == 'snp':
        result.update(ATARI_SNP_PROTOCOL)
    if algorithm == 'cayley':
        result.update(CAYLEY_PROTOCOL)
    if algorithm == 'bcdpion':
        result.update(BCD_PROTOCOL)
    if algorithm == 'pion':
        result.update(PION_PROTOCOL)
        result.update(PION_MODE_PROTOCOL[pion_mode])
        if pion_exponential == 'polar_express':
            result.update({
                'pion_polar_implementation': 'bilateral_identity_skew_polar_express_fixed5_v2',
                'pion_polar_target': 'polar_identity_plus_scaled_skew',
                'pion_polar_coefficients': 'arxiv_2505_16932v3_algorithm1',
                'pion_polar_iterations': 5,
                'pion_polar_convergence_check': False,
                'pion_polar_work_precision': 'float32_or_float64_reference',
                'pion_polar_large_side': 'full_dimension_polynomial_qr_with_scalar_complement',
            })
    return result
