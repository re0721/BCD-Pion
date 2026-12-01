"""Author-RL-derived CBP and official-Dopamine-derived ReDo for PPO networks.

ReDo follows NeuronRecycler in google/dopamine, commit
5873f5494ee0c2d7c016d0ab2ad530354fec59d0, dopamine/labs/redo/weight_recyclers.py.
The PPO scheduling/sampling adaptation is implemented in agent.py.
"""
import math

import torch
from torch import nn


def _feature_count(layer: nn.Module) -> int:
    if isinstance(layer, nn.Linear):
        return layer.out_features
    if isinstance(layer, nn.Conv2d):
        return layer.out_channels
    raise TypeError(f"Unsupported feature layer: {type(layer).__name__}")


def _layers_are_compatible(layer: nn.Module, next_layer: nn.Module) -> bool:
    if isinstance(layer, nn.Linear) and isinstance(next_layer, nn.Linear):
        return layer.out_features == next_layer.in_features
    if isinstance(layer, nn.Conv2d) and isinstance(next_layer, nn.Conv2d):
        return layer.out_channels == next_layer.in_channels
    if isinstance(layer, nn.Conv2d) and isinstance(next_layer, nn.Linear):
        return next_layer.in_features % layer.out_channels == 0
    return False


def _outgoing_magnitude(layer: nn.Module, next_layer: nn.Module) -> torch.Tensor:
    if isinstance(next_layer, nn.Conv2d):
        return next_layer.weight.detach().abs().mean(dim=(0, 2, 3))
    if isinstance(layer, nn.Conv2d):
        reshaped = next_layer.weight.detach().reshape(
            next_layer.out_features, layer.out_channels, -1
        )
        return reshaped.abs().mean(dim=(0, 2))
    return next_layer.weight.detach().abs().mean(dim=0)


def _outgoing_indices(
    layer: nn.Module, next_layer: nn.Module, feature_mask: torch.Tensor
):
    if isinstance(next_layer, nn.Conv2d):
        return (slice(None), feature_mask, Ellipsis)
    if isinstance(layer, nn.Conv2d):
        spatial_repetitions = next_layer.in_features // layer.out_channels
        if feature_mask.dtype == torch.bool:
            linear_indices = torch.repeat_interleave(
                feature_mask, spatial_repetitions
            )
        else:
            offsets = torch.arange(
                spatial_repetitions, device=feature_mask.device
            )
            linear_indices = (
                feature_mask[:, None] * spatial_repetitions + offsets[None, :]
            ).reshape(-1)
        return (slice(None), linear_indices)
    return (slice(None), feature_mask)


@torch.no_grad()
def _reset_optimizer_moments(
    optimizer: torch.optim.Optimizer, reset_slices
) -> None:
    """Clear Adam-family moment slices without changing parameter-level age."""
    for parameter, indices in reset_slices:
        state = optimizer.state.get(parameter, {})
        for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            value = state.get(key)
            if torch.is_tensor(value):
                value[indices] = 0


class _FeatureRecorder:
    """Record actual features at a designated consumer of each hidden layer.

    A consumer pre-hook observes the signal after activation/normalization,
    including negative tanh outputs. Shared heads consume the same features,
    so only the first outgoing layer is hooked to avoid counting them twice.
    Capture requires a forward through that consumer, not just the encoder.
    """

    def __init__(self, model: nn.Module, n_analysis_samples: int) -> None:
        if n_analysis_samples <= 0:
            raise ValueError("n_analysis_samples must be positive")

        self.model = model
        self.n_analysis_samples = int(n_analysis_samples)
        if hasattr(model, "feature_layer_pairs"):
            compatible_pairs = list(model.feature_layer_pairs())
        else:
            weighted_layers = [
                (name, module)
                for name, module in model.named_modules()
                if isinstance(module, (nn.Conv2d, nn.Linear))
                and "shortcut" not in name
            ]
            compatible_pairs = [
                (current, (following,))
                for current, following in zip(
                    weighted_layers[:-1], weighted_layers[1:]
                )
                if _layers_are_compatible(current[1], following[1])
            ]
        if not compatible_pairs:
            raise ValueError(
                "CBP/ReDo require at least one compatible Conv2d/Linear layer pair"
            )

        self.hidden_layers = [pair[0] for pair in compatible_pairs]
        self.outgoing_layers = [tuple(pair[1]) for pair in compatible_pairs]
        self.features = {}
        self.capture_enabled = True
        self._hooks = [
            outgoing[0][1].register_forward_pre_hook(
                self._make_hook(name, layer, outgoing[0][1])
            )
            for (name, layer), outgoing in compatible_pairs
        ]

    def _make_hook(self, name: str, layer: nn.Module, consumer: nn.Module):
        count = _feature_count(layer)

        def hook_fn(_module, inputs):
            if not self.capture_enabled:
                return

            current = inputs[0].detach()
            if isinstance(layer, nn.Conv2d) and isinstance(consumer, nn.Linear):
                # Flatten preserves CHW ordering: aggregate each channel over
                # its spatial positions, not each flattened pixel separately.
                if current.shape[-1] != consumer.in_features:
                    raise ValueError(f"Unexpected flattened feature shape for {name}")
                spatial_size = consumer.in_features // count
                magnitude = current.reshape(-1, count, spatial_size).abs().mean(dim=2)
            elif isinstance(layer, nn.Conv2d):
                if current.ndim == 3:
                    current = current.unsqueeze(0)
                if current.ndim != 4 or current.shape[1] != count:
                    raise ValueError(f"Unexpected convolutional feature shape for {name}")
                magnitude = current.abs().mean(dim=(2, 3))
            else:
                if current.ndim == 0 or current.shape[-1] != count:
                    raise ValueError(f"Unexpected linear feature shape for {name}")
                magnitude = current.abs().reshape(-1, count)

            previous = self.features.get(name)
            if previous is not None:
                magnitude = torch.cat((previous, magnitude), dim=0)
            self.features[name] = magnitude[-self.n_analysis_samples :].detach()

        return hook_fn

    def set_capture_enabled(self, enabled: bool) -> None:
        self.capture_enabled = bool(enabled)

    def close(self) -> None:
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()


class ContinualBackprop(_FeatureRecorder):
    """Author RL/PPO GnT contribution utility and replacement procedure.

    Reference: shibhansh/loss-of-plasticity, commit
    a6b79580d85f3025bdb601566d3627c5f489f13b, lop/algos/gnt.py,
    as called by lop/algos/rl/ppo.py and lop/rl/run_ppo.py.

    Capture the complete current optimizer minibatch, update contribution
    utility (not activation magnitude) with an EMA, correct for feature age,
    and use the author's stochastic replacement count by default. ``init``
    defaults to the RL runner's LeCun uniform replacement distribution.
    Standard Adam state is deliberately retained, as in that RL runner.

    CNN channels and shared output heads extend the author's dense MLP
    topology. Shared heads are treated as one concatenated set of consumers.
    n_analysis_samples is accepted for caller compatibility but does not
    truncate or mix optimizer minibatches.
    """

    def __init__(
        self,
        model: nn.Module,
        replacement_rate: float = 1e-5,
        maturity_threshold: int = 1000,
        decay_rate: float = 0.99,
        n_analysis_samples: int = 512,
        *,
        init: str = "lecun",
        hidden_activation: str = "tanh",
        accumulate: bool = False,
    ) -> None:
        if not 0.0 <= replacement_rate <= 1.0:
            raise ValueError("replacement_rate must be in [0, 1]")
        if maturity_threshold < 0:
            raise ValueError("maturity_threshold must be non-negative")
        if not 0.0 <= decay_rate < 1.0:
            raise ValueError("decay_rate must be in [0, 1)")
        if init not in ("lecun", "default", "xavier", "kaiming"):
            raise ValueError("Unsupported CBP replacement initialization")

        super().__init__(model, n_analysis_samples)
        self.replacement_rate = float(replacement_rate)
        self.maturity_threshold = int(maturity_threshold)
        self.decay_rate = float(decay_rate)
        self.accumulate = bool(accumulate)
        self.init = init
        self.util_type = "contribution"
        self.ages = {}
        self.utilities = {}
        self.bias_corrected_utilities = {}
        self.mean_feature_activations = {}
        self.accumulated_replacements = {}
        self.reinitialization_bounds = {}
        if hidden_activation == "selu":
            init = "lecun"
        if hidden_activation in ("swish", "elu"):
            hidden_activation = "relu"
        for name, layer in self.hidden_layers:
            count = _feature_count(layer)
            self.ages[name] = layer.weight.new_zeros(count)
            self.utilities[name] = layer.weight.new_zeros(count)
            self.bias_corrected_utilities[name] = layer.weight.new_zeros(count)
            self.mean_feature_activations[name] = layer.weight.new_zeros(count)
            self.accumulated_replacements[name] = 0.0
            fan_in, fan_out = nn.init._calculate_fan_in_and_fan_out(layer.weight)
            if init == "lecun":
                bound = math.sqrt(3.0 / fan_in)
            elif init == "default":
                bound = math.sqrt(1.0 / fan_in)
            else:
                gain = nn.init.calculate_gain(hidden_activation)
                bound = gain * math.sqrt(
                    6.0 / (fan_in + fan_out) if init == "xavier" else 3.0 / fan_in
                )
            self.reinitialization_bounds[name] = bound

    def _make_hook(self, name: str, layer: nn.Module, consumer: nn.Module):
        count = _feature_count(layer)

        def hook_fn(_module, inputs):
            if not self.capture_enabled:
                return
            current = inputs[0].detach()
            if isinstance(layer, nn.Conv2d) and isinstance(consumer, nn.Linear):
                if current.shape[-1] != consumer.in_features:
                    raise ValueError(f"Unexpected flattened feature shape for {name}")
                current = current.reshape(-1, count, consumer.in_features // count)
            elif isinstance(layer, nn.Conv2d):
                if current.ndim == 3:
                    current = current.unsqueeze(0)
                if current.ndim != 4 or current.shape[1] != count:
                    raise ValueError(f"Unexpected convolutional feature shape for {name}")
            else:
                if current.ndim == 0 or current.shape[-1] != count:
                    raise ValueError(f"Unexpected linear feature shape for {name}")
                current = current.reshape(-1, count)
            # No rollout history, overlapping window, or minibatch truncation.
            self.features[name] = current

        return hook_fn

    def begin_minibatch(self) -> None:
        self.features.clear()
        self.set_capture_enabled(True)

    def end_minibatch(self) -> None:
        self.set_capture_enabled(False)

    @staticmethod
    def _feature_mean(features):
        return features.mean(dim=(0, *range(2, features.ndim)))

    @staticmethod
    def _contribution(layer, next_layers, features):
        # Author GnT averages over outgoing consumers. Combining the sums
        # before dividing reproduces a single concatenated shared output layer.
        if isinstance(layer, nn.Linear):
            outgoing_sum = sum(
                consumer.weight.detach().abs().sum(dim=0)
                for _, consumer in next_layers
            )
            consumers = sum(consumer.out_features for _, consumer in next_layers)
            return features.abs().mean(dim=0) * (outgoing_sum / consumers)
        if isinstance(next_layers[0][1], nn.Linear):
            outgoing_sum = sum(
                consumer.weight.detach().abs().sum(dim=0).reshape(layer.out_channels, -1)
                for _, consumer in next_layers
            )
            consumers = sum(consumer.out_features for _, consumer in next_layers)
            # Preserve matching spatial positions before reducing a channel.
            return (features.abs().mean(dim=0) * (outgoing_sum / consumers)).mean(dim=1)
        outgoing_sum = sum(
            consumer.weight.detach().abs().sum(dim=(0, 2, 3))
            for _, consumer in next_layers
        )
        consumers = sum(
            consumer.out_channels * consumer.kernel_size[0] * consumer.kernel_size[1]
            for _, consumer in next_layers
        )
        return features.abs().mean(dim=(0, 2, 3)) * (outgoing_sum / consumers)

    @torch.no_grad()
    def apply(self, optimizer: torch.optim.Optimizer) -> int:
        """Apply the author's RL GnT after the minibatch optimizer update.

        The selected reference uses torch.optim.Adam, not AdamGnT. Its
        update_optim_params is therefore a no-op: moments and scalar step
        remain unchanged here, including for replaced weight slices.
        """
        if self.replacement_rate == 0.0:
            self.features.clear()
            return 0

        replacements = []
        for (name, layer), next_layers in zip(self.hidden_layers, self.outgoing_layers):
            features = self.features.get(name)
            if features is None or features.numel() == 0:
                continue
            ages = self.ages[name]
            ages.add_(1)
            utility = self.utilities[name]
            utility.mul_(self.decay_rate).add_(
                self._contribution(layer, next_layers, features).to(utility),
                alpha=1.0 - self.decay_rate,
            )
            feature_mean = self.mean_feature_activations[name]
            feature_mean.mul_(self.decay_rate).add_(
                self._feature_mean(features).to(feature_mean),
                alpha=1.0 - self.decay_rate,
            )
            self.bias_corrected_utilities[name] = utility / (1.0 - self.decay_rate ** ages)
            eligible = torch.where(ages > self.maturity_threshold)[0]
            if eligible.numel() == 0:
                continue
            expected = self.replacement_rate * eligible.numel()
            self.accumulated_replacements[name] += expected
            if self.accumulate:
                number_to_replace = int(self.accumulated_replacements[name])
                self.accumulated_replacements[name] -= number_to_replace
            else:
                # Match GnT: Bernoulli only below one, integer truncation above.
                if expected < 1 and torch.rand(1).item() <= expected:
                    expected = 1
                number_to_replace = int(expected)
            if number_to_replace == 0:
                continue
            selected = eligible[torch.topk(
                -self.bias_corrected_utilities[name][eligible], number_to_replace
            ).indices]
            utility[selected] = 0
            feature_mean[selected] = 0
            replacements.append((name, layer, next_layers, selected))

        # Follow GnT.gen_new_features in forward layer order, including the
        # upstream overlap behavior: resetting a following layer may overwrite
        # entries in an earlier layer's just-zeroed outgoing columns.
        for name, layer, next_layers, selected in replacements:
            shape = (selected.numel(), *layer.weight.shape[1:])
            bound = self.reinitialization_bounds[name]
            # Upstream samples on CPU, then transfers to the parameter device.
            fresh = torch.empty(shape, dtype=layer.weight.dtype).uniform_(-bound, bound)
            layer.weight[selected, ...] = fresh.to(layer.weight.device)
            if layer.bias is not None:
                layer.bias[selected] = 0
            for _, next_layer in next_layers:
                next_layer.weight[_outgoing_indices(layer, next_layer, selected)] = 0
            self.ages[name][selected] = 0
            # GnT zeroes mean_feature_act during selection, before its later
            # bias-compensation expression, so that expression adds zero.

        # Every apply consumes exactly one optimizer minibatch's activations.
        self.features.clear()
        return sum(selected.numel() for _, _, _, selected in replacements)


class ReDo(_FeatureRecorder):
    """Adapt the official RL NeuronRecycler (zero-outgoing, no scaling).

Use normalized absolute post-activation scores, Xavier-uniform incoming
weights and zero biases. Unlike the upstream JAX masks, also clear selected
bias moments so stale Adam state does not immediately undo a bias reset.
"""

    def __init__(
        self,
        model: nn.Module,
        period: int = 1,
        threshold: float = 0.01,
        n_analysis_samples: int = 512,
    ) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        if threshold < 0.0:
            raise ValueError("threshold must be non-negative")

        super().__init__(model, n_analysis_samples)
        self.period = int(period)
        self.threshold = float(threshold)
        self.step = 0

    @property
    def needs_activations(self) -> bool:
        """Whether the next completed scheduling step needs fresh features."""
        return (self.step + 1) % self.period == 0

    @staticmethod
    @torch.no_grad()
    def _reset_optimizer_state(optimizer: torch.optim.Optimizer, reset_slices) -> None:
        _reset_optimizer_moments(optimizer, reset_slices)

    @torch.no_grad()
    def apply(self, optimizer: torch.optim.Optimizer) -> dict:
        """Run ReDo on schedule and return aggregate dormancy statistics."""
        self.step += 1
        if self.step % self.period != 0:
            return {}

        reset_slices = []
        dormant_count = 0
        feature_count = 0
        layer_masks = []
        for (name, layer), next_layers in zip(
            self.hidden_layers, self.outgoing_layers
        ):
            features = self.features.get(name)
            if features is None or features.numel() == 0:
                continue

            scores = features.mean(dim=0)
            normalized_scores = scores / (scores.mean() + 1e-9)
            # The official mask is <= even at threshold zero: a tiny but
            # positive tanh feature is not an exactly dormant feature.
            dormant = normalized_scores <= self.threshold

            dormant_count += int(dormant.sum().item())
            feature_count += dormant.numel()
            layer_masks.append((layer, next_layers, dormant))

        # Reinitialize all incoming slices before zeroing outgoing slices. This
        # preserves zeroed outgoing connections when adjacent layers recycle.
        for layer, _next_layers, dormant in layer_masks:
            if not torch.any(dormant):
                continue
            # Initialize the FULL shape before selecting rows/channels. Using
            # only the selected slice changes Xavier's fan_out and its scale.
            new_weights = torch.empty_like(layer.weight)
            nn.init.xavier_uniform_(new_weights, gain=1.0)
            layer.weight[dormant, ...] = new_weights[dormant, ...]
            reset_slices.append((layer.weight, (dormant, Ellipsis)))
            if layer.bias is not None:
                layer.bias[dormant] = 0
                reset_slices.append((layer.bias, (dormant,)))

        for layer, next_layers, dormant in layer_masks:
            if not torch.any(dormant):
                continue
            for _, next_layer in next_layers:
                indices = _outgoing_indices(layer, next_layer, dormant)
                next_layer.weight[indices] = 0
                reset_slices.append((next_layer.weight, indices))

        self._reset_optimizer_state(optimizer, reset_slices)
        if dormant_count:
            self.features.clear()
        return {
            "recycled": dormant_count,
            "neurons": feature_count,
            "dormant_ratio": dormant_count / feature_count if feature_count else 0.0,
        }
