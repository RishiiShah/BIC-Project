"""From-scratch NumPy Spiking Neural Network layers and ensemble architectures."""

from __future__ import annotations

import numpy as np


class Conv1DLIFNeurons:
    """1D Convolutional Leaky Integrate-and-Fire layer implemented in pure NumPy."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        vdecay: float = 0.8,
        vth: float = 0.5,
    ) -> None:
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.vdecay = vdecay
        self.vth = vth
        self.kernels = np.random.randn(out_channels, in_channels, kernel_size) * 0.1
        self.volt: np.ndarray | None = None
        self.spike: np.ndarray | None = None

    def __call__(self, input_spikes: np.ndarray) -> np.ndarray:
        """Apply temporal 1D convolution followed by LIF thresholding.

        Args:
            input_spikes: Array of shape ``(timesteps, in_channels)``.

        Returns:
            Output spike array of shape ``(timesteps - kernel_size + 1, out_channels)``.
        """
        timesteps, _ = input_spikes.shape
        out_t = timesteps - self.kernel_size + 1

        if self.volt is None or self.volt.shape != (out_t, self.out_channels):
            self.volt = np.zeros((out_t, self.out_channels), dtype=np.float32)
            self.spike = np.zeros((out_t, self.out_channels), dtype=np.float32)

        output = np.zeros((out_t, self.out_channels), dtype=np.float32)
        for t in range(out_t):
            window_t = input_spikes[t : t + self.kernel_size].T
            for oc in range(self.out_channels):
                conv_sum = float(np.sum(self.kernels[oc] * window_t))
                self.volt[t, oc] = self.vdecay * self.volt[t, oc] + conv_sum
                if self.volt[t, oc] >= self.vth:
                    self.spike[t, oc] = 1.0
                    self.volt[t, oc] = 0.0
                    output[t, oc] = 1.0
        return output

    def reset(self) -> None:
        self.volt = None
        self.spike = None


class PoolingLayer:
    """Temporal max pooling across spike train windows."""

    def __init__(self, pool_size: int = 2) -> None:
        self.pool_size = pool_size

    def __call__(self, spike_input: np.ndarray) -> np.ndarray:
        timesteps, channels = spike_input.shape
        out_t = timesteps // self.pool_size
        pooled = np.zeros((out_t, channels), dtype=np.float32)
        for t in range(out_t):
            start = t * self.pool_size
            pooled[t] = np.max(spike_input[start : start + self.pool_size], axis=0)
        return pooled


class LIFNeurons:
    """Vectorized NumPy Leaky Integrate-and-Fire neuron population."""

    def __init__(self, dimension: int, vdecay: float, vth: float) -> None:
        self.dimension = dimension
        self.vdecay = vdecay
        self.vth = vth
        self.volt = np.zeros(self.dimension, dtype=np.float32)
        self.spike = np.zeros(self.dimension, dtype=np.float32)

    def __call__(self, psp_input: np.ndarray) -> np.ndarray:
        self.volt = self.vdecay * self.volt + psp_input
        self.spike = (self.volt >= self.vth).astype(np.float32)
        self.volt[self.spike == 1.0] = 0.0
        return self.spike

    def reset(self) -> None:
        self.volt.fill(0.0)
        self.spike.fill(0.0)


class DenseLayer:
    """Non-negative clipped fully connected synapse matrix in pure NumPy."""

    def __init__(self, in_dim: int, out_dim: int, learning_rate: float = 0.001) -> None:
        scale = np.sqrt(2.0 / (in_dim + out_dim))
        self.weights = np.clip(np.random.randn(out_dim, in_dim) * scale, 0.0, 1.0)
        self.lr = learning_rate

    def __call__(self, spike_input: np.ndarray) -> np.ndarray:
        return np.dot(self.weights, spike_input)

    def update(self, gradient: np.ndarray) -> None:
        self.weights = np.clip(self.weights + self.lr * gradient, 0.0, 2.0)


class DeepConvSNN:
    """Pure NumPy Convolutional SNN (`Conv1D -> Pool -> Conv1D -> Pool -> Dense -> LIF`)."""

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        timesteps: int,
        conv1_channels: int = 32,
        conv2_channels: int = 64,
        hidden_dim: int = 256,
        vdecay: float = 0.8,
        vth: float = 0.4,
        learning_rate: float = 0.002,
    ) -> None:
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.timesteps = timesteps
        self.lr = learning_rate

        self.conv1 = Conv1DLIFNeurons(in_channels, conv1_channels, 3, vdecay=vdecay, vth=vth)
        self.pool1 = PoolingLayer(pool_size=2)
        self.conv2 = Conv1DLIFNeurons(conv1_channels, conv2_channels, 3, vdecay=vdecay, vth=vth)
        self.pool2 = PoolingLayer(pool_size=2)

        t_after_pool1 = (timesteps - 2) // 2
        t_after_pool2 = (t_after_pool1 - 2) // 2
        self.flatten_dim = max(1, t_after_pool2) * conv2_channels

        self.fc1 = DenseLayer(self.flatten_dim, hidden_dim, learning_rate)
        self.lif_hidden = LIFNeurons(hidden_dim, vdecay, vth)
        self.fc2 = DenseLayer(hidden_dim, num_classes, learning_rate)
        self.lif_output = LIFNeurons(num_classes, vdecay, vth)

        self.last_conv_output: np.ndarray | None = None
        self.last_hidden_spikes: np.ndarray | None = None
        self.last_output_spikes: np.ndarray | None = None

    def reset_state(self) -> None:
        self.conv1.reset()
        self.conv2.reset()
        self.lif_hidden.reset()
        self.lif_output.reset()

    def __call__(self, spike_input: np.ndarray) -> np.ndarray:
        self.reset_state()
        pool1_out = self.pool1(self.conv1(spike_input))
        pool2_out = self.pool2(self.conv2(pool1_out))

        flattened = pool2_out.flatten()
        self.last_conv_output = flattened

        hidden_spikes = self.lif_hidden(self.fc1(flattened))
        self.last_hidden_spikes = hidden_spikes

        output_spikes = self.lif_output(self.fc2(hidden_spikes))
        self.last_output_spikes = output_spikes
        return output_spikes

    def train_step(self, correct_class_idx: int) -> None:
        """Apply single-sample spike-error backpropagation to dense layers."""
        if (
            self.last_output_spikes is None
            or self.last_hidden_spikes is None
            or self.last_conv_output is None
        ):
            return

        target = np.zeros(self.num_classes, dtype=np.float32)
        target[correct_class_idx] = 1.0
        error = target - self.last_output_spikes

        if np.sum(self.last_hidden_spikes) > 0:
            self.fc2.update(np.outer(error, self.last_hidden_spikes))

        hidden_error = np.dot(self.fc2.weights.T, error)
        if np.sum(self.last_conv_output) > 0:
            self.fc1.update(np.outer(hidden_error, self.last_conv_output))

        self.conv1.kernels *= 0.9999
        self.conv2.kernels *= 0.9999


class HierarchicalSNNEnsemble:
    """Ensemble of class-partitioned ``DeepConvSNN`` experts in pure NumPy."""

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        timesteps: int,
        num_experts: int = 3,
    ) -> None:
        self.num_classes = num_classes
        self.num_experts = num_experts
        classes_per_expert = max(1, num_classes // num_experts)
        self.expert_class_ranges = []
        self.experts = []

        for idx in range(num_experts):
            start = idx * classes_per_expert
            end = start + classes_per_expert if idx < num_experts - 1 else num_classes
            self.expert_class_ranges.append((start, end))
            expert = DeepConvSNN(
                in_channels=in_channels,
                num_classes=max(1, end - start),
                timesteps=timesteps,
                conv1_channels=16,
                conv2_channels=32,
                hidden_dim=128,
                learning_rate=0.003,
            )
            self.experts.append(expert)

    def __call__(self, spike_input: np.ndarray) -> np.ndarray:
        combined = np.zeros(self.num_classes, dtype=np.float32)
        for (start, end), expert in zip(self.expert_class_ranges, self.experts):
            combined[start:end] = expert(spike_input)
        return combined

    def train_step(self, correct_class_idx: int) -> None:
        for (start, end), expert in zip(self.expert_class_ranges, self.experts):
            if start <= correct_class_idx < end:
                expert.train_step(correct_class_idx - start)
                break
