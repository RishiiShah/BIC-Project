"""Pure Spiking Neural Network architectures (direct current injection and rate-coded MLP)."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate


class DirectPureSNN(nn.Module):
    """Three-layer fully connected SNN using direct analog EMG current injection.

    Architecture: ``num_inputs -> hidden_size -> hidden_size -> num_outputs`` with
    Leaky Integrate-and-Fire (LIF) neurons and Fast Sigmoid surrogate gradients.
    """

    def __init__(
        self,
        num_inputs: int = 12,
        hidden_size: int = 128,
        num_outputs: int = 5,
        v_decay: float = 0.8,
        threshold: float = 0.25,
        grad_slope: float = 25.0,
    ) -> None:
        super().__init__()
        spike_grad = surrogate.fast_sigmoid(slope=grad_slope)

        self.fc1 = nn.Linear(num_inputs, hidden_size)
        self.lif1 = snn.Leaky(beta=v_decay, threshold=threshold, spike_grad=spike_grad)

        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.lif2 = snn.Leaky(beta=v_decay, threshold=threshold, spike_grad=spike_grad)

        self.fc3 = nn.Linear(hidden_size, num_outputs)
        self.lif3 = snn.Leaky(beta=v_decay, threshold=threshold, spike_grad=spike_grad)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run BPTT forward pass over EMG sequence ``(B, T, C)``.

        Returns:
            Output spike train tensor of shape ``(T, B, num_outputs)``.
        """
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()
        mem3 = self.lif3.init_leaky()
        spk3_rec = []

        for step in range(x.shape[1]):
            cur1 = self.fc1(x[:, step, :])
            spk1, mem1 = self.lif1(cur1, mem1)

            cur2 = self.fc2(spk1)
            spk2, mem2 = self.lif2(cur2, mem2)

            cur3 = self.fc3(spk2)
            spk3, mem3 = self.lif3(cur3, mem3)

            spk3_rec.append(spk3)

        return torch.stack(spk3_rec, dim=0)


class RatePureSNN(nn.Module):
    """Multi-layer perceptron SNN operating on flattened Poisson rate-encoded spike trains."""

    def __init__(
        self,
        input_size: int = 600,
        hidden_sizes: Sequence[int] = (512, 256, 128),
        num_classes: int = 5,
        beta: float = 0.9,
        threshold: float = 1.0,
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.num_classes = num_classes

        self.fc_layers = nn.ModuleList()
        self.lif_neurons = nn.ModuleList()

        prev_size = input_size
        for hidden_size in hidden_sizes:
            self.fc_layers.append(nn.Linear(prev_size, hidden_size, bias=False))
            self.lif_neurons.append(snn.Leaky(beta=beta, threshold=threshold))
            prev_size = hidden_size

        self.fc_out = nn.Linear(prev_size, num_classes, bias=False)
        self.lif_out = snn.Leaky(beta=beta, threshold=threshold)

    def forward(self, spike_train: torch.Tensor) -> torch.Tensor:
        """Accumulate output spikes across ``(timesteps, B, T, C)`` rate-coded inputs.

        Returns:
            Spike count tensor of shape ``(B, num_classes)``.
        """
        timesteps = spike_train.size(0)
        batch_size = spike_train.size(1)

        mem_states = [neuron.init_leaky() for neuron in self.lif_neurons]
        mem_out = self.lif_out.init_leaky()
        spike_counts = torch.zeros(
            batch_size, self.num_classes, device=spike_train.device
        )

        for t in range(timesteps):
            x = spike_train[t].reshape(batch_size, -1)
            for idx, (fc_layer, lif_neuron) in enumerate(
                zip(self.fc_layers, self.lif_neurons)
            ):
                cur = fc_layer(x)
                spk, mem_states[idx] = lif_neuron(cur, mem_states[idx])
                x = spk

            cur_out = self.fc_out(x)
            spk_out, mem_out = self.lif_out(cur_out, mem_out)
            spike_counts = spike_counts + spk_out

        return spike_counts
