"""Controlled Feed-Forward LIF SNN vs. Recurrent LIF SNN architectures."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate


class _BaseProposalSNN(nn.Module):
    """Shared input/output readout scaffold for Feed-Forward vs. Recurrent LIF comparison."""

    def __init__(
        self,
        input_size: int = 24,
        hidden_size: int = 128,
        num_classes: int = 17,
        beta: float = 0.9,
        threshold: float = 1.0,
        grad_slope: float = 25.0,
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        self.spike_grad = surrogate.fast_sigmoid(slope=grad_slope)

        self.fc_in = nn.Linear(input_size, hidden_size)
        self.fc_out = nn.Linear(hidden_size, num_classes)
        self.lif_out = snn.Leaky(
            beta=beta, threshold=threshold, spike_grad=self.spike_grad
        )

    def _init_hidden_state(self):
        raise NotImplementedError

    def _step_hidden(self, current: torch.Tensor, state):
        raise NotImplementedError

    def forward_with_spike_breakdown(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run BPTT and return ``(spk_out_rec, hidden_spikes_per_sample, output_spikes_per_sample)``."""
        hidden_state = self._init_hidden_state()
        mem_out = self.lif_out.init_leaky()

        spk_out_rec = []
        hidden_spikes = torch.zeros(x.size(0), device=x.device, dtype=x.dtype)
        output_spikes = torch.zeros(x.size(0), device=x.device, dtype=x.dtype)

        for t in range(x.shape[1]):
            cur_in = self.fc_in(x[:, t, :])
            spk_hid, hidden_state = self._step_hidden(cur_in, hidden_state)

            cur_out = self.fc_out(spk_hid)
            spk_out, mem_out = self.lif_out(cur_out, mem_out)

            hidden_spikes = hidden_spikes + spk_hid.sum(dim=1)
            output_spikes = output_spikes + spk_out.sum(dim=1)
            spk_out_rec.append(spk_out)

        return torch.stack(spk_out_rec, dim=0), hidden_spikes, output_spikes

    def forward_with_spikes(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run BPTT over ``(B, T, input_size)`` spikes and return ``(spk_out_rec, total_spikes_per_sample)``."""
        spk_out_rec, hidden_spikes, output_spikes = self.forward_with_spike_breakdown(x)
        return spk_out_rec, hidden_spikes + output_spikes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return output spike train ``(T, B, num_classes)`` for loss/prediction."""
        spk_out_rec, _ = self.forward_with_spikes(x)
        return spk_out_rec


class FeedForwardSNN(_BaseProposalSNN):
    """Baseline feed-forward SNN (1 LIF hidden layer -> 17-class LIF output layer)."""

    def __init__(
        self,
        input_size: int = 24,
        hidden_size: int = 128,
        num_classes: int = 17,
        beta: float = 0.9,
        threshold: float = 1.0,
        grad_slope: float = 25.0,
    ) -> None:
        super().__init__(
            input_size=input_size,
            hidden_size=hidden_size,
            num_classes=num_classes,
            beta=beta,
            threshold=threshold,
            grad_slope=grad_slope,
        )
        self.lif_hidden = snn.Leaky(
            beta=beta, threshold=threshold, spike_grad=self.spike_grad
        )

    def _init_hidden_state(self):
        return self.lif_hidden.init_leaky()

    def _step_hidden(self, current: torch.Tensor, mem_hid):
        return self.lif_hidden(current, mem_hid)


class RecurrentSNN(_BaseProposalSNN):
    """Recurrent LIF SNN (`snn.RLeaky` hidden layer -> 17-class LIF output layer)."""

    def __init__(
        self,
        input_size: int = 24,
        hidden_size: int = 128,
        num_classes: int = 17,
        beta: float = 0.9,
        threshold: float = 1.0,
        grad_slope: float = 25.0,
    ) -> None:
        super().__init__(
            input_size=input_size,
            hidden_size=hidden_size,
            num_classes=num_classes,
            beta=beta,
            threshold=threshold,
            grad_slope=grad_slope,
        )
        self.rlif_hidden = snn.RLeaky(
            beta=beta,
            threshold=threshold,
            spike_grad=self.spike_grad,
            all_to_all=True,
            linear_features=hidden_size,
            learn_recurrent=True,
        )

    def _init_hidden_state(self):
        return self.rlif_hidden.init_rleaky()

    def _step_hidden(self, current: torch.Tensor, state):
        spk_hid, mem_hid = state
        spk_next, mem_next = self.rlif_hidden(current, spk_hid, mem_hid)
        return spk_next, (spk_next, mem_next)
