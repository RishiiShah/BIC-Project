"""Convolutional and Temporal Convolutional Spiking Neural Network architectures."""

from __future__ import annotations

import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate


class MultiClassConvSNN(nn.Module):
    """3-layer 1D Convolutional SNN with BatchNorm and LIF neurons for 18-class BPTT."""

    def __init__(
        self,
        num_inputs: int = 12,
        num_classes: int = 18,
        beta: float = 0.9,
        grad_slope: float = 25.0,
    ) -> None:
        super().__init__()
        grad = surrogate.fast_sigmoid(grad_slope)

        self.c1 = nn.Conv1d(num_inputs, 64, 3, padding=1)
        self.b1 = nn.BatchNorm1d(64)
        self.l1 = snn.Leaky(beta=beta, spike_grad=grad)

        self.c2 = nn.Conv1d(64, 128, 3, padding=1)
        self.b2 = nn.BatchNorm1d(128)
        self.l2 = snn.Leaky(beta=beta, spike_grad=grad)

        self.c3 = nn.Conv1d(128, 256, 3, padding=1)
        self.b3 = nn.BatchNorm1d(256)
        self.l3 = snn.Leaky(beta=beta, spike_grad=grad)

        self.dropout = nn.Dropout(0.4)
        self.fc = nn.Linear(256, num_classes)
        self.l4 = snn.Leaky(beta=beta, spike_grad=grad)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Process ``(B, T, C)`` sequence step-by-step and return ``(T, B, num_classes)``."""
        mem1 = self.l1.init_leaky()
        mem2 = self.l2.init_leaky()
        mem3 = self.l3.init_leaky()
        mem4 = self.l4.init_leaky()

        spk_rec = []
        for t in range(x.shape[1]):
            cur = x[:, t, :].unsqueeze(2)

            s1, mem1 = self.l1(self.b1(self.c1(cur)), mem1)
            s2, mem2 = self.l2(self.b2(self.c2(s1)), mem2)
            s3, mem3 = self.l3(self.b3(self.c3(s2)), mem3)

            flat = self.dropout(s3.mean(dim=2))
            s4, mem4 = self.l4(self.fc(flat), mem4)
            spk_rec.append(s4)

        return torch.stack(spk_rec, dim=0)


class SpikingCNN(nn.Module):
    """Lightweight rate-coded Spiking CNN + dilated TCN trained via surrogate gradients."""

    def __init__(
        self,
        num_inputs: int = 12,
        num_classes: int = 18,
        beta: float = 0.9,
        threshold: float = 1.0,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes

        self.conv1 = nn.Conv1d(num_inputs, 64, kernel_size=3, padding=1, bias=False)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=3, padding=1, bias=False)
        self.conv3 = nn.Conv1d(128, 256, kernel_size=3, padding=1, bias=False)
        self.tcn1 = nn.Conv1d(256, 256, kernel_size=3, dilation=2, padding=2, bias=False)
        self.fc = nn.Linear(256, num_classes, bias=False)

        self.lif1 = snn.Leaky(beta=beta, threshold=threshold)
        self.lif2 = snn.Leaky(beta=beta, threshold=threshold)
        self.lif3 = snn.Leaky(beta=beta, threshold=threshold)
        self.lif4 = snn.Leaky(beta=beta, threshold=threshold)
        self.lif_out = snn.Leaky(beta=beta, threshold=threshold)

    def forward(self, spike_train: torch.Tensor) -> torch.Tensor:
        """Process ``(timesteps, B, T, C)`` Poisson spike trains and return ``(B, num_classes)``."""
        timesteps = spike_train.size(0)
        batch_size = spike_train.size(1)

        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()
        mem3 = self.lif3.init_leaky()
        mem4 = self.lif4.init_leaky()
        mem_out = self.lif_out.init_leaky()

        spike_counts = torch.zeros(
            batch_size, self.num_classes, device=spike_train.device
        )

        for t in range(timesteps):
            x = spike_train[t].transpose(1, 2)
            spk1, mem1 = self.lif1(self.conv1(x), mem1)
            spk2, mem2 = self.lif2(self.conv2(spk1), mem2)
            spk3, mem3 = self.lif3(self.conv3(spk2), mem3)
            spk4, mem4 = self.lif4(self.tcn1(spk3), mem4)

            pooled = spk4.mean(dim=2)
            spk_out, mem_out = self.lif_out(self.fc(pooled), mem_out)
            spike_counts = spike_counts + spk_out

        return spike_counts


class DirectTrainedSNN(nn.Module):
    """Deep Conv1D + Residual Dilated TCN Spiking Neural Network trained directly with BPTT."""

    def __init__(
        self,
        num_inputs: int = 12,
        num_classes: int = 18,
        timesteps: int = 50,
        beta: float = 0.9,
        grad_slope: float = 25.0,
    ) -> None:
        super().__init__()
        self.timesteps = timesteps
        spike_grad = surrogate.fast_sigmoid(slope=grad_slope)

        self.conv1 = nn.Conv1d(num_inputs, 128, 3, padding=1)
        self.bn1 = nn.BatchNorm1d(128)
        self.lif1 = snn.Leaky(beta=beta, spike_grad=spike_grad)

        self.conv2 = nn.Conv1d(128, 256, 3, padding=1)
        self.bn2 = nn.BatchNorm1d(256)
        self.lif2 = snn.Leaky(beta=beta, spike_grad=spike_grad)

        self.conv3 = nn.Conv1d(256, 512, 3, padding=1)
        self.bn3 = nn.BatchNorm1d(512)
        self.lif3 = snn.Leaky(beta=beta, spike_grad=spike_grad)

        self.tcn1 = nn.Conv1d(512, 512, kernel_size=3, dilation=2, padding=2)
        self.bn_tcn1 = nn.BatchNorm1d(512)
        self.lif4 = snn.Leaky(beta=beta, spike_grad=spike_grad)

        self.tcn2 = nn.Conv1d(512, 512, kernel_size=3, dilation=4, padding=4)
        self.bn_tcn2 = nn.BatchNorm1d(512)
        self.lif5 = snn.Leaky(beta=beta, spike_grad=spike_grad)

        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(512, num_classes)
        self.lif_out = snn.Leaky(beta=beta, spike_grad=spike_grad)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run ``timesteps`` recurrent spiking steps over ``(B, T, C)`` inputs."""
        x = x.transpose(1, 2)

        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()
        mem3 = self.lif3.init_leaky()
        mem4 = self.lif4.init_leaky()
        mem5 = self.lif5.init_leaky()
        mem_out = self.lif_out.init_leaky()

        spk_rec = []
        for _ in range(self.timesteps):
            spk1, mem1 = self.lif1(self.bn1(self.conv1(x)), mem1)
            spk2, mem2 = self.lif2(self.bn2(self.conv2(spk1)), mem2)
            spk3, mem3 = self.lif3(self.bn3(self.conv3(spk2)), mem3)

            identity = spk3
            spk4, mem4 = self.lif4(self.bn_tcn1(self.tcn1(spk3)), mem4)
            spk5, mem5 = self.lif5(self.bn_tcn2(self.tcn2(spk4)), mem5)
            spk5 = spk5 + identity * 0.3

            pooled = self.dropout(spk5.mean(dim=2))
            spk_out, mem_out = self.lif_out(self.fc(pooled), mem_out)
            spk_rec.append(spk_out)

        return torch.stack(spk_rec, dim=0)
