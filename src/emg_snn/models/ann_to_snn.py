"""ANN baseline architectures and ANN-to-SNN conversion wrappers."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import snntorch as snn
from snntorch import surrogate


class MediumCNN(nn.Module):
    """Three-layer 1D CNN baseline with BatchNorm, ReLU, and global average pooling."""

    def __init__(self, num_inputs: int = 12, num_classes: int = 18) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(num_inputs, 64, 3, padding=1)
        self.bn1 = nn.BatchNorm1d(64)

        self.conv2 = nn.Conv1d(64, 128, 3, padding=1)
        self.bn2 = nn.BatchNorm1d(128)

        self.conv3 = nn.Conv1d(128, 256, 3, padding=1)
        self.bn3 = nn.BatchNorm1d(256)

        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.dropout(x.mean(dim=2))
        return self.fc(x)


class CNN_TCN(nn.Module):
    """Wide 1D CNN + dilated Temporal Convolutional Network (GELU + LayerNorm)."""

    def __init__(self, num_inputs: int = 12, num_classes: int = 18) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(num_inputs, 128, 3, padding=1)
        self.ln1 = nn.LayerNorm(128)

        self.conv2 = nn.Conv1d(128, 256, 3, padding=1)
        self.ln2 = nn.LayerNorm(256)

        self.conv3 = nn.Conv1d(256, 512, 3, padding=1)
        self.ln3 = nn.LayerNorm(512)

        self.tcn1 = nn.Conv1d(512, 512, kernel_size=3, dilation=2, padding=2)
        self.tcn2 = nn.Conv1d(512, 512, kernel_size=3, dilation=4, padding=4)

        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        x = F.gelu(self.ln1(self.conv1(x).transpose(1, 2))).transpose(1, 2)
        x = F.gelu(self.ln2(self.conv2(x).transpose(1, 2))).transpose(1, 2)
        x = F.gelu(self.ln3(self.conv3(x).transpose(1, 2))).transpose(1, 2)
        x = F.gelu(self.tcn1(x))
        x = F.gelu(self.tcn2(x))
        x = self.dropout(x.mean(dim=2))
        return self.fc(x)


class CNN_TCN_Improved(nn.Module):
    """ReLU + BatchNorm + Residual dilated TCN architecture optimized for ANN accuracy."""

    def __init__(self, num_inputs: int = 12, num_classes: int = 18) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(num_inputs, 128, 3, padding=1)
        self.bn1 = nn.BatchNorm1d(128)

        self.conv2 = nn.Conv1d(128, 256, 3, padding=1)
        self.bn2 = nn.BatchNorm1d(256)

        self.conv3 = nn.Conv1d(256, 512, 3, padding=1)
        self.bn3 = nn.BatchNorm1d(512)

        self.tcn1 = nn.Conv1d(512, 512, kernel_size=3, dilation=2, padding=2)
        self.bn_tcn1 = nn.BatchNorm1d(512)

        self.tcn2 = nn.Conv1d(512, 512, kernel_size=3, dilation=4, padding=4)
        self.bn_tcn2 = nn.BatchNorm1d(512)

        self.dropout = nn.Dropout(0.4)
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))

        identity = x
        x = F.relu(self.bn_tcn1(self.tcn1(x)))
        x = F.relu(self.bn_tcn2(self.tcn2(x)))
        x = x + identity

        x = self.dropout(x.mean(dim=2))
        return self.fc(x)


class SNNFromANN(nn.Module):
    """Output-layer LIF conversion wrapper for ``MediumCNN`` or ``CNN_TCN``."""

    def __init__(
        self,
        ann_model: MediumCNN | CNN_TCN,
        timesteps: int = 50,
        beta: float = 0.9,
    ) -> None:
        super().__init__()
        self.timesteps = timesteps
        self.ann_model = ann_model
        self.num_classes = ann_model.fc.out_features
        self.is_tcn = isinstance(ann_model, CNN_TCN)
        self.lif = snn.Leaky(beta=beta)

    def _extract_features(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        if self.is_tcn:
            m = self.ann_model
            x = F.gelu(m.ln1(m.conv1(x).transpose(1, 2))).transpose(1, 2)
            x = F.gelu(m.ln2(m.conv2(x).transpose(1, 2))).transpose(1, 2)
            x = F.gelu(m.ln3(m.conv3(x).transpose(1, 2))).transpose(1, 2)
            x = F.gelu(m.tcn1(x))
            x = F.gelu(m.tcn2(x))
            return m.fc(x.mean(dim=2))

        m = self.ann_model
        x = F.relu(m.bn1(m.conv1(x)))
        x = F.relu(m.bn2(m.conv2(x)))
        x = F.relu(m.bn3(m.conv3(x)))
        return m.fc(x.mean(dim=2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Integrate output-layer LIF spikes over ``timesteps``."""
        batch_size = x.size(0)
        spk_sum = torch.zeros(batch_size, self.num_classes, device=x.device)
        mem = self.lif.init_leaky()

        fc_out = self._extract_features(x)
        if self.is_tcn:
            fc_out = fc_out / (fc_out.max() + 1e-6)

        for _ in range(self.timesteps):
            spk, mem = self.lif(fc_out, mem)
            spk_sum = spk_sum + spk

        return spk_sum


class SNNFromANNV2(nn.Module):
    """Per-layer LIF conversion of ``CNN_TCN_Improved`` with activation normalization."""

    def __init__(
        self,
        ann: CNN_TCN_Improved,
        timesteps: int = 100,
        beta: float = 0.9,
        layer_threshold: float = 0.5,
        output_threshold: float = 1.0,
    ) -> None:
        super().__init__()
        self.timesteps = timesteps
        self.num_classes = ann.fc.out_features

        self.conv1 = ann.conv1
        self.bn1 = ann.bn1
        self.conv2 = ann.conv2
        self.bn2 = ann.bn2
        self.conv3 = ann.conv3
        self.bn3 = ann.bn3
        self.tcn1 = ann.tcn1
        self.bn_tcn1 = ann.bn_tcn1
        self.tcn2 = ann.tcn2
        self.bn_tcn2 = ann.bn_tcn2
        self.fc = ann.fc

        spike_grad = surrogate.fast_sigmoid(slope=25)
        self.lif1 = snn.Leaky(beta=beta, spike_grad=spike_grad, threshold=layer_threshold)
        self.lif2 = snn.Leaky(beta=beta, spike_grad=spike_grad, threshold=layer_threshold)
        self.lif3 = snn.Leaky(beta=beta, spike_grad=spike_grad, threshold=layer_threshold)
        self.lif4 = snn.Leaky(beta=beta, spike_grad=spike_grad, threshold=layer_threshold)
        self.lif5 = snn.Leaky(beta=beta, spike_grad=spike_grad, threshold=layer_threshold)
        self.lif_out = snn.Leaky(
            beta=beta, spike_grad=spike_grad, threshold=output_threshold
        )

    @staticmethod
    def _norm_act(tensor: torch.Tensor) -> torch.Tensor:
        return tensor / (tensor.abs().max() + 1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.size(0)
        x = x.transpose(1, 2)

        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()
        mem3 = self.lif3.init_leaky()
        mem4 = self.lif4.init_leaky()
        mem5 = self.lif5.init_leaky()
        mem_out = self.lif_out.init_leaky()

        spike_sum = torch.zeros(batch_size, self.num_classes, device=x.device)

        for _ in range(self.timesteps):
            spk1, mem1 = self.lif1(self._norm_act(self.bn1(self.conv1(x))), mem1)
            spk2, mem2 = self.lif2(self._norm_act(self.bn2(self.conv2(spk1))), mem2)
            spk3, mem3 = self.lif3(self._norm_act(self.bn3(self.conv3(spk2))), mem3)

            identity = spk3
            spk4, mem4 = self.lif4(self._norm_act(self.bn_tcn1(self.tcn1(spk3))), mem4)
            spk5, mem5 = self.lif5(self._norm_act(self.bn_tcn2(self.tcn2(spk4))), mem5)

            spk5_res = spk5 + identity * 0.3
            pooled = spk5_res.mean(dim=2)
            out_fc = self._norm_act(self.fc(pooled))
            spk_out, mem_out = self.lif_out(out_fc, mem_out)
            spike_sum = spike_sum + spk_out

        return spike_sum
