"""The two networks. Both read band-passed bipolar signals in microvolt (windows x 18 x 5,000).

The strong one draws them as one picture for a pretrained image network. The small one is trained
from scratch and serves as a check that a conclusion does not depend on the network.
"""

import torch
from torch import nn

from eegvotes import CLASSES
from eegvotes.signals import BIPOLAR, ELECTRODES, STORED_RATE

LARGEST = 1000.0  # microvolt, limit after the filter
AMPLITUDES = (30.0, 120.0, 480.0)  # microvolt, the same signal is shown at three sensitivities


def band_pass(signals, low=0.5, high=20.0, rate=STORED_RATE, edge=5):
    """Zero-phase filter with smooth borders. The ends are mirrored for `edge` seconds."""
    pad = edge * rate
    ends = signals[..., 1 : pad + 1].flip(-1), signals[..., -pad - 1 : -1].flip(-1)
    longer = torch.cat([ends[0], signals, ends[1]], -1)
    hertz = torch.fft.rfftfreq(longer.shape[-1], 1 / rate, device=signals.device)
    rise = ((hertz - 0.5 * low) / (0.5 * low)).clamp(0, 1)
    fall = ((1.2 * high - hertz) / (0.2 * high)).clamp(0, 1)
    gain = torch.sin(rise * torch.pi / 2) ** 2 * torch.sin(fall * torch.pi / 2) ** 2
    return torch.fft.irfft(torch.fft.rfft(longer) * gain, n=longer.shape[-1])[..., pad:-pad]


def network_input(stored, low=0.5, high=20.0):
    """Stored windows (n x 20 electrodes and EKG x time) as the input of the networks."""
    first = [ELECTRODES.index(a) for a, _ in BIPOLAR]
    second = [ELECTRODES.index(b) for _, b in BIPOLAR]
    stored = stored.float()
    return band_pass(stored[:, first] - stored[:, second], low, high).clamp(-LARGEST, LARGEST)


def sensitivities(signals):
    """The signals at three sensitivities (n x 3 x channels x time), each limited to -1 to 1."""
    return torch.stack([(signals / a).clamp(-1, 1) for a in AMPLITUDES], 1)


def picture(signals, thickness=8):
    """Two time scales in one picture (n x 3 x 288 x 1,000).

    Every channel is a band of `thickness` rows, its voltage is the brightness. The upper half
    shows the central ten seconds at 100 samples per second, the lower half all 50 seconds at 20.
    """
    middle = signals.shape[-1] // 2
    centre = signals[..., middle - 500 : middle + 500]
    whole = nn.functional.avg_pool1d(signals, signals.shape[-1] // 1000)
    both = sensitivities(torch.cat([centre, whole], 1))
    return both.repeat_interleave(thickness, dim=2)


class PictureNetwork(nn.Module):
    """An image network of the timm package that looks at the picture of the signals."""

    def __init__(self, name, dropout=0.2, pretrained=True):
        super().__init__()
        import timm

        self.backbone = timm.create_model(
            name, pretrained=pretrained, num_classes=len(CLASSES), drop_rate=dropout
        )

    def forward(self, signals):
        return self.backbone(picture(signals).contiguous(memory_format=torch.channels_last))


class Block(nn.Module):
    """Two convolutions along time with a shortcut. The first one halves the time steps."""

    def __init__(self, before, after, kernel=7):
        super().__init__()
        along = {"kernel_size": (1, kernel), "padding": (0, kernel // 2), "bias": False}
        self.body = nn.Sequential(
            nn.Conv2d(before, after, stride=(1, 2), **along),
            nn.BatchNorm2d(after),
            nn.ReLU(inplace=True),
            nn.Conv2d(after, after, **along),
            nn.BatchNorm2d(after),
        )
        self.shortcut = nn.Sequential(
            nn.AvgPool2d((1, 2), ceil_mode=True), nn.Conv2d(before, after, 1, bias=False)
        )

    def forward(self, x):
        return nn.functional.relu(self.body(x) + self.shortcut(x))


class SmallNetwork(nn.Module):
    """First the same filters for every channel, then all channels together, then time is pooled."""

    def __init__(self, dropout=0.2):
        super().__init__()
        self.each = nn.Sequential(Block(len(AMPLITUDES), 24), Block(24, 32), Block(32, 48))
        self.together = nn.Sequential(
            nn.Conv2d(48, 192, (len(BIPOLAR), 1), bias=False), nn.BatchNorm2d(192), nn.ReLU()
        )
        self.later = nn.Sequential(Block(192, 192), Block(192, 192), Block(192, 256))
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(3 * 256, len(CLASSES)))

    def forward(self, signals):
        x = self.later(self.together(self.each(sensitivities(signals))))[:, :, 0]
        fifth = x.shape[-1] // 5
        centre = x[..., 2 * fifth : x.shape[-1] - 2 * fifth]
        return self.head(torch.cat([x.mean(-1), centre.mean(-1), centre.amax(-1)], 1))


def build(name, dropout=0.2, pretrained=True):
    """`small`, or the name of an image network of the timm package."""
    if name == "small":
        return SmallNetwork(dropout)
    return PictureNetwork(name, dropout, pretrained)
