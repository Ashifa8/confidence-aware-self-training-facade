"""
models.py

Build the segmentation network, with an optional attention block.

The baseline is DeepLabV3+ with a ResNet-50 encoder pretrained on ImageNet,
taken from the `segmentation_models_pytorch` library. DeepLabV3+ is chosen
because it is the architecture almost every semi-supervised segmentation
paper of 2023-2025 uses for its ResNet experiments (UniMatch, AugSeg,
AllSpark and others), which makes the numbers here comparable in spirit to
that literature.

The facade-aware changes of this project (strip pooling, coordinate
attention, boundary head) live in modules.py and are switched on here.

Classical attention blocks are kept for the ablation table. One of them is
scSE, "concurrent spatial and channel squeeze and excitation" (Roy, Navab
and Wachinger, MICCAI 2018), which was designed for segmentation rather than
classification and recalibrates both which channels and which locations
matter. Plain SE (Hu et al., CVPR 2018) and CBAM (Woo et al., ECCV 2018) are
also provided so the ablation can compare them.

A warning worth keeping in mind: with 42 labelled images at the 10 percent
setting, the difference an attention block makes is often smaller than the
spread across seeds. That is why every configuration is run with three seeds
and reported as mean plus or minus standard deviation.
"""

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn

from modules import BoundaryHead, CoordAtt, StripPoolingBranch


class SEBlock(nn.Module):
    """
    Channel attention: squeeze-and-excitation (Hu et al., CVPR 2018).

    Each channel is reduced to a single number by global average pooling, a
    small two-layer network turns those numbers into gates in 0..1, and every
    channel is multiplied by its gate. The network can therefore turn down
    feature maps that are not useful for the current image.
    """

    def __init__(self, channels, reduction=16):
        """
        Args:
            channels (int): number of input channels.
            reduction (int): how much the bottleneck shrinks the channels.
        """
        super().__init__()
        hidden = max(1, channels // reduction)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        """Scale each channel of `x` by its learned gate."""
        return x * self.gate(x)


class SpatialSEBlock(nn.Module):
    """
    Spatial attention: the sSE half of scSE (Roy et al., MICCAI 2018).

    A single 1x1 convolution produces one value per pixel, which becomes a
    gate for that location. For facades this is the more interesting half:
    it lets the network emphasise the thin horizontal bands where sills and
    moldings live.
    """

    def __init__(self, channels):
        """
        Args:
            channels (int): number of input channels.
        """
        super().__init__()
        self.gate = nn.Sequential(nn.Conv2d(channels, 1, kernel_size=1), nn.Sigmoid())

    def forward(self, x):
        """Scale each spatial location of `x` by its learned gate."""
        return x * self.gate(x)


class SCSEBlock(nn.Module):
    """
    Concurrent spatial and channel SE (Roy et al., MICCAI 2018).

    Runs the channel gate and the spatial gate on the same input and keeps
    the larger response at every position. The paper reports that this
    combination beats either half alone on segmentation tasks.
    """

    def __init__(self, channels, reduction=16):
        """
        Args:
            channels (int): number of input channels.
            reduction (int): bottleneck ratio for the channel branch.
        """
        super().__init__()
        self.channel_gate = SEBlock(channels, reduction)
        self.spatial_gate = SpatialSEBlock(channels)

    def forward(self, x):
        """Return the element-wise maximum of the two recalibrated inputs."""
        return torch.max(self.channel_gate(x), self.spatial_gate(x))


class CBAMBlock(nn.Module):
    """
    Convolutional block attention module (Woo et al., ECCV 2018).

    Applies channel attention first and spatial attention second, in series
    rather than in parallel. The channel branch uses both average and max
    pooling; the spatial branch builds its map from the channel-wise average
    and maximum.
    """

    def __init__(self, channels, reduction=16, kernel_size=7):
        """
        Args:
            channels (int): number of input channels.
            reduction (int): bottleneck ratio for the channel branch.
            kernel_size (int): convolution size for the spatial branch.
        """
        super().__init__()
        hidden = max(1, channels // reduction)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1),
        )
        self.spatial = nn.Conv2d(2, 1, kernel_size=kernel_size,
                                 padding=kernel_size // 2)

    def forward(self, x):
        """Apply channel attention, then spatial attention."""
        channel_gate = torch.sigmoid(
            self.mlp(x.mean(dim=(2, 3), keepdim=True))
            + self.mlp(x.amax(dim=(2, 3), keepdim=True))
        )
        x = x * channel_gate
        pooled = torch.cat([x.mean(dim=1, keepdim=True), x.amax(dim=1, keepdim=True)], dim=1)
        return x * torch.sigmoid(self.spatial(pooled))


def make_attention(name, channels):
    """
    Create an attention block by name.

    Args:
        name (str or None): "none", "se", "scse", "cbam" or "ca" (coordinate
            attention); None means none.
        channels (int): number of channels the block will see.

    Returns:
        torch.nn.Module: the block, or nn.Identity() when no attention is used.

    Raises:
        ValueError: if the name is not recognised.
    """
    if name is None or name == "none":
        return nn.Identity()
    if name == "se":
        return SEBlock(channels)
    if name == "scse":
        return SCSEBlock(channels)
    if name == "cbam":
        return CBAMBlock(channels)
    if name == "ca":
        # The paper's reduction of 32 would leave too few hidden units on the
        # 48-channel skip features, so narrow inputs use a smaller ratio.
        return CoordAtt(channels, reduction=32 if channels >= 128 else 8)
    raise ValueError(f"Unknown attention type: {name}")


class SegmentationModel(nn.Module):
    """
    DeepLabV3+ with the optional facade-aware changes of this project.

    Four switches turn the plain baseline into DBA-DeepLabV3+; each can be
    set on its own, which is what the architecture ablation relies on:

    * `strip_pooling` replaces the image-pooling branch inside ASPP by a
      strip-pooling branch (row and column context).
    * `attention` puts an attention block on the decoder features, after the
      deep and shallow features have been merged and before the 1x1
      convolution that produces the class scores.
    * `skip_attention` puts the same kind of block on the shallow skip
      features (stride 4) before they are merged. These features carry the
      fine detail that thin classes such as sills and pillars depend on.
    * `boundary_head` adds the auxiliary boundary head used in training.

    With all four off, the network is exactly the library's DeepLabV3+.
    """

    # The encoder downsamples by this factor. The DeepLabV3+ decoder
    # concatenates a feature map that was downsampled by 16 and upsampled
    # again with one taken at stride 4, and those two only line up when the
    # input side is a multiple of the stride. Full-size evaluation images
    # have arbitrary sizes, so the input is padded to fit and the padding is
    # cut off the output again.
    SIZE_DIVISOR = 32

    def __init__(self, num_classes=12, encoder="resnet50", attention="none",
                 pretrained=True, strip_pooling=False, skip_attention=False,
                 boundary_head=False):
        """
        Args:
            num_classes (int): number of output classes, 12 here.
            encoder (str): any encoder name supported by smp, e.g. "resnet50".
            attention (str): "none", "se", "scse", "cbam" or "ca".
            pretrained (bool): load ImageNet weights into the encoder. The
                `--no-pretrain` ablation sets this to False to measure how
                much of the convergence speed comes from pretraining.
            strip_pooling (bool): use the strip-pooling ASPP branch.
            skip_attention (bool): also apply `attention` to the skip features.
            boundary_head (bool): create the auxiliary boundary head.
        """
        super().__init__()
        self.base = smp.DeepLabV3Plus(
            encoder_name=encoder,
            encoder_weights="imagenet" if pretrained else None,
            classes=num_classes,
        )
        decoder = self.base.decoder
        decoder_channels = self.base.segmentation_head[0].in_channels

        if strip_pooling:
            # decoder.aspp[0] is the ASPP module; the last entry of its branch
            # list is the image-pooling branch, which is swapped for a branch
            # with the same input and output channels.
            aspp = decoder.aspp[0]
            old_branch = aspp.convs[-1]
            in_channels = old_branch[1].in_channels
            out_channels = old_branch[1].out_channels
            aspp.convs[-1] = StripPoolingBranch(in_channels, out_channels)

        if skip_attention and attention not in (None, "none"):
            # decoder.block1 projects the stride-4 encoder features to 48
            # channels; the attention block is appended to that projection.
            skip_channels = decoder.block1[0].out_channels
            decoder.block1 = nn.Sequential(
                decoder.block1, make_attention(attention, skip_channels)
            )

        self.attention = make_attention(attention, decoder_channels)
        self.boundary_head = BoundaryHead(decoder_channels) if boundary_head else None
        self.attention_type = attention

    def forward(self, x, return_boundary=False):
        """
        Run the network and return class scores at the input resolution.

        Args:
            x (torch.Tensor): batch of images, shape (N, 3, H, W).
            return_boundary (bool): also return the boundary scores. Only
                valid when the model was built with `boundary_head=True`.

        Returns:
            torch.Tensor or tuple: class scores of shape (N, classes, H, W);
            with `return_boundary`, a pair of class scores and boundary
            scores of shape (N, 1, H, W).
        """
        height, width = x.shape[-2:]
        pad_h = (-height) % self.SIZE_DIVISOR
        pad_w = (-width) % self.SIZE_DIVISOR
        if pad_h or pad_w:
            # Reflect rather than pad with zeros, so the network does not see
            # a black strip that it might read as a real dark region.
            x = nn.functional.pad(x, (0, pad_w, 0, pad_h), mode="reflect")

        features = self.base.encoder(x)
        decoded = self.base.decoder(features)
        decoded = self.attention(decoded)
        logits = self.base.segmentation_head(decoded)
        if logits.shape[-2:] != x.shape[-2:]:
            logits = nn.functional.interpolate(
                logits, size=x.shape[-2:], mode="bilinear", align_corners=False
            )
        logits = logits[..., :height, :width]

        if not return_boundary:
            return logits
        if self.boundary_head is None:
            raise RuntimeError("return_boundary needs a model built with boundary_head=True")
        boundary = self.boundary_head(decoded)
        boundary = nn.functional.interpolate(
            boundary, size=x.shape[-2:], mode="bilinear", align_corners=False
        )
        return logits, boundary[..., :height, :width]


def build_model(num_classes=12, encoder="resnet50", attention="none",
                pretrained=True, strip_pooling=False, skip_attention=False,
                boundary_head=False):
    """
    Convenience wrapper so training scripts do not import the class directly.

    Args:
        num_classes (int): number of output classes.
        encoder (str): encoder name.
        attention (str): "none", "se", "scse", "cbam" or "ca".
        pretrained (bool): whether to use ImageNet weights.
        strip_pooling (bool): use the strip-pooling ASPP branch.
        skip_attention (bool): also apply the attention to the skip features.
        boundary_head (bool): create the auxiliary boundary head.

    Returns:
        SegmentationModel: the network, on CPU.
    """
    return SegmentationModel(num_classes, encoder, attention, pretrained,
                             strip_pooling, skip_attention, boundary_head)


def param_groups(model, learning_rate, head_multiplier=10.0):
    """
    Give the encoder a smaller learning rate than the decoder.

    The encoder already holds useful ImageNet features and only needs gentle
    adjustment, while the decoder and the classifier start from random
    weights and need to move faster. Using one rate for both either destroys
    the pretrained features or trains the new layers too slowly. A multiplier
    of 10 for the new layers is the common setting in the DeepLab and
    semi-supervised segmentation code bases.

    Args:
        model (SegmentationModel): the network.
        learning_rate (float): base rate, applied to the encoder.
        head_multiplier (float): factor for decoder, head and attention.

    Returns:
        list[dict]: parameter groups ready for an optimizer.
    """
    encoder_params, head_params = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith("base.encoder"):
            encoder_params.append(parameter)
        else:
            head_params.append(parameter)
    return [
        {"params": encoder_params, "lr": learning_rate},
        {"params": head_params, "lr": learning_rate * head_multiplier},
    ]


def count_parameters(model, inference_only=False):
    """
    Count trainable parameters, for the model table in the paper.

    Args:
        model (torch.nn.Module): the network.
        inference_only (bool): leave out the boundary head, which exists only
            during training and is never run at test time.

    Returns:
        int: number of trainable parameters.
    """
    return sum(
        p.numel() for name, p in model.named_parameters()
        if p.requires_grad and not (inference_only and name.startswith("boundary_head"))
    )
