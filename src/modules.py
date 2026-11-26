"""
modules.py

The three building blocks of the facade-aware network of this project,
called DBA-DeepLabV3+ (direction- and boundary-aware DeepLabV3+).

Each block answers one property of the data that was measured before any
design decision was taken:

* CMP images are rectified, so windows, sills and balconies repeat along rows
  and columns. `StripPoolingBranch` gives the network context along a whole
  row and a whole column, and `CoordAtt` makes channel attention aware of the
  row and column a pixel sits in.
* The first baseline run had a boundary F1 of only 0.18 and its weakest
  classes were the thin or small ones (deco, pillar, door, blind).
  `BoundaryHead` adds direct supervision on class outlines. It is used during
  training only and is dropped at test time, so it costs nothing at inference.

Sources:
* Strip pooling: Hou et al., "Strip Pooling: Rethinking Spatial Pooling for
  Scene Parsing", CVPR 2020.
* Coordinate attention: Hou, Zhou and Feng, "Coordinate Attention for
  Efficient Mobile Network Design", CVPR 2021.
* Boundary supervision in semi-supervised segmentation: Tarubinga et al.,
  "CW-BASS", IJCNN 2025.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

IGNORE_INDEX = 255


class CoordAtt(nn.Module):
    """
    Coordinate attention (Hou et al., CVPR 2021).

    Squeeze-and-excitation pools the whole feature map into one number per
    channel, which throws away where things are. Coordinate attention pools
    twice instead: once along the width, which leaves one value per row, and
    once along the height, which leaves one value per column. The two results
    pass through a shared 1x1 convolution and are turned into a row gate and
    a column gate, and the input is multiplied by both.

    On a facade this means a channel can be switched on for "the rows where
    windows are" and "the columns where windows are" independently, which is
    how the elements are actually laid out.
    """

    def __init__(self, channels, reduction=32):
        """
        Args:
            channels (int): number of input (and output) channels.
            reduction (int): bottleneck ratio of the shared convolution. The
                hidden size never goes below 8, as in the original paper.
        """
        super().__init__()
        hidden = max(8, channels // reduction)
        self.shared = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
        )
        self.row_gate = nn.Conv2d(hidden, channels, kernel_size=1)
        self.column_gate = nn.Conv2d(hidden, channels, kernel_size=1)

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): features of shape (N, C, H, W).

        Returns:
            torch.Tensor: recalibrated features of the same shape.
        """
        height, width = x.shape[-2:]
        # (N, C, H, 1): one value per row.   (N, C, 1, W): one value per column.
        row_pool = x.mean(dim=3, keepdim=True)
        column_pool = x.mean(dim=2, keepdim=True)

        # Put both along the same axis so one convolution can process them
        # together, as Eq. (6) of the paper does, then split them again.
        stacked = torch.cat([row_pool, column_pool.transpose(2, 3)], dim=2)
        stacked = self.shared(stacked)
        row_feat, column_feat = torch.split(stacked, [height, width], dim=2)

        row_attention = torch.sigmoid(self.row_gate(row_feat))                       # (N, C, H, 1)
        column_attention = torch.sigmoid(self.column_gate(column_feat.transpose(2, 3)))  # (N, C, 1, W)
        return x * row_attention * column_attention


class StripPoolingBranch(nn.Module):
    """
    Strip pooling as a replacement for the image-pooling branch of ASPP.

    The standard ASPP has one branch that averages the whole feature map into
    a single vector, which gives global context but no layout. This branch
    averages along narrow strips instead (Hou et al., CVPR 2020): one strip
    per row and one per column. A 1-D convolution along each strip lets
    neighbouring rows, or neighbouring columns, exchange information. The two
    results are broadcast back to the full map and added, so every position
    receives a summary of its own row and its own column.

    The branch takes the same input and returns the same output shape as the
    branch it replaces, so the rest of ASPP is untouched.
    """

    def __init__(self, in_channels, out_channels):
        """
        Args:
            in_channels (int): channels coming from the encoder (2048 for
                ResNet-50).
            out_channels (int): channels of every ASPP branch (256).
        """
        super().__init__()
        self.reduce = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        # After pooling over the width the map is (H, 1): convolve along H.
        self.row_conv = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=(3, 1),
                      padding=(1, 0), bias=False),
            nn.BatchNorm2d(out_channels),
        )
        # After pooling over the height the map is (1, W): convolve along W.
        self.column_conv = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=(1, 3),
                      padding=(0, 1), bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): encoder features of shape (N, C_in, H, W).

        Returns:
            torch.Tensor: context features of shape (N, C_out, H, W).
        """
        height, width = x.shape[-2:]
        x = self.reduce(x)
        row_context = self.row_conv(x.mean(dim=3, keepdim=True))        # (N, C, H, 1)
        column_context = self.column_conv(x.mean(dim=2, keepdim=True))  # (N, C, 1, W)
        # Broadcasting the (H, 1) and (1, W) maps against each other gives
        # every position the sum of its row summary and its column summary.
        context = row_context.expand(-1, -1, height, width) \
            + column_context.expand(-1, -1, height, width)
        return self.fuse(F.relu(context))


class BoundaryHead(nn.Module):
    """
    Small auxiliary head that predicts where class boundaries are.

    It reads the decoder features, at one quarter of the input resolution,
    and outputs one score per pixel: boundary or not. The loss on this output
    pushes the shared decoder features to keep edges sharp, which is what the
    low boundary F1 of the baseline calls for. The head is used only while
    training; at test time it is never called.
    """

    def __init__(self, in_channels, hidden_channels=64):
        """
        Args:
            in_channels (int): channels of the decoder features (256).
            hidden_channels (int): width of the single hidden layer.
        """
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, 1, kernel_size=1),
        )

    def forward(self, features):
        """
        Args:
            features (torch.Tensor): decoder features, shape (N, C, H/4, W/4).

        Returns:
            torch.Tensor: boundary scores before the sigmoid, (N, 1, H/4, W/4).
        """
        return self.head(features)


def boundary_targets(mask, width=3, ignore_index=IGNORE_INDEX):
    """
    Build the ground truth for the boundary head from a class-ID mask.

    A pixel is a boundary pixel when the class changes between it and its
    right or lower neighbour. The thin line this gives is widened to a band of
    `width` pixels, because a one-pixel target is too sparse to learn from
    and would punish a prediction that is off by a single pixel.

    The targets are computed from the mask after augmentation, on the GPU, so
    they always match the crop the network actually sees. Pixels labelled
    255, and class changes that involve such a pixel, are excluded: the edge
    of a padded region is not a facade boundary.

    The same function is used with pseudo-labels in semi-supervised training,
    where low-confidence pixels have already been set to 255.

    Args:
        mask (torch.Tensor): class IDs of shape (N, H, W).
        width (int): width of the boundary band in pixels (odd number).
        ignore_index (int): label value to leave out.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: the boundary map of shape
        (N, 1, H, W) with values 0 or 1, and a mask of the same shape that is
        1 where the loss should be computed.
    """
    valid = mask != ignore_index
    edge = torch.zeros_like(mask, dtype=torch.bool)

    # Class change between horizontal neighbours; mark both pixels.
    change_h = (mask[:, :, 1:] != mask[:, :, :-1]) & valid[:, :, 1:] & valid[:, :, :-1]
    edge[:, :, 1:] |= change_h
    edge[:, :, :-1] |= change_h
    # Class change between vertical neighbours.
    change_v = (mask[:, 1:, :] != mask[:, :-1, :]) & valid[:, 1:, :] & valid[:, :-1, :]
    edge[:, 1:, :] |= change_v
    edge[:, :-1, :] |= change_v

    edge = edge.unsqueeze(1).float()
    if width > 1:
        edge = F.max_pool2d(edge, kernel_size=width, stride=1, padding=width // 2)
    valid = valid.unsqueeze(1).float()
    return edge * valid, valid
