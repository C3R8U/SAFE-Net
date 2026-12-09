"""Siamese feature extraction and query-side boundary supervision."""

from pathlib import Path
from urllib.parse import urlparse

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet101_Weights, resnet101
from torchvision.ops import FrozenBatchNorm2d


class _FrozenAffineBatchNorm(FrozenBatchNorm2d):
    """Keep affine terms in the parameter count and freeze the running statistics."""

    def __init__(self, channels):
        super().__init__(channels)
        weight, bias = self.weight, self.bias
        del self.weight, self.bias
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.bias = nn.Parameter(bias, requires_grad=False)


class CrossScaleDecoupling(nn.Module):
    """Combine a semantic mask with pooled structural context at one resolution."""

    def __init__(self, channels, grid_size, structure_weight):
        super().__init__()
        self.grid_size = grid_size
        self.structure_weight = structure_weight
        self.scale = channels ** -0.5
        self.semantic = nn.Conv2d(channels, channels, 1)
        self.fusion = nn.Conv2d(2 * channels, channels, 1)

    def _components(self, features):
        # A wider local average supplies context before the semantic projection.
        # The difference from the immediate neighborhood emphasizes local detail.
        context = F.avg_pool2d(features, 5, stride=1, padding=2, count_include_pad=False)
        mask = self.semantic(context).sigmoid()
        smooth = F.avg_pool2d(features, 3, stride=1, padding=1, count_include_pad=False)
        detail = features - smooth
        residual = F.relu(features * (1 - mask) + detail)
        return mask, F.adaptive_avg_pool2d(residual, self.grid_size)

    def forward(self, features, sizes):
        height, width = features.shape[-2:]
        if all(size == (height, width) for size in sizes):
            semantic, structure = self._components(features)
        else:
            masks, residuals = [], []
            for sample, (h, w) in zip(features.split(1), sizes):
                mask, pooled = self._components(sample[..., :h, :w])
                masks.append(F.pad(mask, (0, width - w, 0, height - h)))
                residuals.append(pooled)
            semantic, structure = torch.cat(masks), torch.cat(residuals)
        keys = structure.flatten(2).transpose(1, 2)
        queries = semantic.flatten(2).transpose(1, 2)
        scores = torch.bmm(queries, keys.transpose(1, 2)) * self.scale
        context = torch.bmm(scores.softmax(dim=-1), keys)
        context = context.transpose(1, 2).reshape_as(semantic)
        return self.fusion(torch.cat((semantic, self.structure_weight * context), dim=1))


class CoordinateKernelRouting(nn.Module):
    """Build a spatial convolution from height and width attention descriptors."""

    def __init__(self, channels, reduction, route_bins, kernels):
        super().__init__()
        self.route_bins = route_bins
        reduced_channels = max(1, channels // reduction)
        self.squeeze = nn.Conv1d(channels, reduced_channels, 1)
        self.height_gate = nn.Conv1d(reduced_channels, channels, 1)
        self.width_gate = nn.Conv1d(reduced_channels, channels, 1)
        self.descriptor = nn.Linear(2 * route_bins * channels, channels)
        self.route = nn.Linear(channels, kernels)
        self.kernel_bank = nn.Parameter(torch.empty(kernels, channels, channels, 3, 3))
        bound = (9 * channels) ** -0.5
        nn.init.uniform_(self.kernel_bank, -bound, bound)

    def _coordinates(self, features):
        height, width = features.shape[-2:]
        along_height = features.mean(dim=-1)
        along_width = features.mean(dim=-2)
        combined = F.relu(self.squeeze(torch.cat((along_height, along_width), dim=-1)))
        height_context, width_context = combined.split((height, width), dim=-1)
        height_attention = self.height_gate(height_context).sigmoid()
        width_attention = self.width_gate(width_context).sigmoid()
        height_descriptor = F.adaptive_avg_pool1d(height_attention, self.route_bins).flatten(1)
        width_descriptor = F.adaptive_avg_pool1d(width_attention, self.route_bins).flatten(1)
        return torch.cat((height_descriptor, width_descriptor), dim=1)

    def forward(self, features, sizes):
        batch, channels, height, width = features.shape
        if all(size == (height, width) for size in sizes):
            descriptors = self._coordinates(features)
        else:
            descriptors = torch.cat([
                self._coordinates(sample[..., :h, :w])
                for sample, (h, w) in zip(features.split(1), sizes)
            ])
        probabilities = self.route(F.relu(self.descriptor(descriptors))).softmax(dim=1)
        filters = (probabilities @ self.kernel_bank.flatten(1)).reshape(
            batch * channels, channels, 3, 3
        )
        # A batch of distinct filters is equivalent to one grouped convolution.
        dynamic = F.conv2d(
            features.reshape(1, batch * channels, height, width),
            filters, padding=1, groups=batch,
        )
        return features + dynamic.reshape_as(features)


class SemanticAlignment(nn.Module):
    """Align the neighboring coarse map using local projected dot products."""

    offsets = tuple((y, x) for y in range(3) for x in range(3))

    def __init__(self, channels):
        super().__init__()
        self.scale = channels ** -0.5
        self.query = nn.Conv2d(channels, channels, 1)
        self.key = nn.Conv2d(channels, channels, 1)
        self.value = nn.Conv2d(channels, channels, 1)
        self.gate = nn.Conv2d(2 * channels, channels, 1)

    def forward(self, fine, coarse, valid):
        height, width = fine.shape[-2:]
        query = self.query(fine)
        key = F.pad(self.key(coarse), (1, 1, 1, 1))
        value = F.pad(self.value(coarse), (1, 1, 1, 1))
        padded_mask = F.pad(valid, (1, 1, 1, 1), value=False)
        scores = []
        # Offset slices share storage and keep the local neighborhood scores compact.
        for y, x in self.offsets:
            neighbor_key = key[..., y:y + height, x:x + width]
            neighbor_valid = padded_mask[..., y:y + height, x:x + width]
            score = (query * neighbor_key).sum(dim=1, keepdim=True) * self.scale
            # Padding can leave no valid neighbors. Those query outputs are masked below.
            scores.append(score.masked_fill(valid & ~neighbor_valid, -torch.inf))
        weights = torch.cat(scores, dim=1).softmax(dim=1)
        aligned = torch.zeros_like(fine)
        for index, (y, x) in enumerate(self.offsets):
            neighbor_value = value[..., y:y + height, x:x + width]
            aligned = aligned + weights[:, index:index + 1] * neighbor_value
        gate = self.gate(torch.cat((fine, aligned), dim=1)).sigmoid()
        return (1 - gate) * fine + gate * aligned


def _valid_mask(features, sizes):
    """Mark positions that belong to each unpadded feature map."""
    height, width = features.shape[-2:]
    sizes = torch.as_tensor(sizes, device=features.device)
    rows = torch.arange(height, device=features.device) < sizes[:, :1]
    columns = torch.arange(width, device=features.device) < sizes[:, 1:]
    return rows[:, None, :, None] & columns[:, None, None, :]


def _upsample(coarse, fine, coarse_sizes, fine_sizes):
    """Resize the valid area of each coarse map to its lateral resolution."""
    height, width = fine.shape[-2:]
    if all(size == coarse.shape[-2:] for size in coarse_sizes) and all(
        size == (height, width) for size in fine_sizes
    ):
        return F.interpolate(coarse, size=(height, width), mode="bilinear", align_corners=False)
    aligned = []
    for sample, (ch, cw), (h, w) in zip(coarse.split(1), coarse_sizes, fine_sizes):
        resized = F.interpolate(sample[..., :ch, :cw], size=(h, w), mode="bilinear", align_corners=False)
        aligned.append(F.pad(resized, (0, width - w, 0, height - h)))
    return torch.cat(aligned)


def _box_boundary(boxes, height, width, stride, reference):
    """Rasterize the union of one-cell inner and outer bands around each box."""
    starts = torch.floor(boxes[:, :2] / stride).to(torch.int64)
    ends = torch.ceil(boxes[:, 2:] / stride).to(torch.int64)
    bounds = starts.new_tensor((width, height))
    starts = starts.clamp_min(0).minimum(bounds)
    ends = ends.clamp_min(0).minimum(bounds)
    valid = (ends > starts).all(dim=1)
    starts, ends = starts[valid], ends[valid]
    outer_start = (starts - 1).clamp_min(0)
    outer_end = (ends + 1).minimum(bounds)
    inner_start, inner_end = starts + 1, ends - 1
    interior = (inner_end > inner_start).all(dim=1)

    # Four corner updates represent a rectangle in a two-dimensional difference map.
    # Subtracting each inner rectangle before taking the union keeps overlapping rings.
    starts = torch.cat((outer_start, inner_start[interior]))
    ends = torch.cat((outer_end, inner_end[interior]))
    count = starts.new_ones(starts.shape[0])
    count[outer_start.shape[0]:] = -1
    pitch = width + 1
    x1, y1 = starts.unbind(dim=1)
    x2, y2 = ends.unbind(dim=1)
    corners = torch.cat((y1 * pitch + x1, y2 * pitch + x2, y1 * pitch + x2, y2 * pitch + x1))
    signs = torch.cat((count, count, -count, -count))
    grid = starts.new_zeros((height + 1) * pitch)
    grid.scatter_add_(0, corners, signs)
    cover = grid.reshape(height + 1, pitch).cumsum(dim=0).cumsum(dim=1)
    return (cover[:height, :width] > 0).to(dtype=reference.dtype)


def _gradient_magnitude(features, epsilon):
    """Use centered differences with replicated values at the image edge."""
    padded = F.pad(features, (1, 1, 1, 1), mode="replicate")
    along_x = (padded[..., 1:-1, 2:] - padded[..., 1:-1, :-2]) * 0.5
    along_y = (padded[..., 2:, 1:-1] - padded[..., :-2, 1:-1]) * 0.5
    return (along_x.square() + along_y.square() + epsilon).sqrt()


def _load_backbone(pretrained, weights_path):
    """Read explicit or cached ImageNet weights without an implicit download."""
    backbone = resnet101(weights=None, norm_layer=_FrozenAffineBatchNorm)
    if weights_path is None and pretrained:
        filename = Path(urlparse(ResNet101_Weights.DEFAULT.url).path).name
        weights_path = Path(torch.hub.get_dir()) / "checkpoints" / filename
    if weights_path is not None:
        path = Path(weights_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(
                f"ImageNet ResNet-101 weights are missing at {path}. "
                "Set backbone_weights to a local state dictionary or disable pretrained initialization."
            )
        backbone.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    else:
        # Frozen statistics start out as identity. Small residual branches keep a
        # randomly initialized stack from amplifying its input across 33 blocks.
        with torch.no_grad():
            for stage in (backbone.layer1, backbone.layer2, backbone.layer3, backbone.layer4):
                for block in stage:
                    block.bn3.weight.fill_(0.25)
    return backbone


class FeatureExtractor(nn.Module):
    """Build four aligned maps shared by the support and query branches."""

    strides = (4, 8, 16, 32)

    def __init__(self, cfg):
        super().__init__()
        channels = cfg.get("channels", 256)
        self.beta = cfg.get("beta", 0.75)
        self.epsilon = cfg.get("gradient_epsilon", 1e-6)
        backbone = _load_backbone(cfg.get("pretrained", True), cfg.get("backbone_weights"))
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.stages = nn.ModuleList([backbone.layer1, backbone.layer2, backbone.layer3, backbone.layer4])
        self.laterals = nn.ModuleList([
            nn.Conv2d(width, channels, 1) for width in (256, 512, 1024, 2048)
        ])
        self.decoupling = nn.ModuleList([
            CrossScaleDecoupling(channels, cfg.get("affinity_size", 7), cfg.get("alpha", 0.5))
            for _ in self.strides
        ]) if cfg.get("csfda", True) else None
        # Pyramid maps have a common width, so one kernel bank can route all resolutions.
        self.coordinate_routing = CoordinateKernelRouting(
            channels, cfg.get("coordinate_reduction", 32), cfg.get("route_bins", 4), cfg.get("kernels", 4)
        ) if cfg.get("odca", True) else None
        self.alignment = nn.ModuleList([
            SemanticAlignment(channels) for _ in self.strides[:-1]
        ]) if cfg.get("semantic_alignment", True) else None
        self.boundaries = nn.ModuleList([
            nn.Conv2d(channels, 1, 1) for _ in self.strides[:-1]
        ]) if cfg.get("boundary", True) else None

    def forward(self, images, image_sizes=None):
        if image_sizes is None:
            image_sizes = [images.shape[-2:]] * images.shape[0]
        sizes = [
            [(int(h + stride - 1) // stride, int(w + stride - 1) // stride) for h, w in image_sizes]
            for stride in self.strides
        ]
        masks = []
        enhanced = []
        stage_input = self.stem(images)
        for level, (stage, lateral) in enumerate(zip(self.stages, self.laterals)):
            stage_input = stage(stage_input)
            level_sizes = sizes[level]
            valid = _valid_mask(stage_input, level_sizes)
            stage_input = stage_input.masked_fill(~valid, 0)
            features = lateral(stage_input).masked_fill(~valid, 0)
            if self.decoupling is not None:
                features = self.decoupling[level](features, level_sizes).masked_fill(~valid, 0)
            if self.coordinate_routing is not None:
                features = self.coordinate_routing(features, level_sizes)
            enhanced.append(features.masked_fill(~valid, 0))
            masks.append(valid)

        pyramid = enhanced.copy()
        for level in reversed(range(len(pyramid) - 1)):
            fine = enhanced[level]
            if self.alignment is None:
                # Direct top-down addition shares the same backbone and output resolutions.
                coarse = _upsample(pyramid[level + 1], fine, sizes[level + 1], sizes[level])
                fused = fine + coarse
            else:
                coarse = _upsample(enhanced[level + 1], fine, sizes[level + 1], sizes[level])
                fused = self.alignment[level](fine, coarse, masks[level])
            pyramid[level] = fused.masked_fill(~masks[level], 0)
        return {str(level): features for level, features in enumerate(pyramid)}

    def boundary_loss(self, features, targets, image_size):
        """Average the class-weighted logit loss over valid, fused query cells."""
        reference = features["0"]
        if self.boundaries is None or not self.training:
            return reference.new_zeros(())
        loss = reference.new_zeros(())
        cells = 0
        for level, (stride, predict) in enumerate(zip(self.strides, self.boundaries)):
            for feature, target in zip(features[str(level)].split(1), targets):
                h, w = target.get("size", image_size)
                h, w = (int(h) + stride - 1) // stride, (int(w) + stride - 1) // stride
                features_valid = feature[..., :h, :w]
                boxes = target["boxes"].to(device=reference.device)
                boundary = _box_boundary(boxes, h, w, stride, reference)
                logits = predict(_gradient_magnitude(features_valid, self.epsilon)).reshape(h, w)
                weights = torch.where(boundary > 0, self.beta, 1 - self.beta)
                loss = loss + F.binary_cross_entropy_with_logits(logits, boundary, weights, reduction="sum")
                cells += h * w
        return loss / max(cells, 1)
