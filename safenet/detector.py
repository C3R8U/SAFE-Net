"""Shared detection network and differentiable support-set adaptation."""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.image_list import ImageList
from torchvision.models.detection.rpn import RegionProposalNetwork, RPNHead
from torchvision.ops import MultiScaleRoIAlign, batched_nms, box_iou, clip_boxes_to_image
from torchvision.ops import remove_small_boxes
from torchvision.transforms.functional import normalize, pil_to_tensor, resize
from torch.utils.checkpoint import checkpoint

from .features import FeatureExtractor


class PyramidAnchors(AnchorGenerator):
    """Anchor centers follow the backbone stride even for odd input dimensions."""

    def forward(self, image_list, feature_maps):
        device = feature_maps[0].device
        self.set_cell_anchors(feature_maps[0].dtype, device)
        sides = [feature.shape[-2:] for feature in feature_maps]
        strides = [
            [torch.tensor(2 ** (level + 2), device=device)] * 2
            for level in range(len(sides))
        ]
        anchors = torch.cat(self.grid_anchors(sides, strides))
        return [anchors for _ in image_list.image_sizes]


class ProposalNetwork(RegionProposalNetwork):
    """Ignore ambiguous background anchors and normalize box loss by positives."""

    def assign_targets_to_anchors(self, anchors, targets):
        labels, matched = super().assign_targets_to_anchors(anchors, targets)
        for anchor, target, label in zip(anchors, targets, labels):
            ignored = target["ignored_boxes"]
            if ignored.numel():
                label[(label == 0) & (box_iou(ignored, anchor).amax(dim=0) >= 0.5)] = -1
        return labels, matched

    def compute_loss(self, objectness, pred_bbox_deltas, labels, regression_targets):
        positive, negative = self.fg_bg_sampler(labels)
        positive = torch.where(torch.cat(positive))[0]
        negative = torch.where(torch.cat(negative))[0]
        sampled = torch.cat((positive, negative))
        labels = torch.cat(labels)
        regression_targets = torch.cat(regression_targets)
        objectness = objectness.flatten()
        cls = F.binary_cross_entropy_with_logits(objectness[sampled], labels[sampled], reduction="sum")
        reg = F.smooth_l1_loss(
            pred_bbox_deltas[positive], regression_targets[positive], beta=1 / 9,
            reduction="sum",
        )
        return cls / max(1, sampled.numel()), reg / max(1, positive.numel())


def prepare(dataset, image_id, classes, image_size, device):
    """Resize pixels and boxes with independent height and width scale factors."""
    image = dataset.load_image(image_id)
    width, height = image.size
    pixels = resize(pil_to_tensor(image), list(image_size), antialias=True).to(device=device)
    pixels = normalize(pixels.float().div(255), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    positions = {category: index for index, category in enumerate(classes, start=1)}
    valid, ignored, labels = [], [], []
    for ann in dataset.targets(image_id, classes):
        if ann.ignore or ann.iscrowd:
            ignored.append(ann.bbox_xyxy)
        else:
            valid.append(ann.bbox_xyxy)
            labels.append(positions[ann.category_id])
    scale = pixels.new_tensor([image_size[1] / width, image_size[0] / height] * 2)
    target = {
        "boxes": pixels.new_tensor(valid).reshape(-1, 4) * scale,
        "ignored_boxes": pixels.new_tensor(ignored).reshape(-1, 4) * scale,
        "labels": torch.as_tensor(labels, device=device, dtype=torch.int64),
        "size": tuple(image_size),
    }
    return pixels, target, scale


class SAFENet(nn.Module):
    """Use one image encoder for the support regions and the query proposals."""

    def __init__(self, cfg):
        super().__init__()
        self.features = FeatureExtractor(cfg)
        self.channels = cfg["channels"]
        self.prototype_step = cfg["eta"]
        self.prototype_steps = cfg["prototype_steps"] if cfg["tmprn"] else 0
        self.temperature = cfg["temperature"]
        self.boundary = cfg["boundary"] and cfg["gamma"] > 0
        self.gamma = cfg["gamma"]
        self.detection_cap = cfg["detections_per_image"]
        self.score_threshold = cfg["score_threshold"]
        self.nms_threshold = cfg["nms_threshold"]
        self.roi_batch_size = cfg["roi_batch_size"]
        self.roi_positive_fraction = cfg["roi_positive_fraction"]
        self.roi_iou = cfg["roi_iou"]
        ratios = tuple(cfg["anchor_ratios"])
        anchors = PyramidAnchors(tuple((size,) for size in cfg["anchor_sizes"]), (ratios,) * 4)
        self.rpn = ProposalNetwork(
            anchors, RPNHead(self.channels, len(ratios)),
            cfg["rpn_positive_iou"], cfg["rpn_negative_iou"],
            cfg["rpn_batch_size"], cfg["rpn_positive_fraction"],
            {"training": cfg["rpn_pre_train"], "testing": cfg["rpn_pre_test"]},
            {"training": cfg["rpn_post_train"], "testing": cfg["rpn_post_test"]},
            cfg["rpn_nms"],
        )
        self.rpn.proposal_matcher.allow_low_quality_matches = False
        self.support_batch_size = cfg["support_batch_size"]
        self.checkpoint_backbone = cfg["checkpoint_backbone"]
        self.pool = MultiScaleRoIAlign(["0", "1", "2", "3"], cfg["roi_size"], 2)
        self.background = nn.Linear(self.channels, 1)
        self.box_regressor = nn.Linear(self.channels, 4)
        nn.init.normal_(self.box_regressor.weight, std=0.001)
        nn.init.zeros_(self.box_regressor.bias)

    def extract(self, images):
        if self.training and self.checkpoint_backbone:
            return checkpoint(self.features, images, use_reentrant=False)
        return self.features(images)

    def pool_regions(self, features, boxes, sizes):
        return self.pool(features, boxes, sizes).mean(dim=(-2, -1))

    def prototypes(self, images, boxes, labels, ways):
        """Differentiate through the support gradient only during the outer update."""
        regions = []
        for start in range(0, len(images), self.support_batch_size):
            chunk = images[start:start + self.support_batch_size]
            sizes = [tuple(images.shape[-2:])] * len(chunk)
            features = self.extract(chunk)
            regions.append(self.pool_regions(features, boxes[start:start + len(chunk)], sizes))
        support = F.normalize(torch.cat(regions), dim=1)
        if not self.training:
            support = support.detach()
        means = torch.stack([support[labels == index].mean(dim=0) for index in range(ways)])
        prototypes = F.normalize(means, dim=1)
        if not self.prototype_steps:
            return prototypes
        with torch.enable_grad():
            if not self.training:
                prototypes = prototypes.detach().requires_grad_(True)
            for _ in range(self.prototype_steps):
                loss = F.cross_entropy(support @ prototypes.T / self.temperature, labels)
                gradient, = torch.autograd.grad(loss, prototypes, create_graph=self.training)
                prototypes = F.normalize(prototypes - self.prototype_step * gradient, dim=1)
        return prototypes if self.training else prototypes.detach()

    def sample_rois(self, proposals, targets):
        """Append ground-truth boxes and subsample labeled proposals."""
        boxes, labels, regression = [], [], []
        for candidates, target in zip(proposals, targets):
            gt = target["boxes"]
            candidates = torch.cat((candidates, gt))
            if gt.numel():
                iou, index = box_iou(gt, candidates).max(dim=0)
                label = target["labels"][index].clone()
                label[iou < self.roi_iou] = 0
                reference = gt[index]
            else:
                label = torch.zeros(len(candidates), dtype=torch.int64, device=candidates.device)
                reference = candidates
            ignored = target["ignored_boxes"]
            if ignored.numel() and candidates.numel():
                label[(label == 0) & (box_iou(ignored, candidates).amax(dim=0) >= 0.5)] = -1
            positive = torch.where(label > 0)[0]
            negative = torch.where(label == 0)[0]
            number = min(len(positive), int(self.roi_batch_size * self.roi_positive_fraction))
            positive = positive[torch.randperm(len(positive), device=label.device)[:number]]
            negative = negative[torch.randperm(len(negative), device=label.device)[:self.roi_batch_size - number]]
            keep = torch.cat((positive, negative))
            boxes.append(candidates[keep])
            labels.append(label[keep])
            regression.append(self.rpn.box_coder.encode_single(reference[keep], candidates[keep]))
        return boxes, torch.cat(labels), torch.cat(regression)

    def inference(self, logits, deltas, proposals, sizes):
        counts = [len(boxes) for boxes in proposals]
        decoded = self.rpn.box_coder.decode(deltas, proposals).reshape(-1, 4).split(counts)
        probabilities = logits.softmax(dim=1)[:, 1:].split(counts)
        detections = []
        for boxes, scores, size in zip(decoded, probabilities, sizes):
            boxes = clip_boxes_to_image(boxes, size)
            proposals_i, classes = torch.where(scores > self.score_threshold)
            boxes = boxes[proposals_i]
            scores = scores[proposals_i, classes]
            keep = remove_small_boxes(boxes, 0.01)
            boxes, scores, classes = boxes[keep], scores[keep], classes[keep]
            keep = batched_nms(boxes, scores, classes, self.nms_threshold)[:self.detection_cap]
            detections.append({"boxes": boxes[keep], "scores": scores[keep], "labels": classes[keep] + 1})
        return detections

    def forward(self, images, prototypes, targets=None):
        sizes = [tuple(images.shape[-2:])] * len(images)
        features = self.extract(images)
        proposals, losses = self.rpn(ImageList(images, sizes), features, targets)
        if self.training:
            proposals, labels, regression = self.sample_rois(proposals, targets)
        pooled = self.pool_regions(features, proposals, sizes)
        unit = F.normalize(pooled, dim=1)
        logits = torch.cat((self.background(unit), unit @ prototypes.T / self.temperature), dim=1)
        deltas = self.box_regressor(pooled)
        if not self.training:
            return self.inference(logits, deltas, proposals, sizes)
        positive = labels > 0
        losses["loss_classifier"] = F.cross_entropy(logits, labels, reduction="sum") / max(1, len(labels))
        losses["loss_box_reg"] = F.smooth_l1_loss(
            deltas[positive], regression[positive], beta=1 / 9, reduction="sum",
        ) / torch.count_nonzero(positive).clamp_min(1)
        if self.boundary:
            losses["loss_boundary"] = self.gamma * self.features.boundary_loss(features, targets, sizes[0])
        return losses
