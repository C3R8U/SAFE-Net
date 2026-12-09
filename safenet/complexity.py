"""Count floating-point arithmetic for one eager query forward pass."""

from collections import Counter, defaultdict
from math import prod

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from .features import CoordinateKernelRouting, CrossScaleDecoupling, SemanticAlignment


# These operators move data, compare values, allocate memory, or manipulate indices.
_NON_ARITHMETIC = frozenset({
    "_to_copy", "alias", "as_strided", "cat", "clamp", "clamp_min", "clamp_max", "clone",
    "constant_pad_nd", "copy_", "detach", "empty", "empty_like", "empty_strided", "expand",
    "fill_", "full", "full_like", "index", "index_put", "index_put_", "index_select", "lift_fresh",
    "masked_fill", "max", "max_pool2d_with_indices", "maximum", "minimum", "new_empty", "new_ones",
    "new_tensor", "new_zeros", "permute", "relu", "relu_", "repeat", "reshape", "select", "slice", "split",
    "split_with_sizes", "squeeze", "stack", "t", "topk", "transpose", "unbind", "unsqueeze",
    "view", "where", "zero_", "zeros", "zeros_like", "_unsafe_view",
})

_ELEMENTWISE = {
    "add": 1, "add_": 1, "div": 1, "div_": 1, "exp": 1, "floor": 1, "log": 1, "log2": 1,
    "mul": 1, "mul_": 1, "neg": 1, "pow": 1, "reciprocal": 1, "round": 1, "rsqrt": 1, "rsub": 1,
    "sigmoid": 4, "sqrt": 1, "sub": 1, "sub_": 1,
}


def _adaptive_average(inputs, output):
    windows = 1
    for source, target in zip(inputs.shape[2:], output.shape[2:]):
        windows *= sum(
            (source * (index + 1) + target - 1) // target - source * index // target
            for index in range(target)
        )
    return prod(output.shape[:2]) * windows


def _average2d(args, output):
    inputs, kernel = args[:2]
    stride = args[2] if len(args) > 2 and args[2] else kernel
    padding = args[3] if len(args) > 3 else (0, 0)
    count_included = args[5] if len(args) > 5 else True
    if count_included:
        return output.numel() * prod(kernel)

    windows = 1
    for source, target, side, step, pad in zip(
        inputs.shape[-2:], output.shape[-2:], kernel, stride, padding,
    ):
        windows *= sum(
            max(0, min(source, index * step - pad + side) - max(0, index * step - pad))
            for index in range(target)
        )
    return prod(output.shape[:-2]) * windows


def _count_macs(name, args, elements):
    if name in {"convolution", "_convolution"}:
        return elements * prod(args[1].shape[1:])
    if name in {"mm", "bmm", "mv", "dot"}:
        return elements * args[0].shape[-1]
    if name in {"addmm", "addmv", "baddbmm"}:
        return elements * args[1].shape[-1]
    return None


def _count(namespace, name, args, kwargs, result, macs):
    elements = result.numel()
    if namespace == "torchvision":
        if name == "roi_align" and args[5] > 0:
            # Four weighted neighbors and one accumulation per sample,
            # followed by averaging the samples assigned to the bin.
            return 8 * elements * args[5] ** 2
        return None
    if namespace != "aten":
        return None

    if name in {"convolution", "_convolution"}:
        return 2 * macs + (elements if args[2] is not None else 0)
    if name in {"addmm", "addmv", "baddbmm"}:
        bias_ops = int(kwargs.get("beta", 1) != 0)
        scale_ops = int(kwargs.get("alpha", 1) != 1) + int(kwargs.get("beta", 1) not in (0, 1))
        return 2 * macs + elements * (bias_ops + scale_ops)
    if macs is not None:
        return 2 * macs
    if name in {"sum", "mean"}:
        return max(0, args[0].numel() - elements) + (elements if name == "mean" else 0)
    if name == "linalg_vector_norm" and (len(args) < 2 or args[1] == 2):
        return 2 * args[0].numel()
    if name == "avg_pool2d":
        return _average2d(args, result)
    if name in {"_adaptive_avg_pool2d", "_adaptive_avg_pool3d"}:
        return _adaptive_average(args[0], result)
    if name in {"_softmax", "_safe_softmax"}:
        length = result.shape[args[1]]
        return 0 if not length else elements * 4 - elements // length
    if name in {"upsample_bilinear2d", "_upsample_bilinear2d_aa"}:
        return 7 * elements
    if name in _ELEMENTWISE:
        scaled_input = name in {"add", "add_", "sub", "sub_"} and kwargs.get("alpha", 1) != 1
        return elements * (_ELEMENTWISE[name] + int(scaled_input))
    return None


class _QueryArithmetic(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.operations = Counter()
        self.macs = Counter()
        self.by_module = defaultdict(Counter)
        self.module_stack = []
        self.unaccounted = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        result = func(*args, **kwargs)
        if not isinstance(result, torch.Tensor) or not result.is_floating_point():
            return result

        operator = func._schema.name
        namespace, name = operator.split("::", 1)
        macs = _count_macs(name, args, result.numel()) if namespace == "aten" else None
        if macs is not None:
            self.macs[operator] += macs
        value = _count(namespace, name, args, kwargs, result, macs)
        if value is not None:
            self.operations[operator] += value
            if self.module_stack:
                self.by_module[self.module_stack[-1]][operator] += value
        elif namespace != "aten" or name not in _NON_ARITHMETIC:
            self.unaccounted[operator] += 1
        return result


@torch.no_grad()
def profile_query(model, pixels, prototypes):
    """Profile an eval-mode, single-image query after support adaptation.

    A multiply-accumulate counts as two FLOPs. Floating-point arithmetic is
    counted from operator arguments, including the input-dependent proposals
    and the feature modules. Transcendentals contribute one operation each.
    """
    if model.training or pixels.ndim != 4 or pixels.shape[0] != 1:
        raise ValueError("The FLOP profile requires one batched image and a model in evaluation mode.")

    counter = _QueryArithmetic()
    components = (CrossScaleDecoupling, CoordinateKernelRouting, SemanticAlignment)
    hooks = []

    def start(current, _inputs):
        counter.module_stack.append(type(current).__name__)

    def finish(_current, _inputs, _output):
        counter.module_stack.pop()

    for module in model.modules():
        if isinstance(module, components):
            hooks.append(module.register_forward_pre_hook(start))
            hooks.append(module.register_forward_hook(finish))
    try:
        with counter:
            model(pixels, prototypes)
    finally:
        for hook in hooks:
            hook.remove()

    total = sum(counter.operations.values())
    return {
        "query_flops_counted": total,
        "query_gflops_counted": total / 1e9,
        "convolution_and_matrix_macs": sum(counter.macs.values()),
        "other_counted_flops": total - 2 * sum(counter.macs.values()),
        "scope": "Single preprocessed query with fixed support prototypes, including its detection head.",
        "flop_convention": "Two FLOPs per multiply-accumulate; one per scalar transcendental.",
        "estimated_operators": ["bilinear interpolation", "fixed-ratio RoIAlign"],
        "excluded": [
            "Support processing and prototype adaptation", "Training losses and backward pass",
            "Image loading and preprocessing", "Data movement, comparisons, indexing, sorting and NMS",
        ],
        "operation_flops": dict(sorted(counter.operations.items())),
        "operation_macs": dict(sorted(counter.macs.items())),
        "feature_module_operation_flops": {
            name: dict(sorted(operations.items())) for name, operations in sorted(counter.by_module.items())
        },
        "unaccounted_floating_operator_calls": dict(sorted(counter.unaccounted.items())),
    }
