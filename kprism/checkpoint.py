from collections.abc import Mapping
import logging
from pathlib import Path

import torch


LOG = logging.getLogger(__name__)


def load_checkpoint_state(model, state):
    if not isinstance(state, Mapping):
        raise TypeError("Checkpoint 'model' must map names to tensors")
    normalized = {}
    for key, value in state.items():
        if not isinstance(key, str) or not isinstance(value, torch.Tensor):
            raise TypeError("Checkpoint model entries must have string keys and tensor values")
        key = key.removeprefix('module.')
        if key in normalized:
            raise ValueError(f'Duplicate checkpoint key after DDP prefix removal: {key}')
        normalized[key] = value
    expected = model.state_dict()
    missing = set(expected) - set(normalized)
    unexpected = set(normalized) - set(expected)
    allowed, prompt_keys, legacy_modules = set(), [], []
    for name, module in model.named_modules():
        if name.rsplit('.', 1)[-1] not in {'point_embed_encoder', 'click_feature_projection'}:
            continue
        module_keys = {f'{name}.{key}' for key in module.state_dict()}
        absent = missing & module_keys
        if absent and absent != module_keys:
            raise RuntimeError(f'Incomplete click module {name}: {sorted(absent)}')
        if absent:
            allowed.update(absent)
            prompt_keys.extend(sorted(absent))
            legacy_modules.append(name)
    statistics = {name for name, _ in model.named_buffers()
                  if name.endswith(('.gate_sum', '.gate_count'))}
    initialized_statistics = sorted(missing & statistics)
    allowed.update(initialized_statistics)
    if missing - allowed or unexpected:
        raise RuntimeError(f'Incompatible checkpoint: missing {sorted(missing - allowed)}, '
                           f'unexpected {sorted(unexpected)}')
    invalid_shapes = [key for key in normalized if normalized[key].shape != expected[key].shape]
    if invalid_shapes:
        raise RuntimeError(f'Checkpoint tensor shape mismatch: {invalid_shapes}')
    model.load_state_dict({**expected, **normalized}, strict=True)
    if legacy_modules:
        LOG.warning('Legacy checkpoint uses initialized prompt modules: %s', legacy_modules)
    return dict(legacy_prompt_modules=legacy_modules,
                initialized_prompt_keys=sorted(prompt_keys),
                initialized_statistic_keys=initialized_statistics,
                strict_load=True)


def load_checkpoint(model, path):
    path = Path(path)
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    if not isinstance(checkpoint, Mapping) or 'model' not in checkpoint:
        raise TypeError("Expected a checkpoint with a 'model' state dict")
    report = load_checkpoint_state(model, checkpoint['model'])
    report.update(checkpoint=str(path), checkpoint_epoch=checkpoint.get('epoch'),
                  checkpoint_iteration=checkpoint.get('iter_num', checkpoint.get('global_step')),
                  optimizer_state_loaded=False, scheduler_state_loaded=False)
    return report
