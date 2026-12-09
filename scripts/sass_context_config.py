"""Runtime-only context configuration; never rewrites pretrained model files."""
import argparse
import json
from pathlib import Path


def load_context_config(model, max_length=32768, yarn_factor=None):
    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(Path(model).resolve(), local_files_only=True)
    original = config.max_position_embeddings
    if yarn_factor is None:
        if max_length > original:
            raise ValueError('Long context requires an explicit --yarn-factor')
        return config
    if config.model_type != 'qwen2':
        raise ValueError('This context override is implemented only for qwen2')
    if original != 32768:
        raise ValueError('Expected unchanged 32768-token base configuration')
    if yarn_factor <= 1 or max_length > original * yarn_factor:
        raise ValueError('Invalid YaRN factor or requested length exceeds scaled context')
    base = getattr(config, 'rope_parameters', None) or getattr(config, 'rope_scaling', None) or {}
    if base.get('rope_type', 'default') != 'default':
        raise ValueError('Base model already has non-default RoPE; refusing double scaling')
    rope = dict(rope_type='yarn', factor=float(yarn_factor),
                original_max_position_embeddings=original,
                rope_theta=base.get('rope_theta', getattr(config, 'rope_theta', 1000000.0)))
    # Reconstruct instead of mutating aliases after configuration normalization.
    data = config.to_dict()
    data.pop('rope_scaling', None)
    data['rope_parameters'] = rope
    data['max_position_embeddings'] = max_length
    config = type(config).from_dict(data)
    effective = config.to_dict().get('rope_parameters', {})
    if effective.get('rope_type') != 'yarn' or effective.get('factor') != yarn_factor:
        raise ValueError('Installed Transformers did not preserve requested YaRN configuration')
    if hasattr(config, 'validate_rope'):
        config.validate_rope()
    return config


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--max-length', type=int, default=40960)
    p.add_argument('--yarn-factor', type=float, default=1.25)
    a = p.parse_args()
    c = load_context_config(a.model, a.max_length, a.yarn_factor)
    print(json.dumps({'max_length': a.max_length, 'max_position_embeddings': c.max_position_embeddings,
                      'rope_parameters': c.to_dict().get('rope_parameters'),
                      'scope': 'configuration preflight only; no weights or GPU loaded'}, indent=2))
