def sdpa_checkpoint(weights, expected_keys):
    """Drop only the checkpoint's empty Transformer Engine serialization buffers."""
    import torch
    expected_keys=set(expected_keys)
    empty_te_keys={f'blocks.{i}.{attn}.te_attention._extra_state'
                   for i in range(30) for attn in ('self_attn','cross_attn')}
    unexpected=set(weights)-expected_keys
    assert unexpected==empty_te_keys, f'Unexpected checkpoint keys: {sorted(unexpected)}'
    assert not expected_keys-set(weights), 'Missing model weights'
    for key in sorted(empty_te_keys):
        value=weights[key]
        assert torch.is_tensor(value) and value.dtype==torch.uint8 and tuple(value.shape)==(0,), key
    filtered={key:value for key,value in weights.items() if key not in empty_te_keys}
    assert set(filtered)==expected_keys
    return filtered,sorted(empty_te_keys)
