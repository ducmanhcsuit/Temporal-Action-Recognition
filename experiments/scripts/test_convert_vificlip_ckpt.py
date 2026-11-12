"""Self-check for convert_vificlip_ckpt.compare:  python test_convert_vificlip_ckpt.py"""
import torch

from convert_vificlip_ckpt import compare

model = {'a': torch.zeros(2), 'b': torch.zeros(3), 'prompt_learner.complete_text_embeddings': torch.zeros(101, 30, 512)}
buf_400 = {'prompt_learner.complete_text_embeddings': torch.zeros(400, 77, 512)}

assert compare({'a': torch.zeros(2), 'b': torch.zeros(3), **buf_400}, model) == ([], [], [])  # class buffers are ignored
assert compare({'a': torch.zeros(2), **buf_400}, model) == (['b'], [], [])
assert compare({'a': torch.zeros(2), 'b': torch.zeros(3), 'c': torch.zeros(1)}, model) == ([], ['c'], [])
assert compare({'a': torch.zeros(2), 'b': torch.zeros(4)}, model) == ([], [], ['b: (4,) vs (3,)'])
print('compare OK')
