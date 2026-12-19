#!/usr/bin/env python3
"""Gera logits de atenção MLA sintética em PyTorch para o teste Rust."""
import json
import torch

torch.set_num_threads(1)


def matrix(rows, cols, seed):
    return torch.tensor([((i * 7 + seed * 3) % 19 - 9) / 16
                         for i in range(rows * cols)], dtype=torch.float32).reshape(rows, cols)


def rms(x, w):
    return x * torch.rsqrt(x.square().mean() + 1e-5) * w


def rotate(x, position):
    # O layout de Kimi permuta pares antes de rotate_half.
    x = x.reshape(-1, 2).T.reshape(-1)
    half = x.numel() // 2
    angle = position * torch.tensor([1.0, 0.1])
    cos, sin = angle.cos().repeat(2), angle.sin().repeat(2)
    rotated = torch.cat((-x[half:], x[:half]))
    return x * cos + rotated * sin


qa, qb = matrix(2, 4, 1), matrix(12, 2, 2)
ka, kb, out = matrix(6, 4, 3), matrix(8, 2, 4), matrix(4, 4, 5)
keys, values, outputs = [[], []], [[], []], []
for pos, x in enumerate([torch.tensor([1., 2., -1., 0.5]), torch.tensor([-0.5, 1., 0.25, 2.])]):
    q = (qb @ rms(qa @ x, torch.ones(2))).reshape(2, 6)
    latent = ka @ x
    k = (kb @ rms(latent[:2], torch.ones(2))).reshape(2, 4)
    context = []
    for head in range(2):
        query = torch.cat((q[head, :2], rotate(q[head, 2:], pos)))
        key = torch.cat((k[head, :2], rotate(latent[2:], pos)))
        keys[head].append(key)
        values[head].append(k[head, 2:])
        scores = torch.stack(keys[head]) @ query / (6.0 ** 0.5)
        context.append(torch.softmax(scores, dim=0) @ torch.stack(values[head]))
    outputs.append((out @ torch.cat(context)).tolist())
print(json.dumps(outputs))
