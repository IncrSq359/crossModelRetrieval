import torch
from torch import Tensor


class EmbeddingQueue:
    def __init__(self, size, dim, device):
        self.q = torch.zeros(size, dim, device=device)
        self.size = size
        self.dim = dim
        self.ptr = 0
        self.filled = 0

    @torch.no_grad()
    def push(self, e: Tensor):
        e = e.detach().float()
        b = e.shape[0]
        end = self.ptr+b
        if (end <= self.size):
            self.q[self.ptr:end] = e
        else:
            head = self.size-self.ptr
            self.q[self.ptr:] = e[:head]
            self.q[:b - head] = e[head:]   # 回绕的剩余部分写到开头（长度 = b - head）
        self.ptr = end % self.size
        self.filled = min(self.filled+b, self.size)

    def get(self) -> Tensor:
        return self.q if self.filled >= self.size else self.q[:self.filled]
