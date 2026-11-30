try:  # python -m src.train（src 是包）
    from ...utils.transformer_encoder import transformer_encoder as encoder
    from ...utils.embedding import embedding
except ImportError:  # python src/xxx.py（src 在 sys.path 上，utils 是顶层包）
    from utils.transformer_encoder import transformer_encoder as encoder
    from utils.embedding import embedding
import torch
from torch import nn, Tensor
from torch.utils.checkpoint import checkpoint


def _has_trainable(module: nn.Module) -> bool:
    return any(p.requires_grad for p in module.parameters())


def _ckpt(module, *args):
    """激活重算：用一次额外前向换掉保存的中间激活。

    checkpoint 要求至少一个输入带梯度，否则参数拿不到梯度（静默错误）。
    冻结层输出是叶子张量，直接打开 requires_grad 即可。
    """
    if not module.training:
        return module(*args)
    args = list(args)
    if not any(t.requires_grad for t in args if isinstance(t, Tensor)):
        args[0] = args[0].requires_grad_(True)
    return checkpoint(module, *args, use_reentrant=False)


class BERT(nn.Module):
    """BERT模型\n
    input:
        x (Tensor): shape[batch,max_len],第一维为句子数量，第二维为句子长度，存token ID
        mask (Tensor): 掩饰码,shape[batch,max_len],与每条句子一一对应
    Args:
        num (int): 词典大小
        dim (int): token维度
        L (int): encoder层数
        H (int): 注意力头
    """

    def __init__(self, num, dim, L, H, dropout):
        super().__init__()
        self.embedding = embedding(num, dim, dropout)
        self.layers = nn.ModuleList()
        ffn = 4 * dim
        for i in range(0, L):
            self.layers.append(encoder(dim, H, ffn, dropout))
        # 置 True 后，只对「含可训练参数」的层做激活重算（省显存、慢约 25%）
        self.grad_checkpoint = False

    def forward(self, x: Tensor, mask: Tensor):
        x = self.embedding(x)
        mask = mask.unsqueeze(1)
        for layer in self.layers:
            if self.grad_checkpoint and _has_trainable(layer):
                x = _ckpt(layer, x, mask)
            else:
                x = layer(x, mask)
        return x
