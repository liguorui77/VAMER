import torch
import torch.nn as nn
import torch.nn.init as init
import torch.nn.functional as F
from config import DEVICE
import numpy as np


class GraphAttentionLayer(nn.Module):
    """
    reference: https://github.com/xptree/DeepInf
    """
    def __init__(self, att_head, in_dim, out_dim, dp_gnn, leaky_alpha=0.2):
        super(GraphAttentionLayer, self).__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.dp_gnn = dp_gnn

        self.att_head = att_head
        self.W = nn.Parameter(torch.Tensor(self.att_head, self.in_dim, self.out_dim))
        self.b = nn.Parameter(torch.Tensor(self.out_dim))

        self.w_src = nn.Parameter(torch.Tensor(self.att_head, self.out_dim, 1))
        self.w_dst = nn.Parameter(torch.Tensor(self.att_head, self.out_dim, 1))
        self.leaky_alpha = leaky_alpha
        self.init_gnn_param()

        # 确保输入维度满足: in_dim = out_dim * att_head
        assert self.in_dim == self.out_dim * self.att_head
        self.H = nn.Linear(self.in_dim, self.in_dim)
        init.xavier_normal_(self.H.weight)

    def init_gnn_param(self):
        init.xavier_uniform_(self.W.data)
        init.zeros_(self.b.data)
        init.xavier_uniform_(self.w_src.data)
        init.xavier_uniform_(self.w_dst.data)

    def forward(self, feat_in, adj=None):
        if feat_in.dim() == 4:
            feat_in = feat_in.mean(dim=2)

        batch, N, in_dim = feat_in.size()
        assert in_dim == self.in_dim, f"Input dimension mismatch: got {in_dim}, expected {self.in_dim}"

        feat_in_ = feat_in.unsqueeze(1)  # [bs, 1, N, in_dim]
        h = torch.matmul(feat_in_, self.W)  # [bs, att_head, N, out_dim]
        attn_src = torch.matmul(torch.tanh(h), self.w_src)  # [bs, att_head, N, 1]
        attn_dst = torch.matmul(torch.tanh(h), self.w_dst)  # [bs, att_head, N, 1]
        attn = attn_src.expand(-1, -1, -1, N) + attn_dst.expand(-1, -1, -1, N).permute(0, 1, 3, 2)  # [bs, att_head, N, N]
        attn = F.leaky_relu(attn, self.leaky_alpha, inplace=True)

        if adj is not None:
            # 将 adj 转为 numpy，再转为 torch
            adj = np.array(adj)
            adj = torch.tensor(adj, dtype=torch.float32, device=DEVICE)

        mask = 1 - adj.unsqueeze(1)  # [bs, 1, N, N]
        attn.data.masked_fill_(mask.bool(), -999)
        attn = F.softmax(attn, dim=-1)  # [bs, att_head, N, N]
        feat_out = torch.matmul(attn, h) + self.b  # [bs, att_head, N, out_dim]
        feat_out = feat_out.transpose(1, 2).contiguous().view(batch, N, -1)
        feat_out = F.elu(feat_out)
        gate = torch.sigmoid(self.H(feat_in))  # [bs, N, in_dim]
        feat_out = gate * feat_out + (1 - gate) * feat_in

        feat_out = F.dropout(feat_out, self.dp_gnn, training=self.training)
        return feat_out

    def __repr__(self):
        return (self.__class__.__name__
                + ' ('
                + str(self.in_dim)
                + ' -> '
                + str(self.out_dim*self.att_head)
                + ')')
