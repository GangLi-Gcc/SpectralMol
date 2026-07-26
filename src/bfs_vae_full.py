"""
BFS-VAE Full Implementation
TreeEncoder (Tree-LSTM), GraphEncoder (GNN), TreeDecoder (re-exported)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional


# ─────────────────────────────────────────────────────────────
# Helper: N-ary Tree-LSTM cell
# ─────────────────────────────────────────────────────────────

class NaryTreeLSTMCell(nn.Module):
    """
    N-ary Tree-LSTM cell (max_arity children).
    Processes one node given concatenated children states.
    """
    def __init__(self, input_dim: int, hidden_dim: int, max_arity: int = 3):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.max_arity = max_arity

        # Input gate, forget gate per child, output gate, cell
        child_total = hidden_dim * max_arity
        self.W_i = nn.Linear(input_dim + child_total, hidden_dim)
        self.W_f = nn.ModuleList([
            nn.Linear(input_dim + child_total, hidden_dim)
            for _ in range(max_arity)
        ])
        self.W_o = nn.Linear(input_dim + child_total, hidden_dim)
        self.W_u = nn.Linear(input_dim + child_total, hidden_dim)

    def forward(self, x: torch.Tensor,
                children_h: List[torch.Tensor],
                children_c: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x: (batch, input_dim)
        children_h/c: list of up to max_arity (batch, hidden_dim) tensors
        Returns: h, c — each (batch, hidden_dim)
        """
        batch = x.size(0)
        device = x.device

        # Pad children to max_arity
        padded_h = []
        padded_c = []
        for k in range(self.max_arity):
            if k < len(children_h):
                padded_h.append(children_h[k])
                padded_c.append(children_c[k])
            else:
                padded_h.append(torch.zeros(batch, self.hidden_dim, device=device))
                padded_c.append(torch.zeros(batch, self.hidden_dim, device=device))

        h_cat = torch.cat(padded_h, dim=-1)  # (batch, hidden*max_arity)
        inp = torch.cat([x, h_cat], dim=-1)  # (batch, input_dim + hidden*max_arity)

        i_gate = torch.sigmoid(self.W_i(inp))
        o_gate = torch.sigmoid(self.W_o(inp))
        u = torch.tanh(self.W_u(inp))

        # Forget gates per child
        c = i_gate * u
        for k, (h_k, c_k) in enumerate(zip(padded_h, padded_c)):
            f_k = torch.sigmoid(self.W_f[k](inp))
            c = c + f_k * c_k

        h = o_gate * torch.tanh(c)
        return h, c


# ─────────────────────────────────────────────────────────────
# TreeEncoder: bottom-up Tree-LSTM → μ, logvar
# ─────────────────────────────────────────────────────────────

class TreeEncoder(nn.Module):
    """
    Bottom-up Tree-LSTM encoder.

    Input: tree_batch — a dict with:
        'node_labels': LongTensor (batch, max_nodes)  — vocab indices
        'node_mask':   BoolTensor  (batch, max_nodes)  — True = real node
        'children':    LongTensor  (batch, max_nodes, max_arity) — child indices (-1 = none)
        'node_order':  LongTensor  (batch, max_nodes) — processing order (leaves first)

    Output: mu, logvar — each (batch, latent_dim)
    """

    def __init__(self, vocab_size: int, hidden_dim: int = 450, latent_dim: int = 128,
                 max_arity: int = 3):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.max_arity = max_arity

        self.embed = nn.Embedding(vocab_size + 1, hidden_dim, padding_idx=0)
        self.cell = NaryTreeLSTMCell(hidden_dim, hidden_dim, max_arity)

        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

    def forward(self, tree_batch: Dict) -> Tuple[torch.Tensor, torch.Tensor]:
        # Support two calling modes:
        # 1. Full structured batch (dict with node_labels, node_mask, children, node_order)
        # 2. Simple token batch (dict with just 'node_labels' as a flat list of tokens per tree)
        if isinstance(tree_batch, dict) and 'children' in tree_batch:
            return self._forward_structured(tree_batch)
        else:
            return self._forward_simple(tree_batch)

    def _forward_simple(self, tree_batch) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Simplified path: treat each tree as a sequence of node labels,
        mean-pool embeddings → μ, logvar.
        Used when structured tree info isn't available.
        """
        if isinstance(tree_batch, dict):
            labels = tree_batch.get('node_labels', None)
        else:
            labels = tree_batch

        if labels is None:
            # Return zeros
            device = next(self.parameters()).device
            batch = 1
            mu = torch.zeros(batch, self.latent_dim, device=device)
            logvar = torch.zeros(batch, self.latent_dim, device=device)
            return mu, logvar

        if not isinstance(labels, torch.Tensor):
            labels = torch.tensor(labels, dtype=torch.long)
        if labels.dim() == 1:
            labels = labels.unsqueeze(0)

        device = next(self.parameters()).device
        labels = labels.to(device)
        mask = (labels > 0).float()  # (batch, seq)
        emb = self.embed(labels)     # (batch, seq, hidden)
        # Masked mean
        denom = mask.sum(dim=1, keepdim=True).clamp(min=1)
        pooled = (emb * mask.unsqueeze(-1)).sum(dim=1) / denom  # (batch, hidden)

        mu = self.fc_mu(pooled)
        logvar = self.fc_logvar(pooled)
        return mu, logvar

    def _forward_structured(self, tree_batch: Dict) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Full structured Tree-LSTM bottom-up pass.
        """
        node_labels = tree_batch['node_labels'].to(next(self.parameters()).device)
        node_mask   = tree_batch['node_mask'].to(next(self.parameters()).device)
        children    = tree_batch['children'].to(next(self.parameters()).device)
        node_order  = tree_batch['node_order'].to(next(self.parameters()).device)

        batch, max_nodes = node_labels.shape
        device = node_labels.device

        emb = self.embed(node_labels)  # (batch, max_nodes, hidden)

        H = torch.zeros(batch, max_nodes + 1, self.hidden_dim, device=device)
        C = torch.zeros(batch, max_nodes + 1, self.hidden_dim, device=device)
        # index 0 reserved as null child (index -1 → mapped to 0)

        # Process nodes in order (leaves first)
        for step in range(max_nodes):
            node_idx = node_order[:, step]   # (batch,) — which node to process
            valid = node_mask[torch.arange(batch), node_idx]  # (batch,) bool

            if not valid.any():
                continue

            x = emb[torch.arange(batch), node_idx]  # (batch, hidden)

            ch_h = []
            ch_c = []
            for k in range(self.max_arity):
                c_idx = children[torch.arange(batch), node_idx, k]  # (batch,)
                c_idx_clamped = c_idx.clamp(min=0)  # -1 → 0 (null)
                ch_h.append(H[torch.arange(batch), c_idx_clamped])
                ch_c.append(C[torch.arange(batch), c_idx_clamped])
                # Zero out null children
                null_mask = (c_idx < 0).float().unsqueeze(-1)
                ch_h[-1] = ch_h[-1] * (1 - null_mask)
                ch_c[-1] = ch_c[-1] * (1 - null_mask)

            h_new, c_new = self.cell(x, ch_h, ch_c)

            # Write back for valid nodes
            valid_idx = valid.nonzero(as_tuple=True)[0]
            for b in valid_idx:
                ni = node_idx[b].item() + 1  # +1 offset (0=null)
                H[b, ni] = h_new[b]
                C[b, ni] = c_new[b]

        # Root node is last in order
        root_idx = node_order[:, -1]  # (batch,)
        root_h = H[torch.arange(batch), root_idx + 1]

        mu = self.fc_mu(root_h)
        logvar = self.fc_logvar(root_h)
        return mu, logvar


# ─────────────────────────────────────────────────────────────
# GraphEncoder: message-passing GNN → μ, logvar
# ─────────────────────────────────────────────────────────────

class GraphEncoder(nn.Module):
    """
    Simple message-passing GNN for fragment graphs.

    Input: fragment_batch — dict with:
        'x':         FloatTensor (batch*N, node_feature_dim) or (batch, max_nodes, feat)
        'edge_index': LongTensor (2, num_edges)
        'batch':     LongTensor (batch*N,) — graph membership for each node
        OR simpler:
        'node_features': (batch, max_nodes, feat)
        'node_mask':     (batch, max_nodes)

    Output: mu, logvar — (batch, latent_dim)
    """

    def __init__(self, node_feature_dim: int = 256, edge_feature_dim: int = 10,
                 hidden_dim: int = 450, latent_dim: int = 128, num_layers: int = 3):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.num_layers = num_layers

        self.node_embed = nn.Linear(node_feature_dim, hidden_dim)
        self.edge_embed = nn.Linear(edge_feature_dim, hidden_dim)

        self.mp_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim)
            )
            for _ in range(num_layers)
        ])

        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

    def forward(self, fragment_batch) -> Tuple[torch.Tensor, torch.Tensor]:
        if fragment_batch is None:
            device = next(self.parameters()).device
            mu = torch.zeros(1, self.latent_dim, device=device)
            logvar = torch.zeros(1, self.latent_dim, device=device)
            return mu, logvar

        # Simple batched path: (batch, max_nodes, feat) + mask
        if isinstance(fragment_batch, dict) and 'node_features' in fragment_batch:
            return self._forward_batched(fragment_batch)

        # PyG sparse path
        if isinstance(fragment_batch, dict) and 'x' in fragment_batch:
            return self._forward_pyg(fragment_batch)

        # Fallback
        device = next(self.parameters()).device
        mu = torch.zeros(1, self.latent_dim, device=device)
        logvar = torch.zeros(1, self.latent_dim, device=device)
        return mu, logvar

    def _forward_batched(self, fb: Dict) -> Tuple[torch.Tensor, torch.Tensor]:
        x = fb['node_features'].to(next(self.parameters()).device)   # (B, N, feat)
        mask = fb['node_mask'].to(next(self.parameters()).device)     # (B, N)

        h = self.node_embed(x)  # (B, N, hidden)

        for layer in self.mp_layers:
            # Simple sum aggregation from neighbors (here: mean over all nodes as approx)
            # For a proper GNN we need adj; use global pool as fallback
            mask_f = mask.float().unsqueeze(-1)
            agg = (h * mask_f).sum(dim=1, keepdim=True) / mask_f.sum(dim=1, keepdim=True).clamp(min=1)
            h_agg = agg.expand_as(h)
            h = layer(torch.cat([h, h_agg], dim=-1)) + h  # residual

        # Global mean pool
        mask_f = mask.float().unsqueeze(-1)
        pooled = (h * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1)

        mu = self.fc_mu(pooled)
        logvar = self.fc_logvar(pooled)
        return mu, logvar

    def _forward_pyg(self, fb: Dict) -> Tuple[torch.Tensor, torch.Tensor]:
        """PyG Data-style input using torch_geometric scatter."""
        try:
            from torch_scatter import scatter_mean
        except ImportError:
            scatter_mean = None

        x = fb['x'].to(next(self.parameters()).device)
        edge_index = fb['edge_index'].to(next(self.parameters()).device)
        batch_idx = fb['batch'].to(next(self.parameters()).device)
        num_graphs = batch_idx.max().item() + 1

        h = self.node_embed(x)

        for layer in self.mp_layers:
            src, dst = edge_index
            agg = torch.zeros_like(h)
            agg.index_add_(0, dst, h[src])
            deg = torch.zeros(h.size(0), device=h.device)
            deg.index_add_(0, dst, torch.ones(src.size(0), device=h.device))
            deg = deg.clamp(min=1).unsqueeze(-1)
            agg = agg / deg
            h = layer(torch.cat([h, agg], dim=-1)) + h

        # Global mean pool per graph
        if scatter_mean is not None:
            pooled = scatter_mean(h, batch_idx, dim=0, dim_size=num_graphs)
        else:
            pooled = torch.zeros(num_graphs, self.hidden_dim, device=h.device)
            for g in range(num_graphs):
                mask = (batch_idx == g)
                if mask.any():
                    pooled[g] = h[mask].mean(dim=0)

        mu = self.fc_mu(pooled)
        logvar = self.fc_logvar(pooled)
        return mu, logvar


# ─────────────────────────────────────────────────────────────
# Re-export TreeDecoder from tree_decoder.py
# ─────────────────────────────────────────────────────────────

from tree_decoder import TreeDecoder


# ─────────────────────────────────────────────────────────────
# Quick sanity test
# ─────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print("Testing bfs_vae_full components...")

    vocab_size = 100
    hidden_dim = 128
    latent_dim = 64

    # TreeEncoder — simple path
    enc = TreeEncoder(vocab_size=vocab_size, hidden_dim=hidden_dim, latent_dim=latent_dim)
    tree_input = {'node_labels': torch.randint(1, vocab_size, (4, 10))}
    mu, logvar = enc(tree_input)
    print(f"  TreeEncoder (simple) mu: {mu.shape}, logvar: {logvar.shape}")

    # GraphEncoder — batched path
    genc = GraphEncoder(node_feature_dim=32, hidden_dim=hidden_dim, latent_dim=latent_dim)
    frag_input = {
        'node_features': torch.randn(4, 8, 32),
        'node_mask': torch.ones(4, 8, dtype=torch.bool)
    }
    mu2, logvar2 = genc(frag_input)
    print(f"  GraphEncoder (batched) mu: {mu2.shape}")

    # TreeDecoder
    dec = TreeDecoder(vocab_size=vocab_size, latent_dim=latent_dim, hidden_dim=hidden_dim)
    z = torch.randn(2, latent_dim)
    trees = dec(z)
    print(f"  TreeDecoder generated {len(trees)} trees, first has {len(trees[0]['nodes'])} nodes")

    print("All tests passed!")
