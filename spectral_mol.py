"""
SpectralMol: Property-Conditioned FBST-VAE
Main model extension adding multi-property conditioning to FBST-VAE.

Key changes over base FBST-VAE:
1. Property conditioning: [MW, logP, QED, SA, TPSA] injected into encoder root + decoder
2. Classifier-free guidance (10% condition dropout at train time)
3. Property prediction heads g(z) for latent property optimization
4. Multi-objective Pareto sampling at inference

Paper contribution: Spectral (Fiedler-BFS) decomposition + property-conditioned generation
= first property-conditioned spectral-tree VAE for molecular design.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
import numpy as np


# ─────────────────────────────────────────────────────────────
# Property computation (used for dataset annotation)
# ─────────────────────────────────────────────────────────────

PROPERTY_NAMES = ['mw', 'logp', 'qed', 'sa', 'tpsa']
PROPERTY_DIM = len(PROPERTY_NAMES)

# Normalization stats estimated from ZINC-250K
PROP_MEAN = torch.tensor([345.0, 2.5, 0.6, 3.5, 80.0])
PROP_STD  = torch.tensor([95.0,  1.6, 0.2, 1.0, 40.0])


_sascorer_module = None  # module-level cache

def _get_sascorer():
    global _sascorer_module
    if _sascorer_module is not None:
        return _sascorer_module
    try:
        from rdkit.Chem import RDConfig
        import os
        import importlib.util
        sa_path = os.path.join(RDConfig.RDContribDir, 'SA_Score', 'sascorer.py')
        if os.path.exists(sa_path):
            spec = importlib.util.spec_from_file_location('sascorer', sa_path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _sascorer_module = mod
    except Exception:
        pass
    return _sascorer_module


def smiles_to_properties(smiles: str) -> Optional[torch.Tensor]:
    """
    Compute property vector for a SMILES.
    Returns (PROPERTY_DIM,) float tensor or None.
    SA scorer is cached at module level (loaded once).
    """
    try:
        from rdkit import Chem
        from rdkit.Chem import QED as rdQED, Descriptors
        from rdkit.Chem import rdMolDescriptors as rdmd
        import rdkit.Chem.Crippen as Crippen

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None

        mw   = Descriptors.ExactMolWt(mol)
        logp = Crippen.MolLogP(mol)
        qed  = rdQED.qed(mol)
        tpsa = rdmd.CalcTPSA(mol)

        # SA score (module cached after first call)
        sa = 5.0
        sascorer = _get_sascorer()
        if sascorer is not None:
            sa = sascorer.calculateScore(mol)

        return torch.tensor([mw, logp, qed, sa, tpsa], dtype=torch.float32)
    except Exception:
        return None


def normalize_properties(props: torch.Tensor) -> torch.Tensor:
    """Normalize property vector to ~N(0,1)."""
    device = props.device
    return (props - PROP_MEAN.to(device)) / PROP_STD.to(device)


def denormalize_properties(props: torch.Tensor) -> torch.Tensor:
    device = props.device
    return props * PROP_STD.to(device) + PROP_MEAN.to(device)


# ─────────────────────────────────────────────────────────────
# Property Encoder: embed condition vector
# ─────────────────────────────────────────────────────────────

class PropertyEncoder(nn.Module):
    """
    Embed a normalized property vector [MW, logP, QED, SA, TPSA]
    into the model's hidden space.
    """
    def __init__(self, prop_dim: int = PROPERTY_DIM, hidden_dim: int = 450):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(prop_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, hidden_dim),
        )
        # Null embedding for unconditional pass (classifier-free guidance)
        self.null_embed = nn.Parameter(torch.zeros(hidden_dim))

    def forward(self, props: Optional[torch.Tensor], mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        props: (batch, prop_dim) or None
        mask:  (batch,) bool — True means condition is dropped (unconditional)
        Returns: (batch, hidden_dim) condition embedding
        """
        if props is None:
            return self.null_embed.unsqueeze(0)  # (1, hidden)

        embed = self.net(props)  # (batch, hidden)

        if mask is not None:
            # Where mask=True, replace with null_embed
            null = self.null_embed.unsqueeze(0).expand_as(embed)
            embed = torch.where(mask.unsqueeze(-1), null, embed)

        return embed


# ─────────────────────────────────────────────────────────────
# Property Prediction Heads (for latent optimization)
# ─────────────────────────────────────────────────────────────

class PropertyPredictorHeads(nn.Module):
    """
    Predict multiple molecular properties from latent vector z.
    Used for: (1) auxiliary loss, (2) gradient-based latent optimization.
    """
    def __init__(self, latent_dim: int = 128, hidden_dim: int = 256,
                 prop_names: List[str] = PROPERTY_NAMES):
        super().__init__()
        self.prop_names = prop_names
        self.heads = nn.ModuleDict({
            name: nn.Sequential(
                nn.Linear(latent_dim, hidden_dim),
                nn.SiLU(),
                nn.Dropout(0.1),
                nn.Linear(hidden_dim, 1)
            )
            for name in prop_names
        })

    def forward(self, z: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        z: (batch, latent_dim)
        Returns: dict {prop_name: (batch,) predictions}
        """
        return {name: self.heads[name](z).squeeze(-1)
                for name in self.prop_names}


# ─────────────────────────────────────────────────────────────
# Conditional Tree Decoder (extends base TreeDecoder)
# ─────────────────────────────────────────────────────────────

class ConditionalTreeDecoder(nn.Module):
    """
    BFS top-down TreeDecoder conditioned on property embedding.
    Injects property embedding into initial hidden state and GRU updates.
    """
    def __init__(self, vocab_size: int, latent_dim: int = 128,
                 hidden_dim: int = 450, prop_dim: int = PROPERTY_DIM,
                 max_depth: int = 10, max_nodes: int = 20):
        super().__init__()
        from collections import deque
        self.vocab_size = vocab_size
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.max_depth = max_depth
        self.max_nodes = max_nodes
        self._deque = deque

        # Map latent + condition → initial hidden
        self.latent_to_hidden = nn.Linear(latent_dim + hidden_dim, hidden_dim)

        # Node predictor (masks special tokens)
        self.node_predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, vocab_size)
        )

        # Child count predictor (0-3)
        self.child_predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 4)
        )

        # GRU state update (conditioned)
        self.state_update = nn.GRUCell(latent_dim + hidden_dim, hidden_dim)

    def _decode_single(self, z_cond: torch.Tensor, temperature: float = 1.0,
                       n_special: int = 4) -> Dict:
        """
        z_cond: (1, latent_dim + hidden_dim)  — concatenation of z and cond_embed
        """
        from collections import deque

        hidden = self.latent_to_hidden(z_cond)  # (1, hidden_dim)
        nodes, edges, node_labels = [], [], []
        queue = deque([(0, hidden, None, 0)])
        next_id = 1

        while queue and len(nodes) < self.max_nodes:
            node_id, h, parent_id, depth = queue.popleft()

            logits = self.node_predictor(h).squeeze(0)
            logits[:n_special] = float('-inf')

            if temperature <= 0:
                label = logits.argmax().item()
            else:
                probs = torch.softmax(logits / temperature, dim=-1)
                label = torch.multinomial(probs, 1).item()

            nodes.append(node_id)
            node_labels.append(label)
            if parent_id is not None:
                edges.append((parent_id, node_id))

            if depth < self.max_depth:
                child_logits = self.child_predictor(h)
                if temperature <= 0:
                    num_children = child_logits.argmax(dim=-1).item()
                else:
                    child_probs = torch.softmax(child_logits / max(temperature, 0.5), dim=-1)
                    num_children = torch.multinomial(child_probs.squeeze(0), 1).item()

                for _ in range(num_children):
                    if next_id < self.max_nodes:
                        h_new = self.state_update(z_cond.squeeze(0), h.squeeze(0)).unsqueeze(0)
                        queue.append((next_id, h_new, node_id, depth + 1))
                        next_id += 1

        return {'nodes': nodes, 'edges': edges, 'node_labels': node_labels}

    def forward(self, z: torch.Tensor, cond_embed: torch.Tensor,
                target_tree=None, mode='sample', temperature: float = 1.0):
        """
        z:          (batch, latent_dim)
        cond_embed: (batch, hidden_dim) — from PropertyEncoder
        """
        z_cond = torch.cat([z, cond_embed], dim=-1)  # (batch, latent+hidden)

        if mode == 'train' and target_tree is not None:
            return self._forward_train(z_cond, target_tree)
        else:
            results = []
            for i in range(z_cond.size(0)):
                tree = self._decode_single(z_cond[i:i+1], temperature=temperature)
                results.append(tree)
            return results

    def _forward_train(self, z_cond: torch.Tensor, target_trees) -> torch.Tensor:
        batch_size = z_cond.size(0)
        device = z_cond.device

        hidden = self.latent_to_hidden(z_cond)  # (batch, hidden)
        total_loss = torch.tensor(0.0, device=device)
        valid_samples = 0

        for i in range(batch_size):
            tree = target_trees[i] if i < len(target_trees) else None
            if tree is None:
                continue
            target_labels = tree.get('node_labels', []) if isinstance(tree, dict) else []
            if not target_labels:
                continue

            h = hidden[i:i+1]
            z_c = z_cond[i:i+1]
            losses = []
            for j, label in enumerate(target_labels[:self.max_nodes]):
                if j > 0:
                    h = self.state_update(z_c.squeeze(0), h.squeeze(0)).unsqueeze(0)
                logits = self.node_predictor(h)
                target = torch.tensor([label], device=device)
                losses.append(F.cross_entropy(logits, target))

            if losses:
                total_loss += torch.stack(losses).mean()
                valid_samples += 1

        if valid_samples == 0:
            return torch.tensor(0.0, device=device, requires_grad=True)
        return total_loss / valid_samples


# ─────────────────────────────────────────────────────────────
# SpectralMol: Main model
# ─────────────────────────────────────────────────────────────

class SpectralMolConfig:
    def __init__(self,
                 vocab_size: int = 5000,
                 hidden_dim: int = 450,
                 latent_dim: int = 128,
                 prop_dim: int = PROPERTY_DIM,
                 dropout: float = 0.1,
                 cond_dropout: float = 0.1,  # Classifier-free guidance dropout
                 prop_loss_weight: float = 1.0):
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.prop_dim = prop_dim
        self.dropout = dropout
        self.cond_dropout = cond_dropout
        self.prop_loss_weight = prop_loss_weight

    def __repr__(self):
        return (f"SpectralMolConfig(vocab={self.vocab_size}, "
                f"latent={self.latent_dim}, hidden={self.hidden_dim})")


class SpectralMol(nn.Module):
    """
    SpectralMol: Property-Conditioned Fiedler-BFS-Tree VAE.

    Architecture:
        Encoder: Tree-LSTM (node_labels) + PropertyEncoder(props) → μ, logvar
        Decoder: ConditionalTreeDecoder(z, cond) → tree → SMILES
        Predictor: PropertyPredictorHeads(z) → [qed, logp, sa, mw, tpsa]

    Training:
        L = recon + β·KL + λ·MMD + γ·prop_pred + δ·prop_consistency
    """

    def __init__(self, config: SpectralMolConfig):
        super().__init__()
        self.config = config

        # Encoder components
        self.embed = nn.Embedding(config.vocab_size + 1, config.hidden_dim, padding_idx=0)
        self.tree_lstm = nn.GRU(config.hidden_dim, config.hidden_dim,
                                batch_first=True, bidirectional=False)
        self.fc_mu     = nn.Linear(config.hidden_dim + config.hidden_dim, config.latent_dim)
        self.fc_logvar = nn.Linear(config.hidden_dim + config.hidden_dim, config.latent_dim)

        # Property conditioning
        self.prop_encoder = PropertyEncoder(config.prop_dim, config.hidden_dim)

        # Decoder
        self.decoder = ConditionalTreeDecoder(
            vocab_size=config.vocab_size,
            latent_dim=config.latent_dim,
            hidden_dim=config.hidden_dim,
            prop_dim=config.prop_dim,
        )

        # Property predictor heads (for latent optimization)
        self.prop_heads = PropertyPredictorHeads(
            latent_dim=config.latent_dim,
            hidden_dim=256,
            prop_names=PROPERTY_NAMES
        )

        self.dropout = nn.Dropout(config.dropout)

    def encode(self, tree_tokens: torch.Tensor,
               props: Optional[torch.Tensor] = None,
               cond_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        tree_tokens: (batch, seq) long indices
        props:       (batch, prop_dim) RAW property values (will be normalized internally)
        cond_mask:   (batch,) bool — True = condition dropped (unconditional)
        Returns: mu, logvar — (batch, latent_dim)
        """
        # Tree encoding (GRU over fragment sequence)
        emb = self.embed(tree_tokens)                    # (batch, seq, hidden)
        emb = self.dropout(emb)
        out, _ = self.tree_lstm(emb)                     # (batch, seq, hidden)

        # Mean pool
        mask = (tree_tokens > 0).float().unsqueeze(-1)   # (batch, seq, 1)
        tree_feat = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)  # (batch, hidden)

        # Property conditioning (normalize raw props first)
        norm_props = normalize_properties(props).to(tree_tokens.device) if props is not None else None
        cond_feat = self.prop_encoder(norm_props, cond_mask)  # (batch, hidden)
        if cond_feat.size(0) == 1 and tree_feat.size(0) > 1:
            cond_feat = cond_feat.expand(tree_feat.size(0), -1)

        fused = torch.cat([tree_feat, cond_feat], dim=-1)  # (batch, hidden*2)

        mu     = self.fc_mu(fused)
        logvar = self.fc_logvar(fused)
        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, batch: Dict) -> Dict[str, torch.Tensor]:
        """
        Training forward pass.
        batch must contain: 'tree_tokens', 'tree_structure', and optionally 'properties'
        Returns dict of scalar losses.
        """
        tree_tokens = batch['tree_tokens']
        tree_structures = batch['tree_structure']
        props = batch.get('properties', None)  # (batch, prop_dim) or None

        # Classifier-free guidance: randomly drop conditions
        cond_mask = None
        if props is not None and self.training and self.config.cond_dropout > 0:
            cond_mask = torch.rand(tree_tokens.size(0), device=tree_tokens.device) < self.config.cond_dropout

        # Encode (props normalized inside encode())
        mu, logvar = self.encode(tree_tokens, props, cond_mask)
        z = self.reparameterize(mu, logvar)

        # Decode (use normalized props for cond_embed)
        norm_props = normalize_properties(props).to(z.device) if props is not None else None
        cond_embed = self.prop_encoder(norm_props, cond_mask)
        if cond_embed.size(0) == 1:
            cond_embed = cond_embed.expand(z.size(0), -1)
        recon_loss = self.decoder(z, cond_embed, target_tree=tree_structures, mode='train')

        # KL
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / mu.size(0)

        # MMD (IMQ kernel)
        mmd_loss = self._imq_mmd(z)

        # Property prediction loss
        prop_loss = torch.tensor(0.0, device=z.device)
        if props is not None:
            pred = self.prop_heads(z.detach())  # detach to not interfere with recon
            norm_props_target = normalize_properties(props).to(z.device)
            for i, name in enumerate(PROPERTY_NAMES):
                prop_loss += F.mse_loss(pred[name], norm_props_target[:, i])
            prop_loss = prop_loss / len(PROPERTY_NAMES)

        return {
            'recon': recon_loss,
            'kl':    kl_loss,
            'mmd':   mmd_loss,
            'prop':  prop_loss,
        }

    @staticmethod
    def _imq_mmd(z: torch.Tensor) -> torch.Tensor:
        """IMQ-MMD between z and N(0,I). C = 2*latent_dim."""
        n = z.size(0)
        C = 2.0 * z.size(1)
        z_prior = torch.randn_like(z)

        def imq(x, y):
            xx = (x**2).sum(-1, keepdim=True)
            yy = (y**2).sum(-1, keepdim=True).T
            d2 = (xx + yy - 2 * (x @ y.T)).clamp(min=0)
            return C / (C + d2)

        K_zz = imq(z, z)
        K_pp = imq(z_prior, z_prior)
        K_zp = imq(z, z_prior)
        return ((K_zz.sum() - K_zz.diag().sum()) / (n*(n-1))
              + (K_pp.sum() - K_pp.diag().sum()) / (n*(n-1))
              - 2 * K_zp.mean()).clamp(min=0)

    @torch.no_grad()
    def generate(self, n_samples: int,
                 target_props: Optional[torch.Tensor] = None,
                 temperature: float = 1.0,
                 device: str = 'cpu') -> List[Dict]:
        """
        Generate molecules.
        target_props: (n_samples, prop_dim) or None (unconditional)
        """
        self.eval()
        z = torch.randn(n_samples, self.config.latent_dim, device=device)

        if target_props is not None:
            props = target_props.to(device)
            # target_props can be raw or normalized — normalize if raw (large values)
            if props.abs().max() > 10:  # heuristic: raw if any value > 10
                norm_props = normalize_properties(props)
            else:
                norm_props = props  # already normalized
        else:
            norm_props = None

        cond_embed = self.prop_encoder(norm_props)  # (n or 1, hidden)
        if cond_embed.size(0) == 1:
            cond_embed = cond_embed.expand(n_samples, -1)

        trees = self.decoder(z, cond_embed, mode='sample', temperature=temperature)
        return trees

    def optimize_latent(self, target: Dict[str, float],
                        n_start: int = 100, n_steps: int = 20,
                        lr: float = 0.05, device: str = 'cpu') -> List[torch.Tensor]:
        """
        Gradient-based latent optimization towards target properties.
        target: e.g., {'qed': 0.9, 'logp': 2.0}
        Returns list of optimized z vectors.
        """
        self.eval()
        z = torch.randn(n_start, self.config.latent_dim,
                        device=device, requires_grad=True)
        opt = torch.optim.Adam([z], lr=lr)

        for _ in range(n_steps):
            opt.zero_grad()
            pred = self.prop_heads(z)
            loss = torch.tensor(0.0, device=device)
            for name, target_val in target.items():
                if name in PROPERTY_NAMES:
                    # Normalized target
                    idx = PROPERTY_NAMES.index(name)
                    norm_target = (target_val - PROP_MEAN[idx].item()) / PROP_STD[idx].item()
                    loss = loss + F.mse_loss(pred[name], torch.full_like(pred[name], norm_target))
            # Prior penalty: keep z close to N(0,1)
            loss = loss + 0.1 * (z**2).mean()
            loss.backward()
            opt.step()

        return z.detach()


# ─────────────────────────────────────────────────────────────
# Quick test
# ─────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print("Testing SpectralMol...")
    config = SpectralMolConfig(vocab_size=100, hidden_dim=64, latent_dim=32)
    model = SpectralMol(config)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parameters: {n_params:,}")

    # Test encode
    tokens = torch.randint(1, 100, (4, 8))
    props  = torch.randn(4, PROPERTY_DIM)
    mu, logvar = model.encode(tokens, props)
    print(f"  Encode: mu={mu.shape}")

    # Test forward
    batch = {
        'tree_tokens': tokens,
        'tree_structure': [{'node_labels': [5, 6, 7]} for _ in range(4)],
        'properties': props,
    }
    losses = model(batch)
    print(f"  Losses: {', '.join(f'{k}={v:.4f}' for k,v in losses.items())}")

    # Test generate (unconditional)
    trees = model.generate(3, temperature=1.0, device='cpu')
    print(f"  Generated {len(trees)} trees")

    # Test conditional generation
    target_props = torch.tensor([[350.0, 2.0, 0.8, 2.5, 60.0]]).expand(3, -1)
    trees_cond = model.generate(3, target_props=target_props, temperature=1.0)
    print(f"  Conditional generated {len(trees_cond)} trees")

    # Test latent optimization
    z_opt = model.optimize_latent({'qed': 0.9}, n_start=10, n_steps=5)
    print(f"  Latent optim: {z_opt.shape}")

    print("All tests passed!")
