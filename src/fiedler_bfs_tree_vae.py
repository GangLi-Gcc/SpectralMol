"""
Fiedler-BFS-Tree VAE Model Wrapper
Compatible interface for training scripts
"""

import torch
import torch.nn as nn
from typing import Dict, List, Tuple
import sys
import os

# Import from existing implementation
sys.path.insert(0, os.path.dirname(__file__))
from bfs_vae_full import TreeEncoder, GraphEncoder, TreeDecoder


class FiedlerBFSTreeVAEConfig:
    """Configuration for Fiedler-BFS-Tree VAE"""
    def __init__(self,
                 vocab_size: int = 1000,
                 embed_dim: int = 256,
                 hidden_dim: int = 450,
                 latent_dim: int = 56,
                 tree_embed_dim: int = 128,
                 num_layers: int = 3,
                 dropout: float = 0.1,
                 max_fragment_size: int = 20):
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.tree_embed_dim = tree_embed_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.max_fragment_size = max_fragment_size

    def __repr__(self):
        return f"FiedlerBFSTreeVAEConfig(vocab_size={self.vocab_size}, hidden_dim={self.hidden_dim}, latent_dim={self.latent_dim})"


class FiedlerBFSTreeVAE(nn.Module):
    """
    Fiedler-BFS-Tree VAE for molecular graph generation.
    Wrapper around existing BFS-TREE-VAE implementation.
    """

    def __init__(self, config: FiedlerBFSTreeVAEConfig):
        super().__init__()
        self.config = config
        
        # Tree encoder for hierarchical structure
        self.tree_encoder = TreeEncoder(
            vocab_size=config.vocab_size,
            hidden_dim=config.hidden_dim,
            latent_dim=config.latent_dim
        )
        
        # Graph encoder for fragments
        self.fragment_encoder = GraphEncoder(
            node_feature_dim=config.embed_dim,
            edge_feature_dim=10,
            hidden_dim=config.hidden_dim,
            latent_dim=config.latent_dim
        )
        
        # Decoder
        self.decoder = TreeDecoder(
            vocab_size=config.vocab_size,
            latent_dim=config.latent_dim,
            hidden_dim=config.hidden_dim
        )
    
    def encode(self, tree_batch, fragment_batch=None):
        """Encode trees to latent space (simplified - tree only)"""
        mu, logvar = self.tree_encoder(tree_batch)
        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        """Reparameterization trick"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z):
        """Decode latent vector to tree structure"""
        return self.decoder(z)
    
    def forward(self, tree_tokens, fragment_tokens, tree_structure):
        """
        Forward pass for training.
        
        Args:
            tree_tokens: Tree node tokens
            fragment_tokens: Fragment node features
            tree_structure: Tree adjacency information
            
        Returns:
            recon_loss, kl_loss
        """
        # Encode
        mu, logvar = self.encode(tree_structure)
        
        # Sample latent
        z = self.reparameterize(mu, logvar)
        
        # Decode with teacher forcing
        recon_loss = self.decoder(z, tree_structure, mode='train')
        
        # KL loss
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        kl_loss = kl_loss / mu.size(0)  # Normalize by batch
        
        return recon_loss, kl_loss
    
    def generate(self, num_samples: int, temperature: float = 1.0, device='cpu'):
        """Generate molecules from prior with temperature-controlled diversity"""
        self.eval()
        with torch.no_grad():
            z = torch.randn(num_samples, self.config.latent_dim).to(device)
            outputs = self.decoder(z, mode='sample', temperature=temperature)
        return outputs


# Import common utilities
import torch.nn.functional as F


# Collate function for DataLoader
def collate_fn(batch):
    """Collate function for batching"""
    if len(batch) == 0:
        return None
    
    tree_tokens = []
    fragment_tokens = []
    tree_structures = []
    
    for item in batch:
        if item is None:
            continue
        tree_tokens.append(item.get('tree_tokens', []))
        fragment_tokens.append(item.get('fragment_tokens', []))
        tree_structures.append(item.get('tree_structure', {}))
    
    # Pad sequences
    max_tree_len = max(len(t) for t in tree_tokens) if tree_tokens else 1
    max_frag_len = max(len(f) for f in fragment_tokens) if fragment_tokens else 1
    
    padded_trees = []
    for t in tree_tokens:
        padded = t + [0] * (max_tree_len - len(t))
        padded_trees.append(padded)
    
    padded_frags = []
    for f in fragment_tokens:
        padded = f + [0] * (max_frag_len - len(f))
        padded_frags.append(padded)
    
    return {
        'tree_tokens': torch.tensor(padded_trees, dtype=torch.long),
        'fragment_tokens': torch.tensor(padded_frags, dtype=torch.long),
        'tree_structure': tree_structures
    }
