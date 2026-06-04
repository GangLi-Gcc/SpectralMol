"""
Tree Decoder for FBT-VAE
从latent vector生成完整的树结构
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import deque
from typing import Dict, List, Tuple


class TreeDecoder(nn.Module):
    """
    Tree Decoder: latent vector -> tree structure
    
    自顶向下递归生成树结构:
    1. 从latent初始化根节点
    2. 对每个节点，预测其标签和子节点数量
    3. 递归生成子节点直到达到最大深度或叶节点
    """
    
    def __init__(self, vocab_size: int, latent_dim: int = 56, 
                 hidden_dim: int = 450, max_depth: int = 10, 
                 max_nodes: int = 20):
        super().__init__()
        self.vocab_size = vocab_size
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.max_depth = max_depth
        self.max_nodes = max_nodes
        
        # 从latent初始化隐藏状态
        self.latent_to_hidden = nn.Linear(latent_dim, hidden_dim)
        
        # 节点标签预测
        self.node_predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, vocab_size)
        )
        
        # 子节点数量预测 (0-3)
        self.child_predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 4)  # 0, 1, 2, 3个子节点
        )
        
        # 状态更新 (GRUCell)
        self.state_update = nn.GRUCell(latent_dim, hidden_dim)
        
    def forward(self, z, target_tree=None, mode='sample', temperature: float = 1.0):
        """
        前向传播

        Args:
            z: (batch_size, latent_dim) latent vectors
            target_tree: 目标树结构 (用于teacher forcing训练)
            mode: 'sample' 或 'train'
            temperature: 生成多样性控制 (only used in sample mode)

        Returns:
            如果mode='sample': 生成的树结构列表
            如果mode='train': 重建损失
        """
        if mode == 'train' and target_tree is not None:
            return self._forward_train(z, target_tree)
        else:
            return self._forward_sample(z, temperature=temperature)
    
    def _forward_sample(self, z, temperature: float = 1.0):
        """
        采样生成树结构

        Args:
            z: (batch_size, latent_dim)
            temperature: sampling temperature for diversity

        Returns:
            list of dict: [{'nodes': [...], 'edges': [...], 'node_labels': [...]}, ...]
        """
        batch_size = z.size(0)

        results = []
        for i in range(batch_size):
            tree = self._decode_single(z[i:i+1], temperature=temperature)
            results.append(tree)

        return results
    
    def _decode_single(self, z, temperature: float = 1.0, n_special: int = 4):
        """
        解码单个样本

        Args:
            z: (1, latent_dim)
            temperature: sampling temperature (>1 = more diverse, 1 = standard, 0 = argmax)
            n_special: number of special tokens at vocab head (<PAD>,<SOS>,<EOS>,<UNK>)

        Returns:
            dict: {
                'nodes': [0, 1, 2, ...],
                'edges': [(0,1), (1,2), ...],
                'node_labels': [4, 5, 6, ...]
            }
        """
        device = z.device

        # 初始化根节点
        hidden = self.latent_to_hidden(z)  # (1, hidden_dim)

        # BFS生成
        nodes = []
        edges = []
        node_labels = []

        queue = deque([(0, hidden, None, 0)])  # (node_id, hidden, parent_id, depth)
        next_id = 1

        while queue and len(nodes) < self.max_nodes:
            node_id, h, parent_id, depth = queue.popleft()

            # 预测节点标签，mask掉特殊token
            logits = self.node_predictor(h).squeeze(0)  # (vocab_size,)
            logits[:n_special] = float('-inf')  # 不允许预测特殊token

            if temperature <= 0:
                label = logits.argmax().item()
            else:
                probs = torch.softmax(logits / temperature, dim=-1)
                label = torch.multinomial(probs, 1).item()

            nodes.append(node_id)
            node_labels.append(label)
            if parent_id is not None:
                edges.append((parent_id, node_id))

            # 如果未达到最大深度，预测子节点
            if depth < self.max_depth:
                child_logits = self.child_predictor(h)
                if temperature <= 0:
                    num_children = child_logits.argmax(dim=-1).item()
                else:
                    child_probs = torch.softmax(child_logits / max(temperature, 0.5), dim=-1)
                    num_children = torch.multinomial(child_probs.squeeze(0), 1).item()

                # 生成子节点
                for _ in range(num_children):
                    if next_id < self.max_nodes:
                        # 更新隐藏状态
                        h_new = self.state_update(z.squeeze(0), h.squeeze(0)).unsqueeze(0)
                        queue.append((next_id, h_new, node_id, depth + 1))
                        next_id += 1

        return {
            'nodes': nodes,
            'edges': edges,
            'node_labels': node_labels
        }
    
    def _forward_train(self, z, target_trees):
        """
        训练模式 (teacher forcing)
        
        Args:
            z: (batch_size, latent_dim)
            target_trees: list of dict, each with 'node_labels': [...]
        
        Returns:
            loss: 重建损失
        """
        batch_size = z.size(0)
        device = z.device
        
        # 初始化
        hidden = self.latent_to_hidden(z)  # (batch, hidden_dim)
        
        # 收集所有样本的损失
        total_loss = 0
        valid_samples = 0
        
        # 逐个样本处理
        for i in range(batch_size):
            tree = target_trees[i] if i < len(target_trees) else None
            if tree is None:
                continue
            
            target_labels = tree.get('node_labels', []) if isinstance(tree, dict) else []
            if len(target_labels) == 0:
                continue
            
            # 获取当前样本的hidden状态
            h = hidden[i:i+1]  # (1, hidden_dim)
            z_i = z[i:i+1]     # (1, latent_dim)
            
            # 对每个目标节点计算预测损失
            sample_losses = []
            for j, label in enumerate(target_labels[:self.max_nodes]):
                if j > 0:
                    # 更新隐藏状态
                    h = self.state_update(z_i.squeeze(0), h.squeeze(0)).unsqueeze(0)
                
                # 预测节点标签
                logits = self.node_predictor(h)
                target = torch.tensor([label], device=device)
                loss = F.cross_entropy(logits, target)
                sample_losses.append(loss)
            
            if len(sample_losses) > 0:
                total_loss += torch.stack(sample_losses).mean()
                valid_samples += 1
        
        if valid_samples == 0:
            return torch.tensor(0.0, device=device, requires_grad=True)
        
        return total_loss / valid_samples


class TreeToSMILES:
    """
    将树结构组装为SMILES字符串
    """
    
    def __init__(self, vocab):
        """
        Args:
            vocab: dict {smiles: idx} 或反向词汇表
        """
        self.vocab = vocab
        # 创建反向映射 idx -> smiles
        if all(isinstance(v, int) for v in vocab.values()):
            # vocab是 {smiles: idx}
            self.idx_to_smiles = {v: k for k, v in vocab.items()}
        else:
            # vocab已经是反向的
            self.idx_to_smiles = vocab
    
    def assemble(self, tree_structure):
        """
        将树结构组装为SMILES。
        使用 fiedler_decomp_v2.assemble_fragments() 通过 [n*] attachment points
        正确连接片段，而不是用 '.' 拼接产生混合物SMILES。
        """
        try:
            from fiedler_decomp_v2 import assemble_fragments
            from rdkit import Chem

            nodes  = tree_structure.get('nodes', [])
            labels = tree_structure.get('node_labels', [])

            if not nodes or not labels:
                return None

            SPECIAL = {'<PAD>', '<SOS>', '<EOS>', '<UNK>'}
            fragment_smiles = []
            for label in labels:
                smi = self.idx_to_smiles.get(label, '')
                if not smi or smi in SPECIAL:
                    continue
                fragment_smiles.append(smi)

            if not fragment_smiles:
                return None

            # v2: 用带attachment point的装配器
            result = assemble_fragments(fragment_smiles)
            if result is not None:
                mol = Chem.MolFromSmiles(result)
                if mol and len(Chem.GetMolFrags(mol)) == 1:
                    return Chem.MolToSmiles(mol, canonical=True)

            # Fallback: 返回最大片段（单片段情况）
            best, best_n = None, 0
            for smi in fragment_smiles:
                mol = Chem.MolFromSmiles(smi)
                if mol:
                    # Strip dummies for fallback
                    n_real = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() != 0)
                    if n_real > best_n:
                        best_n = n_real
                        best = smi
            return best

        except Exception:
            return None


# 测试代码
if __name__ == '__main__':
    print("Testing TreeDecoder...")
    
    # 创建测试词汇表
    vocab = {
        '<PAD>': 0,
        '<SOS>': 1,
        '<EOS>': 2,
        '<UNK>': 3,
        'C': 4,
        'CC': 5,
        'CCC': 6,
        'c1ccccc1': 7,
        'O': 8,
        'N': 9
    }
    vocab_size = len(vocab)
    
    # 创建模型
    decoder = TreeDecoder(vocab_size=vocab_size, latent_dim=56, hidden_dim=128)
    print(f"✓ TreeDecoder created with vocab_size={vocab_size}")
    
    # 测试解码
    z = torch.randn(2, 56)  # batch_size=2
    trees = decoder(z)
    print(f"✓ Generated {len(trees)} trees")
    
    for i, tree in enumerate(trees):
        print(f"\nTree {i}:")
        print(f"  Nodes: {tree['nodes']}")
        print(f"  Edges: {tree['edges']}")
        print(f"  Labels: {tree['node_labels']}")
    
    # 测试组装器
    assembler = TreeToSMILES(vocab)
    for i, tree in enumerate(trees):
        smiles = assembler.assemble(tree)
        print(f"  Assembled SMILES: {smiles}")
    
    print("\n✓ All tests passed!")
