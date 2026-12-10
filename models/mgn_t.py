#!/usr/bin/env python3
"""
mgn_t.py — MeshGraphNet-Transformer (MGN-T), Iparraguirre et al., arXiv:2601.23177v4.

Independent implementation based on the paper; not affiliated with or endorsed
by the authors.

Instead of a deep stack of message passing steps (MeshGraphNets: 15) MGN-T uses a
Transformer as the global processor (paper Sec. 3.2):

    Encoder (3 MLPs)
      -> pre-processing MPNN   2 message passing steps (local, uses edges)
      -> Transformer           2 blocks with physics attention (global, over the
                               simulated structure only)
      -> refinement MPNN       2 message passing steps (local, uses edges)
    -> Decoder

The transformer and its positional encoding see only the nodes of the simulated
structure (paper Sec. 3.1-3.3, 5.1): obstacles such as the actuator act through the
contact edges of the pre-processor and take no tokens. ``transformer_nodes = "all"``
restores the behaviour up to v0.2.0, where every node took part.

Physics attention (Transolver, arXiv:2402.02366, with the eidetic states of
Transolver++, arXiv:2502.02414) maps the N nodes onto P << N physical tokens,
attends over the tokens (O(P²) instead of O(N²)) and scatters the result back:

    tau  = tau_0 + Linear(x)                            learned temperature
    w    = Softmax((Linear(x) - log(-log(eps))) / tau)   slice weights (N, P)
    z_j  = sum_i w_ij x_i / sum_i w_ij                   slicing
    z'   = Softmax(Q K^T / sqrt(c)) V                    attention over tokens
    x'_i = sum_j w_ij z'_j                               de-slicing

Paper settings for deforming_plate (Sec. 5.1, Table 2): 2 + 2 message passing
steps, 2 transformer blocks, 4 heads, P = 16 tokens, ~0.5 M parameters; tau_0 = 1.0
(Sec. 3.3). The defaults here (P = 128, widths 64-32-64) come from Table 2 of v3,
which belongs to its Pi-beam example. Every MLP has 2 hidden layers, LeakyReLU and
LayerNorm (Sec. 3.2).

Assumptions where the paper leaves a gap (chosen here, flagged in the code):

1. De-slicing ("projects P back onto N" in the paper): with the same slice
   weights as slicing, as in Transolver.
2. Gumbel noise -log(-log(eps)) with eps ~ U(0, 1), the standard form of the
   Gumbel trick, and only while training (the paper states eps ~ N(0, 1)).
3. tau kept positive with softplus, otherwise the temperature could reach zero.
   The paper writes tau = tau_0 + Linear(x) with tau_0 = 1.0; with softplus the
   initial tau is ``tau_init`` + ln 2 (about 1.19 for the default 0.5).
4. Positional encoding: 3 axes x sin/cos x ``pe_frequencies`` frequencies
   (2^0 .. 2^(F-1)), normalized per graph to [0, 1]. The paper only cites
   Vaswani et al. and gives no dimension.
5. Widths "64-32-64" (v3 only) read as MPNN 64, Transformer 32, refinement 64.
6. Residual connection around the transformer stage, pre-norm blocks (standard,
   not described in the paper).
7. Decoder without LayerNorm (as in MeshGraphNets); normalizing the output would
   destroy the magnitude of the prediction.
8. A batch may mix samples of different trajectories — slicing and attention run
   per graph. The paper batches the snapshots of one trajectory.

Input as in ``models/meshgraphnets.py``, plus ``data.mesh_pos`` (undeformed node
positions) for the positional encoding. With run parameters (``global_in_dim > 0``,
not in the paper) both message passing stages are full GraphNet blocks with global
latents, as in ``models/meshgraphnets.py`` (Global block); the transformer stage
leaves the global latents as they are.
"""

from typing import List, NamedTuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from dataset_preprocessor.graph_features import graph_sizes, structure_node_mask
from models.meshgraphnets import (  # noqa: F401
    GraphNetBlock,
    count_parameters,
    graph_index,
    make_mlp,
    maybe_checkpointed,
    run_blocks,
)
from models.partition import in_subgraphs, predict_in_subgraphs

_ACTIVATION = nn.LeakyReLU   # paper: LeakyReLU in every MLP
# Nodes of the global stage: the simulated structure (paper) or every node (up to v0.2.0).
TRANSFORMER_NODES = ("structure", "all")


class SinusoidalPositionEncoding(nn.Module):
    """Stationary waves over the undeformed geometry (paper Sec. 3.1).

    One sine and one cosine per axis and frequency, i.e. ``6 * num_frequencies``
    features. Coordinates are normalized per graph to [0, 1], so the encoding
    does not depend on absolute positions or on the size of the component.
    """

    def __init__(self, num_frequencies: int = 8):
        super().__init__()
        self.num_frequencies = num_frequencies
        self.register_buffer("frequencies", 2.0 ** torch.arange(num_frequencies).float())

    @property
    def dim(self) -> int:
        return 6 * self.num_frequencies

    def forward(self, mesh_pos: torch.Tensor, sizes: List[int]) -> torch.Tensor:
        """``sizes``: nodes per graph, the graphs as consecutive blocks (PyG batch)."""
        normalized = []
        for pos in mesh_pos.split(sizes):
            low = pos.min(dim=0).values if pos.numel() else pos.new_zeros(3)
            span = ((pos.max(dim=0).values if pos.numel() else low) - low).clamp(min=1e-9)
            normalized.append((pos - low) / span)
        normalized = torch.cat(normalized)

        angles = 2 * torch.pi * normalized.unsqueeze(-1) * self.frequencies
        return torch.cat((angles.sin(), angles.cos()), dim=-1).flatten(1)


class PhysicsAttention(nn.Module):
    """Slice onto P tokens, attend over the tokens, scatter back (paper Sec. 3.3)."""

    def __init__(self, dim: int, num_heads: int, num_tokens: int, tau_init: float = 0.5):
        super().__init__()
        if dim % num_heads:
            raise ValueError(f"dim {dim} must be divisible by num_heads {num_heads}")
        self.num_tokens = num_tokens
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.tau_init = tau_init
        self.slice_projection = nn.Linear(dim, num_tokens)
        self.temperature_projection = nn.Linear(dim, 1)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.output_projection = nn.Linear(dim, dim)

    def slice_weights(self, x: torch.Tensor) -> torch.Tensor:
        """(N, P) assignment of nodes to tokens; each row sums to 1."""
        temperature = self.tau_init + F.softplus(self.temperature_projection(x))
        logits = self.slice_projection(x)
        if self.training:
            uniform = torch.rand_like(logits).clamp(min=1e-9, max=1 - 1e-9)
            logits = logits - torch.log(-torch.log(uniform))   # Gumbel noise
        return F.softmax(logits / temperature, dim=-1)

    def forward(self, x: torch.Tensor, sizes: List[int]) -> torch.Tensor:
        """``sizes``: nodes per graph; slices of consecutive nodes instead of masks,
        which would wait for the GPU once per graph."""
        weights = self.slice_weights(x)
        num_graphs = len(sizes)
        graph_weights = weights.split(sizes)

        # Slicing per graph: z_j = sum_i w_ij x_i / sum_i w_ij
        tokens = torch.stack([(w.t() @ nodes) / w.sum(dim=0).clamp(min=1e-9).unsqueeze(-1)
                              for w, nodes in zip(graph_weights, x.split(sizes))])

        # Attention over the P tokens of one graph
        qkv = self.qkv(tokens).view(num_graphs, self.num_tokens, 3, self.num_heads,
                                    self.head_dim)
        query, key, value = qkv.permute(2, 0, 3, 1, 4)
        attended = F.scaled_dot_product_attention(query, key, value)
        tokens = self.output_projection(
            attended.transpose(1, 2).reshape(num_graphs, self.num_tokens, -1))

        # De-slicing: x'_i = sum_j w_ij z'_j (the weights of a node sum to 1)
        return torch.cat([w @ tokens[graph] for graph, w in enumerate(graph_weights)])


class TransformerBlock(nn.Module):
    """Pre-norm block: physics attention + feed forward, both with a residual."""

    def __init__(self, dim: int, num_heads: int, num_tokens: int, ffn_ratio: int = 4,
                 tau_init: float = 0.5):
        super().__init__()
        self.attention_norm = nn.LayerNorm(dim)
        self.attention = PhysicsAttention(dim, num_heads, num_tokens, tau_init)
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_ratio * dim), _ACTIVATION(),
            nn.Linear(ffn_ratio * dim, dim))

    def forward(self, x: torch.Tensor, sizes: List[int]) -> torch.Tensor:
        x = x + self.attention(self.attention_norm(x), sizes)
        return x + self.ffn(self.ffn_norm(x))


class HeadState(NamedTuple):
    """Latents after the encoders and the pre-processing MPNN, which the refinement reads."""
    nodes: torch.Tensor
    edge_sets: list
    globals_: Optional[torch.Tensor]
    graph: torch.Tensor


class MgnTransformer(nn.Module):
    """Local message passing stages around a global transformer.

    ``forward`` returns the normalized node predictions (N, ``output_dim``),
    the same interface as ``MeshGraphNets``.
    """

    def __init__(
        self,
        node_in_dim: int,
        mesh_edge_in_dim: int,
        world_edge_in_dim: int,
        output_dim: int,
        latent_size: int = 64,          # paper: widths 64-32-64
        token_dim: int = 32,
        num_tokens: int = 128,
        num_heads: int = 4,
        num_transformer_blocks: int = 2,
        num_pre_mp_steps: int = 2,
        num_post_mp_steps: int = 2,
        num_mlp_layers: int = 2,
        pe_frequencies: int = 8,
        ffn_ratio: int = 4,
        tau_init: float = 0.5,
        aggregation: str = "sum",
        transformer_nodes: str = "structure",
        global_in_dim: int = 0,
    ):
        super().__init__()
        if transformer_nodes not in TRANSFORMER_NODES:
            raise ValueError(f"transformer_nodes must be one of {TRANSFORMER_NODES}, "
                             f"got {transformer_nodes!r}")
        self.transformer_nodes = transformer_nodes
        self.output_dim = output_dim
        self.world_edge_in_dim = world_edge_in_dim
        self.use_world_edges = world_edge_in_dim > 0
        self.use_globals = global_in_dim > 0
        num_edge_sets = 2 if self.use_world_edges else 1
        mlp = dict(num_layers=num_mlp_layers, activation=_ACTIVATION)

        self.node_encoder = make_mlp(node_in_dim, latent_size, latent_size, **mlp)
        self.mesh_edge_encoder = make_mlp(mesh_edge_in_dim, latent_size, latent_size, **mlp)
        self.world_edge_encoder = (
            make_mlp(world_edge_in_dim, latent_size, latent_size, **mlp)
            if self.use_world_edges else None)
        self.global_encoder = (make_mlp(global_in_dim, latent_size, latent_size, **mlp)
                               if self.use_globals else None)

        def mp_stack(num_steps, last):   # the model's last block only reads the globals
            return nn.ModuleList([
                GraphNetBlock(latent_size, num_mlp_layers, num_edge_sets, aggregation,
                              activation=_ACTIVATION, use_globals=self.use_globals,
                              update_globals=not (last and step == num_steps - 1))
                for step in range(num_steps)])

        self.pre_processor = mp_stack(num_pre_mp_steps, last=num_post_mp_steps == 0)
        self.refinement_processor = mp_stack(num_post_mp_steps, last=True)

        # Node latents + positional encoding -> transformer width (paper Sec. 3.2)
        self.position_encoding = SinusoidalPositionEncoding(pe_frequencies)
        self.to_token_dim = nn.Linear(latent_size + self.position_encoding.dim, token_dim)
        self.transformer = nn.ModuleList([
            TransformerBlock(token_dim, num_heads, num_tokens, ffn_ratio, tau_init)
            for _ in range(num_transformer_blocks)])
        self.from_token_dim = nn.Linear(token_dim, latent_size)

        self.decoder = make_mlp(latent_size, output_dim, latent_size, layer_norm=False, **mlp)
        # Set by the trainer, not in the state_dict: recompute the activations of every
        # encoder, block and the decoder in the backward pass (models/meshgraphnets.py).
        self.activation_checkpointing = False
        self.subgraph_nodes = None   # set by trainer and rollout (models/partition.py)

    @property
    def head_hops(self) -> int:
        """Hops of the pre-processing MPNN (models/partition.py)."""
        return len(self.pre_processor)

    @property
    def tail_hops(self) -> int:
        """Hops of the refinement MPNN (models/partition.py)."""
        return len(self.refinement_processor)

    def forward(self, data) -> torch.Tensor:
        if in_subgraphs(self, data):
            return predict_in_subgraphs(self, data)
        state = self.head(data)
        return self.tail(state, self.global_update(state.nodes, data))

    def head(self, data) -> HeadState:
        """Encoders and the pre-processing MPNN (local)."""
        ckpt = self.activation_checkpointing
        nodes = maybe_checkpointed(ckpt, self.node_encoder, data.x)
        edge_sets = [(maybe_checkpointed(ckpt, self.mesh_edge_encoder, data.edge_attr),
                      data.edge_index)]
        if self.use_world_edges:
            world_index = getattr(data, "world_edge_index", None)
            world_attr = getattr(data, "world_edge_attr", None)
            if world_index is None:   # sample without contact
                world_index = data.edge_index.new_zeros(2, 0)
                world_attr = data.edge_attr.new_zeros(0, self.world_edge_in_dim)
            edge_sets.append((maybe_checkpointed(ckpt, self.world_edge_encoder, world_attr),
                              world_index))
        graph = graph_index(data, nodes.shape[0])
        globals_ = self.global_encoder(data.u) if self.use_globals else None
        nodes, edge_sets, globals_ = run_blocks(self.pre_processor, nodes, edge_sets,
                                                globals_, graph, checkpointing=ckpt)
        return HeadState(nodes, edge_sets, globals_, graph)

    def global_update(self, nodes: torch.Tensor, data) -> torch.Tensor:
        """The transformer stage (global): the update of every node latent, 0 at the nodes
        it leaves out."""
        ckpt = self.activation_checkpointing
        latents, batch, mesh_pos = nodes, graph_index(data, nodes.shape[0]), \
            self._mesh_positions(data)
        if self.transformer_nodes == "structure":   # without the actuator (paper Sec. 3.3)
            index = structure_node_mask(data.x).nonzero().squeeze(1)
            latents, batch, mesh_pos = nodes[index], batch[index], mesh_pos[index]
        sizes = graph_sizes(batch)   # nodes per graph, read once
        tokens = self.to_token_dim(
            torch.cat((latents, self.position_encoding(mesh_pos, sizes)), dim=-1))
        for block in self.transformer:
            tokens = maybe_checkpointed(ckpt, block, tokens, sizes)
        update = self.from_token_dim(tokens)   # residual around the global stage
        # In the dtype of the node latents: under autocast a linear layer gives bfloat16,
        # while the latents after LayerNorm are float32 on CUDA (bfloat16 on the CPU)
        return update if self.transformer_nodes == "all" else \
            torch.zeros_like(nodes).index_add(0, index, update.to(nodes.dtype))

    def tail(self, state: HeadState, update: torch.Tensor) -> torch.Tensor:
        """The refinement MPNN (local) on the updated latents, and the decoder."""
        ckpt = self.activation_checkpointing
        nodes, _, _ = run_blocks(self.refinement_processor, state.nodes + update,
                                 state.edge_sets, state.globals_, state.graph,
                                 checkpointing=ckpt)
        return maybe_checkpointed(ckpt, self.decoder, nodes)

    @staticmethod
    def _mesh_positions(data) -> torch.Tensor:
        mesh_pos: Optional[torch.Tensor] = getattr(data, "mesh_pos", None)
        if mesh_pos is None:
            raise ValueError(
                "mgn_t needs data.mesh_pos (undeformed node positions) for the "
                "positional encoding — this dataset does not provide it")
        return mesh_pos
