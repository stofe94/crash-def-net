"""
partition.py — Predictions and gradients of graphs too large for one GPU, in subgraphs.

``subgraph_nodes`` (a machine setting, set on the model by the trainer and the rollout like
``activation_checkpointing``, not stored) splits every graph with more nodes into patches of
at most that many nodes, by recursive coordinate bisection of the rest positions
(``graph_features.partition_nodes``), and runs every patch as a subgraph with its halo:
the nodes within the hops that the predictions of the patch depend on, along mesh and world
edges (``graph_features.halo_subgraph``). After L message passing steps the latent of a
node depends on exactly the nodes within L hops, so the predictions of the patch nodes
equal those on the whole graph; every node takes its prediction from its own patch. The
contact edges are those of the whole graph, searched before the cut.

Gradients: the forward pass keeps no activations; the backward pass recomputes every
subgraph and propagates the gradient of the loss with respect to the predictions of its
patch nodes, as activation checkpointing does for the whole model. The gradients of all
patches sum to those of the whole graph, for the weights and for the inputs (rollout
training feeds the predictions forward). Memory: the inputs of the whole graph and the
activations of one subgraph; cost: one more forward pass and the halos.

A model takes part with one of two layouts:

- local: ``message_passing_hops`` and ``forward_whole(data)``, the prediction on the whole
  graph (MeshGraphNets);
- local, global, local: ``head_hops``, ``tail_hops``, ``head(data)`` (encoders and the first
  message passing stage; returns a state whose ``nodes`` are the node latents),
  ``global_update(nodes, data)`` (an update of every node latent from all of them, cheap
  per node) and ``tail(state, update)`` (the second stage and the decoder) (MGN-T). The
  heads run per patch, the global stage on all nodes at once, the tails per patch with the
  head recomputed on a halo of both stages. The backward pass takes three rounds: the tails
  (gradients of the weights and of the global update), the global stage (of the weights and
  of the head latents) and the heads. The random numbers of the global stage (Gumbel noise)
  are replayed.

The global block of run parameters averages over the whole graph in every block: such a
model needs the whole graph.
"""

from contextlib import contextmanager
from typing import List, Optional, Sequence

import torch
import torch.nn as nn
from torch_geometric.data import Data

from dataset_preprocessor.graph_features import (
    Subgraph,
    graph_sizes,
    halo_subgraph,
    partition_nodes,
)


def set_subgraph_nodes(model: nn.Module, max_nodes: Optional[int]) -> int:
    """Set ``subgraph_nodes`` on every model in ``model`` that supports it (also behind a
    wrapper such as ``ResidualTargetModel``); None or 0: whole graphs. Returns how many
    support it."""
    if max_nodes is not None and max_nodes < 0:
        raise ValueError(f"subgraph_nodes must be >= 0, got {max_nodes}")
    supporting = [module for module in model.modules() if hasattr(module, "subgraph_nodes")]
    for module in supporting:
        if max_nodes and getattr(module, "use_globals", False):
            raise ValueError("subgraph_nodes: a model with run parameters (global block) "
                             "averages over the whole graph and needs it whole")
        module.subgraph_nodes = max_nodes or None
    return len(supporting)


def in_subgraphs(model: nn.Module, data) -> bool:
    """Whether ``model`` runs ``data`` in subgraphs: more nodes than its ``subgraph_nodes``."""
    limit = getattr(model, "subgraph_nodes", None)
    return bool(limit) and data.x.shape[0] > limit


def predict_in_subgraphs(model: nn.Module, data) -> torch.Tensor:
    """The prediction of ``model`` on ``data``, patch by patch; with gradients through the
    recomputing backward pass."""
    plan = _Plan(model, data)
    params = [p for p in model.parameters() if p.requires_grad]
    tracked = torch.is_grad_enabled() and (
        params or any(t is not None and t.requires_grad for t in plan.inputs))
    if not tracked:
        with torch.no_grad():
            return plan.predict()
    plan.params = params
    return _Subgraphs.apply(plan, *plan.inputs, *params)


class _Plan:
    """The patches of one graph (or batch) with their subgraphs, and the tensors of the
    whole graph that the model reads, as they were at the forward pass."""

    def __init__(self, model: nn.Module, data):
        self.model = model
        self.staged = hasattr(model, "global_update")
        world = getattr(model, "use_world_edges", True) and \
            getattr(data, "world_edge_index", None) is not None
        self.inputs = [data.x, data.edge_attr, data.world_edge_attr if world else None]
        self.edge_index = [data.edge_index] + ([data.world_edge_index] if world else [])
        self.mesh_pos = getattr(data, "mesh_pos", None)
        self.batch = getattr(data, "batch", None)
        self.params: List[torch.Tensor] = []
        num_nodes = data.x.shape[0]
        sizes = [num_nodes] if self.batch is None else graph_sizes(self.batch)
        pos = self.mesh_pos if self.mesh_pos is not None else data.world_pos
        patches = partition_nodes(pos, sizes, model.subgraph_nodes)
        hops = model.head_hops + model.tail_hops if self.staged else model.message_passing_hops
        self.subgraphs = [halo_subgraph(patch, num_nodes, self.edge_index, hops)
                          for patch in patches]
        self.heads = ([halo_subgraph(patch, num_nodes, self.edge_index, model.head_hops)
                       for patch in patches] if self.staged else [])

    def view(self, sub: Subgraph, leaves: Optional[list] = None) -> Data:
        """The subgraph as model input; with ``leaves`` (a list to fill) its inputs are new
        leaves that take gradients where those of the whole graph do."""
        x, edge_attr, world_attr = self.inputs
        parts = [x[sub.nodes], edge_attr[sub.edges[0]],
                 None if world_attr is None else world_attr[sub.edges[1]]]
        if leaves is not None:
            parts = [None if part is None else part.detach().requires_grad_(whole.requires_grad)
                     for part, whole in zip(parts, self.inputs)]
            leaves.extend(parts)
        data = Data(x=parts[0], edge_index=sub.edge_index[0], edge_attr=parts[1])
        if world_attr is not None:
            data.world_edge_index, data.world_edge_attr = sub.edge_index[1], parts[2]
        if self.mesh_pos is not None:
            data.mesh_pos = self.mesh_pos[sub.nodes]
        if self.batch is not None:
            data.batch = self.batch[sub.nodes]
        return data

    def whole(self) -> Data:
        """The node data of the whole graph, for the global stage."""
        data = Data(x=self.inputs[0])
        if self.mesh_pos is not None:
            data.mesh_pos = self.mesh_pos
        if self.batch is not None:
            data.batch = self.batch
        return data

    def predict(self, record: bool = False) -> torch.Tensor:
        """The predictions of every node from its own patch; with ``record`` the head latents,
        the global update and the random state of the global stage are kept for the
        backward pass."""
        model = self.model
        if not self.staged:
            return self._assemble(self.subgraphs, lambda sub: model.forward_whole(self.view(sub)))
        latents = self._assemble(self.heads, lambda sub: model.head(self.view(sub)).nodes)
        rng = _rng_state(latents.device)
        update = model.global_update(latents, self.whole())
        if record:
            self.latents, self.update, self.rng = latents, update, rng
        return self._assemble(self.subgraphs, lambda sub: model.tail(
            model.head(self.view(sub)), update[sub.nodes]))

    def _assemble(self, subgraphs: Sequence[Subgraph], run) -> torch.Tensor:
        out = None
        for sub in subgraphs:
            part = run(sub)
            if out is None:
                out = part.new_empty(self.inputs[0].shape[0], part.shape[1])
            out.index_copy_(0, sub.patch, part[sub.own])
        return out

    def gradients(self, grad: torch.Tensor) -> List[Optional[torch.Tensor]]:
        """Gradients of the inputs and the weights (in the order of ``_Subgraphs.apply``)
        from ``grad``, that of the predictions, by recomputing every subgraph."""
        params, model = self.params, self.model
        input_grads = [None if t is None or not t.requires_grad else torch.zeros_like(t)
                       for t in self.inputs]
        param_grads: List[Optional[torch.Tensor]] = [None] * len(params)

        def backprop(sub, outputs, output_grad, leaves, extra=()):
            """Backward through one recomputed part; returns the gradients of ``extra``."""
            given = [(k, leaf) for k, leaf in enumerate(leaves)
                     if leaf is not None and leaf.requires_grad]
            grads = torch.autograd.grad(outputs, [*params, *(leaf for _, leaf in given), *extra],
                                        output_grad, allow_unused=True)
            for k, g in enumerate(grads[:len(params)]):
                if g is not None:
                    param_grads[k] = g if param_grads[k] is None else param_grads[k] + g
            for (k, _), g in zip(given, grads[len(params):len(params) + len(given)]):
                if g is not None:
                    input_grads[k].index_add_(0, sub.nodes if k == 0 else sub.edges[k - 1], g)
            return grads[len(params) + len(given):]

        if not self.staged:
            for sub in self.subgraphs:
                leaves: list = []
                part = model.forward_whole(self.view(sub, leaves))
                backprop(sub, part[sub.own], grad[sub.patch], leaves)
            return input_grads + param_grads

        update_grad = torch.zeros_like(self.update)
        for sub in self.subgraphs:   # tails, with the head recomputed
            leaves = []
            update = self.update[sub.nodes].requires_grad_()
            part = model.tail(model.head(self.view(sub, leaves)), update)
            g, = backprop(sub, part[sub.own], grad[sub.patch], leaves, (update,))
            if g is not None:
                update_grad.index_add_(0, sub.nodes, g)
        latents = self.latents.detach().requires_grad_()
        with _replayed(self.rng):
            update = model.global_update(latents, self.whole())
        latent_grad, = backprop(None, update, update_grad, [], (latents,))
        if latent_grad is not None:
            for sub in self.heads:
                leaves = []
                nodes = model.head(self.view(sub, leaves)).nodes
                backprop(sub, nodes[sub.own], latent_grad[sub.patch], leaves)
        return input_grads + param_grads


class _Subgraphs(torch.autograd.Function):
    """The predictions of a ``_Plan`` without activations; the backward pass recomputes
    the subgraphs under the autocast state of the forward pass."""

    @staticmethod
    def forward(ctx, plan: _Plan, *tensors):
        kind = plan.inputs[0].device.type
        ctx.plan = plan
        ctx.autocast = dict(device_type=kind, dtype=torch.get_autocast_dtype(kind),
                            enabled=torch.is_autocast_enabled(kind))
        return plan.predict(record=True)

    @staticmethod
    def backward(ctx, grad):
        with torch.enable_grad(), torch.autocast(**ctx.autocast):
            return (None, *ctx.plan.gradients(grad))


def _rng_state(device: torch.device):
    cuda = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    return device, torch.get_rng_state(), cuda


@contextmanager
def _replayed(state):
    """Run with the random state ``state`` of the forward pass, then continue as before."""
    device, cpu, cuda = state
    with torch.random.fork_rng(devices=[device] if cuda is not None else []):
        torch.set_rng_state(cpu)
        if cuda is not None:
            torch.cuda.set_rng_state(cuda, device)
        yield
