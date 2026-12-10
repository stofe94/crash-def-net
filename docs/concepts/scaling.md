# Scaling

The data layout targets crash data far beyond `deforming_plate`, such as large crash runs
and design studies with many runs, in a `dataset.db` of up to a few hundred GB without
extreme RAM. What a stage needs depends on one run or one sample, not on the size of the
dataset. More runs cost disk and training time, not memory; the training time divides
over several GPUs ([several GPUs](../guides/training.md#several-gpus)).

## Export

Runs are read, written and folded into the statistics in blocks of frames, so a run need
not fit into memory, and a content fingerprint identifies the dataset without hashing the
whole file. The options for large exports:
[export a dataset](../guides/export.md#large-and-interrupted-exports).

## Loading during training

[`TrajectoryDataset`](https://github.com/stofe94/crash-def-net/blob/main/dataset_preprocessor/dataset.py)
builds one graph per time step when a sample is requested.

- **In memory (default).** The frames and the static graph data of a split are loaded
  into RAM once (~8 MB per trajectory of `deforming_plate` at 400 frames). DataLoader
  workers (`num_dataloader_workers`) share them through `/dev/shm`; with `deforming_plate`
  each worker costs only ~0.3 GB.
- **Lazy (`[data] lazy = true`).** The frames stay in the database. Each process opens
  its own read-only connection and reads only the 2–3 frames of a sample (optionally
  cached with `cache_frames`). The static graph data of a trajectory (mesh edges, world
  edge selection, rest positions) are built when it is first needed and kept up to
  `static_cache_mb` (default 1024) per process, least recently used first out. The speed
  is the same, and memory does not depend on the dataset size. Use this for splits that
  do not fit into RAM or `/dev/shm`.

Trajectories on the same mesh share its mesh edges and, while these keep their lengths,
its world edge selection in memory. With position noise the training batches get their
world edges rebuilt on the training device; the rollout rebuilds them on its own device.

With `self_contact_aware` the samples carry only a reference to their trajectory instead
of the list of node pairs connected through the material, which would otherwise be the
largest part of a sample. Training and rollout compute that list once per rest geometry,
on their device, and keep it there and on the host, within `static_cache_mb` on the
device; the DataLoader workers neither compute nor send it, and the world edges of every
split are built on the device.

## Memory of one sample

Micro-batches (`[training] micro_batch_size`) split a batch into several forward passes
with the same optimizer step, so only one micro-batch is in memory
([training](training.md)); rollout training over several steps recomputes the activations of
all but the last step and stays near the memory of one step
([rollout training](training.md#rollout-training)). Beyond that, the limit for large meshes is the GPU memory of
one sample: training keeps the activations of every message passing step, and their size
grows with the number of nodes and edges. Four things reduce it:

- **Edge MLPs:** the first layer of an edge MLP takes the sender and receiver terms once
  per node and gathers them for the edges, instead of concatenating the node latents of
  every edge; the result and the weights are the same, and the memory of a rollout step
  roughly halves.
- **Activation checkpointing** (`[training] activation_checkpointing`, a machine setting):
  every encoder, message passing and transformer block and the decoder keep only their
  inputs and recompute their activations in the backward pass, with the same result, for
  about one more forward pass.
- **bfloat16** (`[training] mixed_precision = "bf16"`): the training passes run in
  bfloat16, which roughly halves most activations; the numerics change, so a run in it is
  compared with one in float32. Validation and rollouts stay in float32. The GPU has to
  support it (NVIDIA from Ampere on); the training checks this before it starts and otherwise
  runs in float32 with activation checkpointing, with a warning.
- **Subgraphs** (`[training] subgraph_nodes`, a machine setting): a graph with more nodes
  runs patch by patch, with the same predictions and gradients
  ([subgraphs](#subgraphs)).

The contact edges matter here. With `world_edges = "all"` the number of world edges grows
with the mesh density, since near neighbours inside a body are linked as well (up to
250,000 edges and ~13.5 GiB of activations for one graph of the `deforming_plate`
protocol dataset with MeshGraphNets in paper size). `self_contact_aware` keeps only contact between bodies and
self-contact ([world edge variants](graphs.md#world-edge-variants-model-world_edges)).

### Subgraphs

With `subgraph_nodes` set, a graph with more nodes is cut into patches of at most that many
nodes, by recursive bisection of its rest geometry. Each patch runs as a subgraph with its
halo: every node within as many hops along mesh and contact edges as the model has message
passing steps, the nodes the predictions of the patch depend on. So the patch nodes get the
predictions they would get on the whole graph. The forward pass keeps no activations; the
backward pass recomputes every subgraph, and the gradients of the patches add up to those
of the whole graph. The contact edges are searched on the whole graph before the cut, so
contact across a patch border stays.

- **Memory:** the inputs of the whole graph and the activations of one subgraph.
- **Time:** about one more forward pass, plus the halos. MGN-T runs its transformer stage
  on all nodes at once between its two message passing stages and takes about twice the
  time of a step on the whole graph.
- **Patch size:** the halos grow with the message passing steps (MeshGraphNets in paper
  size: 15 hops, MGN-T: 2 + 2), so patches as large as the memory allows keep them a small
  share. A batch runs graph by graph; `micro_batch_size` still splits batches.
- **Validation and rollout** run the same way; `predict/rollout.py --subgraph-nodes` sets
  another value for the machine of the rollout ([roll out a model](../guides/rollout.md)).
- **Not with run parameters:** their global block averages over the whole graph in every
  block ([global block](models.md#global-block-run-parameters)).

## Outlook: full-vehicle meshes

The goal is to scale to full-vehicle meshes as soon as the data require it
([roadmap](../about/roadmap.md)).
