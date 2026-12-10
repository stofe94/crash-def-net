# Tutorial: bumper beam design of experiments

A real crash case from start to finish: 135 OpenRadioss runs of a bumper beam that hits a rigid
pole, with geometry, impact velocity, shell thickness and pole position varied, from the
download of the raw data through the dataset and the training of MGN-T to the prediction of
runs the model has never seen, over the whole impact from the undeformed state. It reproduces
the [bumper beam DoE results](../results/bumper-beam-doe.md).

Needs the [installation](installation.md) with `lasso-python` and `pyvista`, and
`huggingface_hub` for the download (`pip install huggingface_hub`); about 46 GB of disk space,
about 12 GB of RAM for the training and a GPU. The GPU times on this page were measured on an
NVIDIA RTX A4000 (16 GB).

!!! warning "Early stage of development"
    The processing of OpenRadioss runs is at an early stage of development; it is verified on
    this example
    ([verification status](../concepts/graphs.md#general-meshes-and-run-parameters)).

!!! note "The data"
    [OpenRadioss-BumperBeam-DoE135](https://huggingface.co/datasets/stofe94/OpenRadioss-BumperBeam-DoE135)
    on Hugging Face: the bumper beam example of OpenRadioss, computed over the design of
    experiments of the OpenRadioss recipe in NVIDIA PhysicsNeMo. The decks of the runs carry
    the notice "Copyright Altair Engineering, CC BY-NC 4.0". CrashDefNet does not ship the
    data; the first step downloads them from their source.

## 1. Raw data

```bash
hf download stofe94/OpenRadioss-BumperBeam-DoE135 --repo-type dataset \
    --local-dir datasets/OpenRadioss-BumperBeam-DoE135
python -c "import pathlib, shutil; [(shutil.unpack_archive(z, z.parent), z.unlink()) for z in pathlib.Path('datasets/OpenRadioss-BumperBeam-DoE135/RAW_DATA').glob('*/run*.zip')]"
```

135 runs, one zip each (6.9 GB to download, 17 GB unpacked; the second command unpacks and
deletes the zips): a bumper beam with two crash boxes, mounted on a rigid body of 500 kg, hits
a rigid pole. Over a full factorial design, the geometry is scaled in five ways, the impact
velocity is 3, 5 or 7 m/s, the thickness of all shells is scaled by 0.7, 1.0 or 1.3, and the
pole stands at one of three positions across the beam; each run holds 51 states at 2 ms and
13,832 nodes:

```
datasets/OpenRadioss-BumperBeam-DoE135/RAW_DATA/
  TRAIN/run1/d3plot, d3plot01 ...                     deformation and results
  TRAIN/run1/Bumper_Beam_AP_meshed_0000.rad           starter deck
  TRAIN/run1/run1.json                                the factors of the run
  ...                                                 108 runs
  VAL/  ...                                           13 runs
  TEST/ ...                                           14 runs
  split.json, summary.csv                             the split and the factors of every run
```

The d3plot files are converted from the OpenRadioss animation files and hold the mesh, the node
coordinates of every state and the element stress. The model definition comes from the starter
deck next to them: shell thickness, materials, rigid bodies, the pole as an analytic cylinder,
ties ([OpenRadioss runs](../guides/openradioss.md#the-starter-deck)). The three folders are the
split of the dataset ([what the test measures](../results/bumper-beam-doe.md#data)).

## 2. Mesh the pole

```bash
python utils/remesh_pole.py --raw-dir datasets/OpenRadioss-BumperBeam-DoE135/RAW_DATA \
    --sources TRAIN VAL TEST --half-height 300 --contact-radius 20 \
    --out-dir datasets/OpenRadioss-BumperBeam-DoE135_remeshed/RAW_DATA
```

The solver computes the impact against the analytic cylinder of the deck, which the d3plot
does not hold as geometry. So that the pole acts on the structure through
[contact edges](../concepts/graphs.md#world-edge-variants-model-world_edges), as every other
contact, the script adds a meshed cylinder surface at the position of each run, as a new part
named after the wall (`RWALL`): 10 mm edge length like the structure, 4,880 nodes, 300 mm to
both sides along its axis. That reaches beyond the structure in every run, which extends up to
173.5 mm with the geometry scaled by 2 in height, plus the contact radius of 20 mm, which the
script checks against the reach of the pole. It writes a second raw
dataset (~5 min, 23 GB), reads every run back and compares it with the original: all other
nodes and results stay identical ([options](../reference/cli.md#remesh_pole)).

## 3. Dataset

The export config
[`examples/bumper_beam_doe/export.toml`](https://github.com/stofe94/crash-def-net/blob/main/examples/bumper_beam_doe/export.toml)
defines the dataset. The names of the parts of a run:

```bash
python -m dataset_preprocessor.export --config examples/bumper_beam_doe/export.toml --list-parts
```

`[components]` gives each part its role; a part that is not listed is left out:

| Parts | Role | |
|---|---|---|
| `crash_box_*`, `BumperBeam_*`, `CONNECTION_SPOTWELD*` | `deformable` | the structure, with its spot welds |
| `Body_in_White` | `free_rigid` | the rigid body behind the crash boxes: the model predicts its motion, the rollout keeps it rigid ([free rigid parts](../concepts/graphs.md#free-rigid-parts)) |
| `RWALL` | `actuator` | the meshed pole of step 2, standing still |

The other settings:

- **Splits:** the three folders of the dataset, 108 runs for training, 13 for validation and
  14 for the test.
- **States:** all 51, from 0 to 100 ms, with the previous velocity and result fields as inputs
  (`history = 1`); at the first state the previous velocity comes from the initial velocity of
  the deck (`/INIVEL`).
- **Units:** mm and GPa, as in the decks.
- **Result fields:** besides the von Mises stress the effective plastic strain and the
  membrane mean stress and bending stress of the shells
  ([LS-DYNA runs](../guides/ls-dyna.md#the-d3plot-reader)).
- **Contact:** a radius of 20 mm, as a node approaches the pole by at most 14 mm per state;
  every contact edge also carries the distance from the shell surface of the sender and the
  clearance between the shell surfaces (`gap`). Next to the contact edges to the meshed pole,
  the cylinder of the deck gives every node its distance to the pole as a node feature
  (`use_deck_walls`).
- **Static features:** shell thickness and yield stress from the starter deck at the nodes,
  and the same of the elements next to every mesh edge (`edges`).

```bash
python -m dataset_preprocessor.export --config examples/bumper_beam_doe/export.toml
```

The export (~14 min, 3.9 GB) writes `data/bumper_beam_doe/` with 18,712 nodes per run, 4,880
of them the pole. Nodes without a shell, the ends of the spot welds and the main node of the
rigid body, have no thickness or yield stress, and the pole has no result fields: such a value
is [missing, not 0](../concepts/graphs.md#general-meshes-and-run-parameters), and a missing
result counts in neither loss nor metrics.

## 4. Train

```bash
python train/train.py --config examples/bumper_beam_doe/train.toml
```

[`examples/bumper_beam_doe/train.toml`](https://github.com/stofe94/crash-def-net/blob/main/examples/bumper_beam_doe/train.toml)
trains MGN-T in the size of its paper (0.51 M parameters) for 25 epochs at batch 2, in about
7 h 20 min with 5.2 GiB of GPU memory; the export is held in memory. Its settings for this case:

- **From the undeformed state:** the training uses every state from 0 ms, as the rollout
  starts there.
- **The change, not the state** (`residual_target`): the beam moves mainly by inertia, so the
  model predicts how velocity and result fields change from one state to the next.
- **Contact edges** (`self_contact_aware`): between the structure and the pole and where the
  structure folds onto itself, rebuilt from the predicted geometry at every step; the
  transformer of MGN-T works on the structure only (`transformer_nodes = "structure"`).
- **Noise in the units of the data:** 0.05 mm on the positions and 0.005 GPa on the stress.
- **Loss terms on the structure:** besides the targets, the length change of the mesh edges
  in a step and the velocity of the rigid body, each against the simulation
  ([loss](../concepts/training.md#loss-and-optimizer-step)).
- **Scheduled sampling over 3 steps:** a growing share of the samples takes its inputs from the
  model's own rollout over the 3 states before instead of from the simulation, none at the
  start, 70 % after 12 of the 25 epochs ([training](../concepts/training.md#one-step-training)).
- **Model selection:** after every epoch the model rolls out the 13 validation runs over the
  whole impact; the lowest position error over the rollout and at its last step gives
  `best_model.pt`. The training runs all 25 epochs
  ([model selection](../concepts/training.md#model-selection-and-early-stopping)).

## 5. Predict and evaluate

```bash
python predict/rollout.py --config examples/bumper_beam_doe/rollout.toml
```

[`examples/bumper_beam_doe/rollout.toml`](https://github.com/stofe94/crash-def-net/blob/main/examples/bumper_beam_doe/rollout.toml)
predicts the 14 test runs from the undeformed state over 50 steps to 100 ms, each step from its
own previous prediction. In the same call it evaluates the run and renders the test run at the
median of the position error (a few minutes):

- `rollouts/<time>_bumper_beam_doe_mgn_t_best_model_ep<epoch>_test/`: the metrics per run and a
  `.vtu` per state, from the initial one, with prediction, ground truth, error and the pole,
  for ParaView
- `evaluations/<time>_bumper_beam_doe_mgn_t_evaluation/evaluation.md`: training, single step
  and rollout, with figures ([evaluate a run](../guides/evaluation.md#evaluate-a-run))
- `evaluations/<time>_animation/`: the animation

The [results](../results/bumper-beam-doe.md) show what this run gives. A new training comes
close to them, not to the last digit, as training on a GPU is not bit for bit reproducible.

## Next steps

- [OpenRadioss runs](../guides/openradioss.md) and
  [export config](../guides/export.md#define-the-dataset-in-a-config-file): own runs.
- [Choose the features](../guides/training.md#choose-the-features): train on a part of the
  features of an export.
