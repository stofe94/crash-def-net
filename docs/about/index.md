# About CrashDefNet

## Background

CrashDefNet is developed by **Felix Stocker**, a mechanical engineer who came to data science
as a career changer over 4.5 years in CAE and crash simulation, one of them entirely focused
on research and development in deep learning for 3D geometries.
Today Felix works where CAE and data science meet and keeps training intensively in the field.

CrashDefNet began quite some time ago with a practical question: what does it take to change and
try out such a pipeline yourself? Research on learned crash simulation is still young, so what
counts is a framework in which changes can be made flexibly and quickly. Step by step, the
parts such a pipeline needs were collected and examined for their methods and feasibility, with
the aim of the simplest framework that serves this application. In mid-2026 the decision
followed to finalize and optimize it and to make it available to the community.

CrashDefNet builds on this experience as a **self-developed, independent tool:
complete in function, lean in code** ([what it does](../purpose.md#highlights)).

- **Fast integration.** A new architecture goes from its publication into a trained,
  evaluated model within one pipeline. MGN-T, published in 2026, is the first example.
- **Full control.** Every part, from data preparation to model and evaluation, can be
  changed as needed; the code base is compact and readable.
- **Focused on crash.** The application is crash deformation; CrashDefNet is not meant to
  become a general physics AI framework ([purpose](../purpose.md)).
- **Autoregressive and physical.** The model carries a whole load case on its own
  predictions, with contact found anew in the predicted geometry at every step; data
  structures and architectures are refined to model the physics of a crash in more detail,
  verified on a first real crash example ([purpose](../purpose.md)).

Where it goes next: [roadmap](roadmap.md).

## Preprint

F. Stocker. *CrashDefNet: Autoregressive Crash Prediction on Finite Element Meshes with
Contact and Material State in the Loop.* Preprint, 2026.
[doi:10.5281/zenodo.25070424](https://doi.org/10.5281/zenodo.25070424)
([PDF](https://zenodo.org/records/25070424/files/crashdefnet_whitepaper_zenodo.pdf)).
It describes the method, the results on the
[bumper beam design of experiments](../results/bumper-beam-doe.md) and how memory and time
scale with the size of the graph.

## Versioning

The version number stands for the completeness of the workflow: from 1.0.0 on, every stage
from the raw data to the evaluation is in place. What the predictions achieve shows on the
results pages ([bumper beam DoE](../results/bumper-beam-doe.md),
[bumper beam](../results/bumper-beam.md), [deforming plate](../results/deforming-plate.md)). The processing of LS-DYNA, OpenRadioss and VTK
data and the general data structures are at an early stage; OpenRadioss runs are verified
on a first real crash example
([verification status](../concepts/graphs.md#general-meshes-and-run-parameters)). The
version number follows [semantic versioning](https://semver.org/) as a guideline:
compatibility is aimed for, not guaranteed, and the [changelog](changelog.md) names what
changes.

## References

- T. Pfaff, M. Fortunato, A. Sanchez-Gonzalez, P. W. Battaglia. *Learning Mesh-Based
  Simulation with Graph Networks.* ICLR 2021. [arXiv:2010.03409](https://arxiv.org/abs/2010.03409)
  ([PDF](https://arxiv.org/pdf/2010.03409))
- M. M. Iparraguirre, I. Alfaro, D. González, E. Cueto. *MeshGraphNet-Transformer:
  Scalable Mesh-based Learned Simulation for Solid Mechanics.* 2026.
  [arXiv:2601.23177v4](https://arxiv.org/abs/2601.23177v4)
  ([PDF](https://arxiv.org/pdf/2601.23177))
- H. Wu, H. Luo, H. Wang, J. Wang, M. Long. *Transolver: A Fast Transformer Solver for
  PDEs on General Geometries.* ICML 2024. [arXiv:2402.02366](https://arxiv.org/abs/2402.02366)
  ([PDF](https://arxiv.org/pdf/2402.02366))
  (physics attention, used in the global processor of MGN-T)
- H. Luo et al. *Transolver++: An Accurate Neural Solver for PDEs on Million-Scale
  Geometries.* 2025. [arXiv:2502.02414](https://arxiv.org/abs/2502.02414)
  ([PDF](https://arxiv.org/pdf/2502.02414))
  (eidetic states of the physics attention, used in MGN-T)
- M. A. Nabian, S. Chavare, D. Akhare, R. Ranade, R. Cherukuri, S. Tadepalli. *Automotive
  Crash Dynamics Modeling Accelerated with Machine Learning.* 2025.
  [arXiv:2510.15201](https://arxiv.org/abs/2510.15201)
  ([PDF](https://arxiv.org/pdf/2510.15201))
  (time schemes)
- D. Akhare, M. A. Nabian, C. Adams, S. Chavare, S. Choudhry. *High-Fidelity Industrial
  Crash Dynamics Prediction via Geometry-Aware Operator Learning with Memory-Efficient
  Low-Rank Attention.* 2026. [arXiv:2605.27758](https://arxiv.org/abs/2605.27758)
  ([PDF](https://arxiv.org/pdf/2605.27758))
  (design of experiments of the bumper beam DoE, whose results stand
  [next to theirs](../results/bumper-beam-doe.md#comparison-with-akhare-et-al),
  time schemes)
- NVIDIA PhysicsNeMo, crash example:
  [evaluation script](https://github.com/NVIDIA/physicsnemo/blob/22bb35e/examples/structural_mechanics/crash/post_processing/compute_l2_error.py)
  (relative L2 position error per step and trajectory),
  [README](https://github.com/NVIDIA/physicsnemo/blob/22bb35e/examples/structural_mechanics/crash/README.md)
  and [bumper beam configurations](https://github.com/NVIDIA/physicsnemo/blob/22bb35e/examples/structural_mechanics/crash/conf/bumper_geotransolver_oneshot.yaml)
  (time scheme and outputs of the compared models)
- P. W. Battaglia et al. *Relational inductive biases, deep learning, and graph networks.* 2018.
  [arXiv:1806.01261](https://arxiv.org/abs/1806.01261)
  ([PDF](https://arxiv.org/pdf/1806.01261))
  (full GraphNet block, used in the global block)
- S. Bengio, O. Vinyals, N. Jaitly, N. Shazeer. *Scheduled Sampling for Sequence Prediction
  with Recurrent Neural Networks.* NIPS 2015. [arXiv:1506.03099](https://arxiv.org/abs/1506.03099)
  ([PDF](https://arxiv.org/pdf/1506.03099))
  (scheduled sampling, adapted for the training of the rollout)
- A. Vaswani et al. *Attention Is All You Need.* NeurIPS 2017.
  [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
  ([PDF](https://arxiv.org/pdf/1706.03762))
  (positional encoding, cited by the MGN-T paper)
- Dataset: `deforming_plate` from DeepMind's
  [MeshGraphNets release](https://github.com/google-deepmind/deepmind-research/tree/master/meshgraphnets)
  (downloaded separately, not redistributed)
- Dataset: [BumperBeamCrashExample](https://huggingface.co/datasets/AIRBORNEPANDA/BumperBeamCrashExample)
  on Hugging Face, generated with
  [OpenRadioss2PhysicsNemo](https://github.com/HoussemMouradi/OpenRadioss2PhysicsNemo)
  ([bumper beam](../results/bumper-beam.md#data); downloaded separately, not redistributed)
- Dataset: [OpenRadioss-BumperBeam-DoE135](https://huggingface.co/datasets/stofe94/OpenRadioss-BumperBeam-DoE135)
  on Hugging Face, computed with OpenRadioss over the design of experiments of the
  OpenRadioss recipe in NVIDIA PhysicsNeMo ([bumper beam DoE](../results/bumper-beam-doe.md#data))

## Acknowledgements

Thanks to DeepMind for publishing MeshGraphNets together with its datasets, and to the
authors of MGN-T for the detailed description of their architecture. Thanks to Altair for
the open bumper beam model and OpenRadioss, to the authors of BumperBeamCrashExample and
OpenRadioss2PhysicsNemo for publishing their runs and converter, to Akhare et al.
for their study with the design of experiments the bumper beam DoE follows, and to NVIDIA
PhysicsNeMo for the OpenRadioss recipe behind it.

--8<-- "README.md:citation"

--8<-- "README.md:license"
