<h1 align="center">Human Motion Foundry (HMF)</h1>
<p align="center">
  <b>A modular, data-driven humanoid animation framework built around motion matching.</b>
</p>

Human Motion Foundry (HMF) is an ongoing project focused on developing a flexible motion-matching system for natural, responsive, and continuous character movement.

HMF aims to bring together the complete motion-matching workflow, from animation preparation and feature extraction to motion database generation and runtime motion selection.

### Core Components

- **Animation Pipeline:** Retargeting and preprocessing humanoid animation sequences.
- **Feature Extraction:** Extracting skeletal pose, joint velocities, root motion, future trajectory, and foot-contact information.
- **Motion Database:** Organising extracted animation data into a searchable representation.
- **Runtime Motion Matching:** Selecting suitable animation samples based on the character's current state and desired movement.
- **Animation Continuity:** Supporting coherent transitions between selected motion samples.

### Design Principles

- Modular architecture with clearly separated responsibilities.
- Skeleton-dependent motion data, independent of render mesh geometry.
- Consistent coordinate systems and feature representations.
- Reproducible offline processing and validation.
- Extensible architecture designed with runtime performance in mind.

### Technology

Blender 5.1.1 · Python · NumPy · JSON · NPZ

### Development Status

HMF is actively under development. The offline animation processing and feature extraction pipeline is implemented, while motion database development and runtime motion-matching integration remain ongoing.

**The goal is to build a coherent, extensible foundation for data-driven humanoid animation.**
