# Gradient Flow Research Startup Guide

This repository contains the codebase for empirically characterizing the "Edge of Chaos" in Residual Networks, as outlined in the research plan.

## 1. Quick Start

### Prerequisites
- Python 3.8+
- PyTorch
- NumPy, Pandas, Matplotlib, Seaborn, SciPy
- Weights & Biases for logging

### Installation
Dependencies are standard. Ensure you have the `src` directory in your python path or run from the root `gradient-flow-research` directory.

Install required packages:
```bash
pip install torch torchvision numpy pandas matplotlib seaborn scipy wandb pyyaml
```

### Running a Single Experiment
Run an experiment by its ID (defined in configs):
```bash
python gradient-flow-research/run_experiments.py --exp_id E27-125
```
This will train a ResNet with L=27 layers and skip weight $\alpha=1.25$.

### Running a Batch of Experiments
Run all experiments in a configuration phase:
```bash
python gradient-flow-research/run_experiments.py --config gradient-flow-research/configs/baseline.yaml
```

### Analyzing Results
After running experiments, generate the phase diagrams and validation plots:
```bash
python gradient-flow-research/run_analysis.py
```
All outputs (results and plots) are saved to the `results/` directory.

---

## 2. Configuration & Experiment Phases

The experiments are organized into 4 distinct phases, each controlled by a YAML configuration file in `configs/`.

### Phase 1: Landscape Mapping
**Config:** `configs/sweep.yaml`
- **Goal:** Map the gradient flow landscape across Depths ($L$) and Skip Weights ($\alpha$).
- **Experiments:** 31 runs sweeping $\alpha \in [0.1, 2.0]$ for $L \in \{9, 15, 27, 54\}$.
- **Outcome:** Data for the 3D Phase Diagram and identification of the "Edge of Chaos" boundary.

### Baselines
**Config:** `configs/baseline.yaml`
- **Goal:** Establish reference performance.
- **Phase 1A:** Plain CNNs (no skip connections, $\alpha=0$).
- **Phase 1B:** Standard ResNets ($\alpha=1.0$).

### Phase 3: Theory Validation
**Config:** `configs/validation.yaml`
- **Goal:** Test the Mean Field Theory prediction $\alpha_{opt} \approx 1/\sqrt{L}$ on unseen depths.
- **Depths:** $L=21$ and $L=42$.
- **Outcome:** Confirmation that the scaling law holds universally.

### Phase 4: Schedules
**Config:** `configs/schedules.yaml`
- **Goal:** Compare fixed $\alpha$ schedules against learned ones (LayerScale).
- **Schedules:** Linear Increase, Linear Decrease, U-shaped, Exponential Decay, Inverse Depth.
- **Outcome:** Determine if complex schedules outperform the simple $1/\sqrt{L}$ rule.

---

## 3. Directory Structure

- `src/models/`: Model definitions (`PreActResNet`, `PlainCNN`).
- `src/train/`: Training loop and utilities.
- `src/measure/`: Gradient flow measurement protocol (`GradientFlowMonitor`).
- `src/analyze/`: Analysis scripts (`phase_diagram.py`, `statistics.py`).
- `src/visualize/`: Plotting functions (`plots.py`).
- `configs/`: YAML experiment configurations.
- `results/`: **All experiment outputs and plots are saved here.**

## 4. Key Implementation Details

- **Skip Weight Scaling:** Implementation strictly follows $Ouput = Identity + \alpha \cdot F(x)$.
- **Gradient Measurement:** Gradients are measured at initialization (Iter 100) to capture pure flow dynamics.
- **Results:** JSON files containing gradient statistics (SNR, uniformity, decay coefficients) are saved for every experiment.
