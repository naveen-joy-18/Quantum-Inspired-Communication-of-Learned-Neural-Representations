# Quantum Brain Project

This project implements a "Quantum Brain" system that trains a Transformer-based neural network on protein data and simulates the transfer of knowledge to a second network via quantum entanglement.

## Documentation

- **[Workflow](workflow.md):** Step-by-step guide to running the project.
- **[Report](report.md):** Summary of results, metrics, and findings.

## Quick Start

1. **Inspect Data:**
   ```bash
   python inspect_data.py
   ```

2. **Train Model:**
   ```bash
   python train_brain.py
   ```

3. **Simulate Quantum Transfer:**
   ```bash
   python quantum_transfer.py
   ```

4. **Verify Transfer:**
   ```bash
   python verify_brain2.py
   ```

## Project Structure

- `train_brain.py`: Main training script.
- `quantum_transfer.py`: Quantum entanglement simulation.
- `verify_brain2.py`: Verification of the transferred model.
- `brain_model.py`: Neural network architecture.
- `data_loader.py`: Data handling utilities.
