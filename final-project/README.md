# CS181-Final-Project: Minesweeper AI Solver

A comprehensive Minesweeper AI project integrating **Logic-based reasoning**, **Deep Q-Networks (DQN)**, and **Hybrid approaches** for solving Minesweeper puzzles.

## 🎯 Project Overview

This project implements and compares three different AI approaches to solve Minesweeper:

1. **Logic-based AI**: Uses constraint satisfaction and logical deduction
2. **Deep Q-Network (DQN)**: Pure reinforcement learning with convolutional neural networks
3. **Hybrid AI**: Combines logical reasoning with DQN for superior performance
4. **Enhanced Probabilistic AI**: Advanced constraint programming with Bayesian inference

## 🚀 Quick Start

### Installation
```bash
git clone <repository-url>
cd cs181-final-project
pip install -r requirements.txt
```

### Run Interactive Games
```bash
# Game interface with visualization
cd game_runner
python runner_with_dqn.py

```

### Train New Models
```bash
# Train pure DQN agent
python DQN_hybrid/DQN/train_v3.py

# Train hybrid agent (logic + DQN) - best performance
python DQN_hybrid/DQN/train_v4.py --logic_weight 0.7
```

### Evaluate Performance
```bash
# Test and compare different approaches numerically
python DQN_hybrid/DQN/test.py

# Quick start guide for training
cat DQN_hybrid/DQN/QUICKSTART.md
```

### Analyze Logic and Probability Methods
```bash
# Open the probability inference experiment notebook
jupyter notebook logic_prob/experiment7_RandomLogicProb.ipynb
```

## Repository Structure

```
cs181-final-project/
├── DQN_hybrid/                   # DQN and Hybrid training/testing (numerical evaluation)
│   ├── DQN/                      # Core DQN implementations and training scripts
│   │   ├── train_v3.py           # Advanced DQN training
│   │   ├── train_v4.py           # Hybrid training (best performance)
│   │   ├── test.py               # Comprehensive numerical testing
│   │   ├── models/               # Trained model files (.h5)
│   │   ├── logs/                 # Training logs and TensorBoard data
│   │   ├── QUICKSTART.md         # Quick training guide
│
├── game_runner/                  # Interactive visualization and game interfaces
│   ├── runner_with_dqn.py        # Main game runner with AI visualization
│   ├── hybrid_agent_pygame.py    # Hybrid AI with Pygame interface
│   ├── dqn_agent_pygame.py       # DQN AI with Pygame interface
│   ├── setup_dqn.py              # DQN setup and configuration
│   ├── minesweeper.py            # Core minesweeper game logic
│   ├── minesweeper_env.py        # Game environment for AI agents
│   ├── list_models.py            # Model selection utilities
│   ├── dqn_model.h5              # Pre-trained model for demos
│   ├── assets/                   # Game assets (fonts, images)
│   │   ├── fonts/                # Game fonts
│   │   └── images/               # Game sprites and icons
│
├── logic_prob/                   # Logic and probability inference experiments
│   └── experiment7_RandomLogicProb.ipynb  # Comprehensive probability analysis
│
├── models/                       # Trained model storage
│   ├── dqn/                      # Pure DQN models
│   └── hybrid/                   # Hybrid models
│
├── docs/                         # Documentation and research
│   ├── proposal/                 # Project proposal materials
│   ├── research/                 # Research papers and materials  
│   ├── report/                   # Final report and analysis
│   └── final/                    # Final presentation materials
│
├── requirements.txt              # Main project dependencies
├── .gitattributes               # Git LFS configuration for large files
└── .gitignore                   # Git ignore patterns
```

