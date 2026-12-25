# DQN Training Guide for Minesweeper

This guide will help you train your own DQN model for Minesweeper from scratch.

## 🎯 Overview

The DQN (Deep Q-Network) uses reinforcement learning to learn Minesweeper strategy through trial and error. The agent plays thousands of games, learning from wins, losses, and intermediate rewards.

## 📋 Prerequisites

### Required Dependencies
```bash
pip install tensorflow keras numpy tqdm pandas
```

### Directory Structure
Make sure you have the following structure:
```
Minesweeper-AI-Reinforcement-Learning/
├── DQN/
│   ├── train.py
│   ├── DQN_agent.py
│   ├── DQN.py
│   ├── models/          # Created automatically
│   ├── logs/            # Created automatically  
│   └── replay/          # Created automatically
├── minesweeper_env.py
└── my_tensorboard2.py
```

## 🚀 Quick Start Training

### Basic Training (Beginner Mode)
```bash
cd Minesweeper-AI-Reinforcement-Learning/DQN
python train.py
```

This will train with default parameters:
- **Board**: 9x9 
- **Mines**: 10
- **Episodes**: 100,000
- **Architecture**: 4 conv layers (64 units) + 2 dense layers (512 units)

### Custom Training Parameters
```bash
# Train on different board sizes
python train.py --width 16 --height 16 --n_mines 40 --episodes 200000

# Quick test training (fewer episodes)
python train.py --episodes 10000

# Custom model name
python train.py --model_name my_custom_model --episodes 50000
```

## ⚙️ Configuration Options

### Command Line Arguments
| Parameter | Default | Description |
|-----------|---------|-------------|
| `--width` | 9 | Board width |
| `--height` | 9 | Board height |
| `--n_mines` | 10 | Number of mines |
| `--episodes` | 100,000 | Training episodes |
| `--model_name` | auto-generated | Model filename |

### Hyperparameters (Edit `DQN_agent.py`)

#### Learning Parameters
```python
# Learning settings
BATCH_SIZE = 64              # Training batch size
learn_rate = 0.01            # Initial learning rate
LEARN_DECAY = 0.99975        # Learning rate decay
LEARN_MIN = 0.001           # Minimum learning rate
DISCOUNT = 0.1              # Reward discount factor (gamma)

# Exploration settings  
epsilon = 0.95              # Initial exploration rate
EPSILON_DECAY = 0.99975     # Exploration decay
EPSILON_MIN = 0.01          # Minimum exploration rate

# Memory settings
MEM_SIZE = 50_000           # Replay buffer size
MEM_SIZE_MIN = 1_000        # Min experiences before training

# Network settings
CONV_UNITS = 64             # Convolutional layer units
DENSE_UNITS = 512           # Dense layer units
UPDATE_TARGET_EVERY = 5     # Target network update frequency
```

## 📊 Monitoring Training

### Real-time Progress
During training, you'll see output like:
```
Episode: 1000, Median progress: 15.5, Median reward: 0.23, Win rate: 0.12
Episode: 2000, Median progress: 18.2, Median reward: 0.31, Win rate: 0.18
...
```

**Key Metrics:**
- **Progress**: Average non-guess moves per game (higher is better)
- **Reward**: Average reward per episode (higher is better) 
- **Win Rate**: Percentage of games won (higher is better)

### TensorBoard Visualization
```bash
# In a separate terminal, from the DQN directory:
tensorboard --logdir logs
```

Then open http://localhost:6006 to see:
- Training progress over time
- Win rate evolution  
- Reward trends
- Learning rate decay

## 🔧 Training Tips

### For Beginners (9x9, 10 mines)
```python
# Recommended settings for fast learning
DISCOUNT = 0.1              # Low discount for immediate rewards
learn_rate = 0.01           # Standard learning rate
episodes = 50_000-100_000   # Sufficient for beginner mode
```

### For Expert Mode (16x16, 40 mines)
```python
# Recommended settings for complex boards
DISCOUNT = 0.3              # Higher discount for long-term planning
learn_rate = 0.005          # Lower learning rate for stability
episodes = 200_000-500_000  # More episodes for complex patterns
MEM_SIZE = 100_000          # Larger replay buffer
```

### Memory Considerations
- **9x9 training**: ~2-4 GB RAM, 2-4 hours on CPU
- **16x16 training**: ~8-16 GB RAM, 8-12 hours on CPU
- **GPU acceleration**: 5-10x faster with CUDA-enabled TensorFlow

## 📈 Training Phases

### Phase 1: Exploration (Episodes 0-10,000)
- High epsilon (~0.9), mostly random moves
- Low win rate (~5-15%)
- Agent learns basic game mechanics

### Phase 2: Learning (Episodes 10,000-50,000)  
- Decreasing epsilon (~0.5-0.2)
- Improving win rate (~15-40%)
- Agent develops basic strategies

### Phase 3: Optimization (Episodes 50,000+)
- Low epsilon (~0.1-0.01)
- Stable win rate (~40-70% for beginner)
- Fine-tuning of strategies

## 🎮 Using Your Trained Model

### 1. Copy the Model
```bash
# Copy your trained model to the pygame interface directory
cp DQN/models/your_model_name.h5 ../minesweeperLogic/dqn_model.h5
```

### 2. Update Board Configuration
Make sure your pygame interface matches your training parameters:

```python
# In runner_with_dqn.py
HEIGHT = 9    # Match your training height
WIDTH = 9     # Match your training width  
MINES = 10    # Match your training mines
```

### 3. Test Your Model
```bash
cd ../minesweeperLogic
python runner_with_dqn.py
```

## 🔬 Advanced Training

### Custom Reward Structure
Edit `minesweeper_env.py` to modify rewards:
```python
rewards = {
    'win': 1.0,         # Winning the game
    'lose': -1.0,       # Hitting a mine
    'progress': 0.3,    # Making logical progress
    'guess': -0.3,      # Making a guess
    'no_progress': -0.3 # Clicking revealed cells
}
```

### Architecture Experiments
Try different network architectures in `DQN.py`:
```python
# Larger network for complex boards
def create_dqn(learn_rate, input_dims, n_actions, conv_units=128, dense_units=1024):
    model = Sequential([
        Conv2D(conv_units, (3,3), activation='relu', padding='same', input_shape=input_dims),
        Conv2D(conv_units, (3,3), activation='relu', padding='same'),
        Conv2D(conv_units, (3,3), activation='relu', padding='same'),
        Conv2D(conv_units, (3,3), activation='relu', padding='same'),
        Conv2D(conv_units, (3,3), activation='relu', padding='same'),  # Extra layer
        Flatten(),
        Dense(dense_units, activation='relu'),
        Dense(dense_units, activation='relu'),
        Dense(dense_units, activation='relu'),  # Extra layer
        Dense(n_actions, activation='linear')
    ])
```

## 🚨 Troubleshooting

### Common Issues

**Memory Errors**:
```python
# Reduce batch size and replay buffer
BATCH_SIZE = 32
MEM_SIZE = 25_000
```

**Slow Training**:
```python
# Reduce network size
CONV_UNITS = 32
DENSE_UNITS = 256
```

**Poor Performance**:
- Try different reward structures
- Adjust learning rate and epsilon decay
- Increase training episodes
- Check TensorBoard for training instability

**Model Not Improving**:
- Increase epsilon decay time (slower decay)
- Adjust discount factor
- Try different network architectures

## 📊 Expected Training Results

### Beginner Mode (9x9, 10 mines)
- **Training Time**: 2-4 hours on CPU
- **Final Win Rate**: 50-70%
- **Episodes Needed**: 50,000-100,000

### Intermediate Mode (16x16, 40 mines)  
- **Training Time**: 8-12 hours on CPU
- **Final Win Rate**: 30-50%
- **Episodes Needed**: 200,000-500,000

### Expert Mode (30x16, 99 mines)
- **Training Time**: 20+ hours on CPU
- **Final Win Rate**: 20-40%
- **Episodes Needed**: 500,000-1,000,000

## 🏆 Next Steps

1. **Start with beginner mode** for quick results
2. **Monitor TensorBoard** to understand training dynamics
3. **Experiment with hyperparameters** once you have a baseline
4. **Try different board sizes** to see how the agent adapts
5. **Compare with Logic AI** to understand different approaches

Happy training! 🚀🤖

---

**Note**: Training DQN models requires patience and computational resources. Start small and gradually increase complexity as you understand the training dynamics. 