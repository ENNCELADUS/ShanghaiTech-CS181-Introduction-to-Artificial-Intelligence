# 🚀 Quick Start Guide - Hybrid Logic-DQN Training

## Ready to Train? Here are some example commands:

### 1. **First-Time Training** (Recommended)
```bash
python train_v4.py --episodes 10000 --model_name my_first_hybrid
```
This will train for 10,000 episodes with balanced settings. Perfect for testing!

### 2. **High-Performance Training**
```bash
python train_v4.py --episodes 50000 --model_name production_hybrid --logic_weight 0.8
```
Optimal settings for best performance. Uses more logic guidance for safer play.

### 3. **Expert Difficulty Challenge**
```bash
python train_v4.py --width 16 --height 16 --n_mines 40 --episodes 100000 --model_name expert_hybrid --logic_weight 0.7
```
Train on intermediate difficulty. Requires more episodes due to complexity.

### 4. **Quick Test** (Just to see it work)
```bash
python train_v4.py --episodes 100 --model_name test_run
```
Very short test run to verify everything is working.

## 📊 What to Watch During Training

### Key Metrics
- **Win Rate**: Should gradually increase (target: 70%+ for 9×9)
- **Logic Ratio**: Percentage of moves made by Logic AI (should be 60-80%)
- **Episode Progress**: Shows learning progress
- **Best Model Saves**: Automatically saves when win rate improves

### Example Output
```
Episode  5,000 | Win Rate:  42.5% | Progress:  7.25 | Reward:  0.73 | Logic:  78.3% | ε: 0.650
🏆 New best win rate: 42.5% (Episode 5,000)
💾 Checkpoint saved at episode 5,000
```

## 🎯 Understanding the Parameters

| Parameter | Default | Description | Recommended Values |
|-----------|---------|-------------|-------------------|
| `--episodes` | 50,000 | Training episodes | 10,000-100,000 |
| `--logic_weight` | 0.7 | Logic AI influence | 0.6-0.9 |
| `--model_name` | hybrid_logic_dqn | Save name | Any descriptive name |
| `--width/height` | 9×9 | Board size | 9×9 for beginners |
| `--n_mines` | 10 | Number of mines | 10 for 9×9 board |

## 🚨 Important Tips

1. **Start Small**: Begin with 9×9 boards and shorter training
2. **Monitor Logic Ratio**: Should be 50-90% for good performance
3. **GPU Recommended**: Training is much faster with GPU acceleration
4. **Be Patient**: Good models need 20,000+ episodes
5. **Save Often**: Models are automatically saved at checkpoints

## 📁 Files Created

After training, you'll find:
```
models/
├── {model_name}_best.h5      # Best performing model
├── {model_name}_final.h5     # Final model
└── {model_name}_ep{N}.h5     # Checkpoint models

logs/{model_name}/            # TensorBoard logs
replay/{model_name}.pkl       # Experience replay buffer
```

## 🎮 Next Steps

1. **Train your first model** with the recommended command above
2. **Monitor progress** using the output statistics
3. **Test your model** in the game interface
4. **Experiment** with different logic_weight values
5. **Scale up** to larger boards once satisfied

---

**Ready to start? Copy and paste one of the commands above into your terminal!** 🎯 