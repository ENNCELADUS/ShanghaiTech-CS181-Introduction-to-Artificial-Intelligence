# Optimal DQN Parameters for Minesweeper
# Based on research from multiple successful implementations
# Sources: Hansen et al. (2017), AlexMGitHub/Minesweeper-DDQN, sdlee94 blog

# ============================================================================
# CRITICAL PARAMETERS (Highest Impact on Performance)
# ============================================================================

# Discount Factor - Hansen et al. showed γ=0 works better for Minesweeper
DISCOUNT = 0.0  # or 0.95 if you want some future consideration

# Learning Rate - Research shows 0.0001-0.001 range optimal
LEARN_RATE_START = 0.001
LEARN_RATE_MIN = 0.0001
LEARN_DECAY = 0.9999  # Slower decay

# Epsilon - Stepped decay strategy (not exponential)
def get_epsilon(episode):
    """Stepped epsilon decay - shown to work better than exponential"""
    if episode < 5000:
        return 0.9
    elif episode < 10000:
        return 0.5
    elif episode < 20000:
        return 0.2
    elif episode < 30000:
        return 0.1
    else:
        return 0.05

# ============================================================================
# NETWORK ARCHITECTURE
# ============================================================================

# Pure Convolutional Architecture (no fully connected layers)
# Research shows this works better for spatial games like Minesweeper
CONV_LAYERS = 7
CONV_UNITS = 64
KERNEL_SIZE = (3, 3)
ACTIVATION = 'relu'

# No dense layers - pure conv for spatial locality
USE_DENSE_LAYERS = False

# ============================================================================
# TRAINING PARAMETERS
# ============================================================================

# Batch size - balanced performance
BATCH_SIZE = 32  # or 64

# Target network update frequency
UPDATE_TARGET_EVERY = 20  # episodes (not steps)

# Memory settings
MEM_SIZE = 50_000
MEM_SIZE_MIN = 10_000  # Larger minimum for stability

# Training frequency
TRAIN_EVERY = 1  # Train after every step

# ============================================================================
# REWARD STRUCTURE (Critical for Minesweeper)
# ============================================================================

OPTIMAL_REWARDS = {
    'win': 10.0,           # High reward for solving the board
    'lose': -1.0,          # Moderate penalty for hitting mine
    'progress': 0.1,       # Small reward for logical moves
    'guess': -0.3,         # Penalty for random guessing
    'no_progress': -0.1,   # Small penalty for non-productive moves
    'cumulative': 0.05     # Tiny reward for each safe tile revealed
}

# ============================================================================
# OPTIMIZER SETTINGS
# ============================================================================

OPTIMIZER = 'adam'
LOSS_FUNCTION = 'mse'

# ============================================================================
# TRAINING SCHEDULE
# ============================================================================

# Episodes needed for different board sizes
EPISODES_BEGINNER = 50_000    # 9x9, 10 mines
EPISODES_INTERMEDIATE = 100_000  # 16x16, 40 mines  
EPISODES_EXPERT = 200_000     # 16x30, 99 mines

# Save frequency
SAVE_MODEL_EVERY = 5_000
AGG_STATS_EVERY = 100

# ============================================================================
# ADDITIONAL RESEARCH-BACKED IMPROVEMENTS
# ============================================================================

# Double DQN - reduces overestimation bias
USE_DOUBLE_DQN = True

# Prioritized Experience Replay - helps with sparse rewards
USE_PRIORITIZED_REPLAY = False  # Can be added for advanced implementations

# Dueling DQN - separates value and advantage estimation
USE_DUELING_DQN = False  # Can be added for advanced implementations

# ============================================================================
# SPECIFIC MINESWEEPER OPTIMIZATIONS
# ============================================================================

# First move strategy - start in corner (research-backed)
FIRST_MOVE_CORNER = True

# State representation - one-hot encoding vs normalized integers
STATE_REPRESENTATION = 'one_hot'  # Better than normalized integers

# Action masking - prevent selecting revealed tiles
USE_ACTION_MASKING = True

# ============================================================================
# PERFORMANCE EXPECTATIONS
# ============================================================================

# Realistic win rate targets based on research:
# - Beginner (9x9): 60-80% win rate achievable
# - Intermediate (16x16): 40-60% win rate achievable  
# - Expert (16x30): 20-35% win rate achievable (human expert ~37%)

print("Optimal parameters loaded!")
print("Key insights from research:")
print("1. Use discount factor 0.0 for Minesweeper (Hansen et al.)")
print("2. Pure convolutional networks outperform conv+FC")
print("3. Stepped epsilon decay works better than exponential")
print("4. Learning rate 0.001 → 0.0001 with slow decay")
print("5. Target network update every 20 episodes") 