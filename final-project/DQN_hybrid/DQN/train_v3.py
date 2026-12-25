import argparse, pickle
import numpy as np
from tqdm import tqdm
from keras.models import load_model
from DQN_agent import *
from optimal_params import *

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

def parse_args():
    parser = argparse.ArgumentParser(description='Train DQN with Research-Optimized Parameters')
    parser.add_argument('--width', type=int, default=9, help='width of the board')
    parser.add_argument('--height', type=int, default=9, help='height of the board')
    parser.add_argument('--n_mines', type=int, default=10, help='Number of mines on the board')
    parser.add_argument('--episodes', type=int, default=50_000, help='Number of episodes to train on')
    parser.add_argument('--model_name', type=str, default='optimized_model', help='Name of model')
    return parser.parse_args()

class OptimizedDQNAgent(DQNAgent):
    """Research-optimized DQN Agent with best practices from literature"""
    
    def __init__(self, env, model_name):
        self.env = env
        
        # Research-backed optimal parameters
        self.discount = DISCOUNT  # 0.0 - Hansen et al. finding
        self.learn_rate = LEARN_RATE_START  # 0.001
        self.learn_min = LEARN_RATE_MIN  # 0.0001
        self.learn_decay = LEARN_DECAY  # 0.9999
        self.epsilon = 0.9  # Will use stepped decay
        
        # Create model with optimal architecture
        self.model = create_optimized_dqn(
            self.learn_rate, self.env.state_im.shape, self.env.ntiles)
        
        # Target model for stability
        self.target_model = create_optimized_dqn(
            self.learn_rate, self.env.state_im.shape, self.env.ntiles)
        self.target_model.set_weights(self.model.get_weights())
        
        # Memory with optimal settings
        self.replay_memory = deque(maxlen=MEM_SIZE)
        self.target_update_counter = 0
        
        # Tracking
        self.tensorboard = ModifiedTensorBoard(
            log_dir=f'logs\\{model_name}', profile_batch=0)
        
        print("🚀 Optimized DQN Agent initialized with research-backed parameters!")
        print(f"   Discount factor: {self.discount} (Hansen et al. optimal)")
        print(f"   Learning rate: {self.learn_rate} → {self.learn_min}")
        print(f"   Stepped epsilon decay enabled")
        print(f"   Target update every: {UPDATE_TARGET_EVERY} episodes")
    
    def get_action(self, state):
        """Action selection with optimal epsilon strategy"""
        board = state.reshape(1, self.env.ntiles)
        unsolved = [i for i, x in enumerate(board[0]) if x==-0.125]
        
        if np.random.random() < self.epsilon:
            # Exploration - random valid move
            move = np.random.choice(unsolved)
        else:
            # Exploitation - best Q-value move
            moves = self.model.predict(np.reshape(state, (1, self.env.nrows, self.env.ncols, 1)), verbose=0)
            moves[board != -0.125] = np.min(moves)  # Mask revealed tiles
            move = np.argmax(moves)
        
        return move
    
    def train(self, done, episode):
        """Optimized training with research-backed improvements"""
        if len(self.replay_memory) < MEM_SIZE_MIN:
            return
        
        # Sample batch for training
        batch = random.sample(self.replay_memory, BATCH_SIZE)
        
        current_states = np.array([transition[0] for transition in batch])
        current_qs_list = self.model.predict(current_states, verbose=0)
        
        new_current_states = np.array([transition[3] for transition in batch])
        future_qs_list = self.target_model.predict(new_current_states, verbose=0)
        
        X, y = [], []
        
        for i, (current_state, action, reward, new_current_state, done) in enumerate(batch):
            if not done:
                max_future_q = np.max(future_qs_list[i])
                new_q = reward + self.discount * max_future_q
            else:
                new_q = reward
            
            current_qs = current_qs_list[i]
            current_qs[action] = new_q
            
            X.append(current_state)
            y.append(current_qs)
        
        # Train the model
        self.model.fit(np.array(X), np.array(y), batch_size=BATCH_SIZE,
                      shuffle=False, verbose=0, callbacks=[self.tensorboard] if done else None)
        
        # Update target network based on episodes (not steps)
        if done:
            self.target_update_counter += 1
            
            # Update epsilon using stepped decay
            self.epsilon = get_epsilon(episode)
            
            # Decay learning rate
            self.learn_rate = max(self.learn_min, self.learn_rate * self.learn_decay)
            
            # Update model learning rate
            self.model.optimizer.learning_rate.assign(self.learn_rate)
        
        # Update target network
        if self.target_update_counter > UPDATE_TARGET_EVERY:
            self.target_model.set_weights(self.model.get_weights())
            self.target_update_counter = 0

def create_optimized_dqn(learn_rate, input_shape, output_size):
    """Create optimized pure convolutional network"""
    from keras.models import Sequential
    from keras.layers import Conv2D, Flatten, Dense
    from keras.optimizers import Adam
    
    model = Sequential()
    
    # Pure convolutional architecture (research-backed)
    for i in range(CONV_LAYERS):
        if i == 0:
            model.add(Conv2D(CONV_UNITS, KERNEL_SIZE, activation=ACTIVATION, 
                           input_shape=input_shape, padding='same'))
        else:
            model.add(Conv2D(CONV_UNITS, KERNEL_SIZE, activation=ACTIVATION, padding='same'))
    
    # Final output layer
    model.add(Conv2D(1, (1, 1), activation='linear', padding='same'))
    model.add(Flatten())
    
    # Ensure output matches action space
    if model.output_shape[1] != output_size:
        model.add(Dense(output_size, activation='linear'))
    
    model.compile(optimizer=Adam(learning_rate=learn_rate), loss=LOSS_FUNCTION)
    return model

def main():
    params = parse_args()
    
    print("=" * 70)
    print("🔬 RESEARCH-OPTIMIZED MINESWEEPER DQN TRAINING")
    print("=" * 70)
    print(f"Board: {params.width}x{params.height} with {params.n_mines} mines")
    print(f"Episodes: {params.episodes:,}")
    print("Key optimizations:")
    print("✓ Discount factor 0.0 (Hansen et al. research)")
    print("✓ Pure convolutional architecture")
    print("✓ Stepped epsilon decay")
    print("✓ Optimal learning rate schedule")
    print("✓ Research-backed reward structure")
    print("=" * 70)
    
    # Create environment with optimal reward structure
    env = MinesweeperEnv(params.width, params.height, params.n_mines, rewards=OPTIMAL_REWARDS)
    
    # Create optimized agent
    agent = OptimizedDQNAgent(env, params.model_name)
    
    # Training tracking
    progress_list, wins_list, ep_rewards = [], [], []
    best_win_rate = 0.0
    win_rate = 0.0  # Initialize win_rate
    n_clicks = 0
    
    for episode in tqdm(range(1, params.episodes + 1), unit='episode', desc="Training"):
        agent.tensorboard.step = episode
        
        env.reset()
        episode_reward = 0
        past_n_wins = env.n_wins
        
        done = False
        while not done:
            current_state = env.state_im
            action = agent.get_action(current_state)
            new_state, reward, done = env.step(action)
            
            episode_reward += reward
            agent.update_replay_memory((current_state, action, reward, new_state, done))
            agent.train(done, episode)
            n_clicks += 1
        
        # Track performance
        progress_list.append(env.n_progress)
        ep_rewards.append(episode_reward)
        wins_list.append(1 if env.n_wins > past_n_wins else 0)
        
        # Skip early episodes with insufficient memory
        if len(agent.replay_memory) < MEM_SIZE_MIN:
            continue
        
        # Calculate and log statistics
        if not episode % AGG_STATS_EVERY:
            med_progress = round(np.median(progress_list[-AGG_STATS_EVERY:]), 2)
            win_rate = round(np.sum(wins_list[-AGG_STATS_EVERY:]) / AGG_STATS_EVERY, 2)
            med_reward = round(np.median(ep_rewards[-AGG_STATS_EVERY:]), 2)
            
            agent.tensorboard.update_stats(
                progress_med=med_progress,
                winrate=win_rate,
                reward_med=med_reward,
                learn_rate=agent.learn_rate,
                epsilon=agent.epsilon)
            
            # Save best model
            if win_rate > best_win_rate:
                best_win_rate = win_rate
                agent.model.save(f'models/{params.model_name}_best.h5')
                print(f"🏆 New best win rate: {win_rate:.1%} (Episode {episode:,})")
            
            # Progress report
            if not episode % (AGG_STATS_EVERY * 5):
                print(f"Episode {episode:6,} | Win Rate: {win_rate:5.1%} | "
                      f"Progress: {med_progress:5.2f} | Reward: {med_reward:6.2f} | "
                      f"ε: {agent.epsilon:.3f} | LR: {agent.learn_rate:.6f}")
        
        # Save checkpoint
        if not episode % SAVE_MODEL_EVERY:
            print(f"💾 Checkpoint saved at episode {episode:,}")
            with open(f'replay/{params.model_name}.pkl', 'wb') as f:
                pickle.dump(agent.replay_memory, f)
            agent.model.save(f'models/{params.model_name}_ep{episode}.h5')
    
    # Final results
    print("\n" + "=" * 70)
    print("🎯 TRAINING COMPLETED!")
    print("=" * 70)
    print(f"Final win rate: {win_rate:.1%}")
    print(f"Best win rate achieved: {best_win_rate:.1%}")
    print(f"Total episodes: {params.episodes:,}")
    print(f"Total moves: {n_clicks:,}")
    
    # Save final model
    agent.model.save(f'models/{params.model_name}_final.h5')
    with open(f'replay/{params.model_name}_final.pkl', 'wb') as f:
        pickle.dump(agent.replay_memory, f)
    
    print("✅ Model and replay buffer saved successfully!")
    
    # Performance expectations
    print("\n📊 Performance Assessment:")
    board_size = params.width * params.height
    if board_size == 81:  # Beginner
        target = "60-80%"
    elif board_size == 256:  # Intermediate  
        target = "40-60%"
    else:  # Expert or custom
        target = "20-40%"
    
    print(f"Target win rate for this board size: {target}")
    if win_rate >= 0.6 and board_size == 81:
        print("🌟 Excellent performance achieved!")
    elif win_rate >= 0.4 and board_size == 256:
        print("🌟 Excellent performance achieved!")
    elif win_rate >= 0.2:
        print("✅ Good performance achieved!")
    else:
        print("⚠️  Consider longer training or parameter tuning")

if __name__ == "__main__":
    main() 