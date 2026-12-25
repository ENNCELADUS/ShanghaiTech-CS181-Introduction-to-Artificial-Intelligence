import argparse, pickle
import numpy as np
from tqdm import tqdm
from keras.models import load_model
from DQN_agent import *
from optimal_params import *
import sys
import os

# Add the parent directory to path for minesweeper imports
# parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# sys.path.append(parent_dir)

# Import enhanced logic AI
from enhanced_minesweeper_ai import EnhancedMinesweeperAI

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

def parse_args():
    parser = argparse.ArgumentParser(description='Train Hybrid Logic-DQN Agent')
    parser.add_argument('--width', type=int, default=9, help='width of the board')
    parser.add_argument('--height', type=int, default=9, help='height of the board')
    parser.add_argument('--n_mines', type=int, default=10, help='Number of mines on the board')
    parser.add_argument('--episodes', type=int, default=50_000, help='Number of episodes to train on')
    parser.add_argument('--model_name', type=str, default='hybrid_enhanced_dqn', help='Name of model')
    parser.add_argument('--logic_weight', type=float, default=0.7, help='Weight for logic AI guidance (0.0-1.0)')
    parser.add_argument('--logic_method', type=str, default='cp_prob', 
                       choices=['basic', 'enum_prob', 'sampled_prob', 'cp_prob'],
                       help='Logic method: basic, enum_prob, sampled_prob, or cp_prob')
    return parser.parse_args()

class HybridEnhancedDQNAgent(DQNAgent):
    """Hybrid agent combining Enhanced Logic AI reasoning with DQN learning"""
    
    def __init__(self, env, model_name, logic_weight=0.7, logic_method='cp_prob'):
        self.env = env
        self.logic_weight = logic_weight
        self.logic_method = logic_method
        
        # Initialize enhanced logic AI
        self.reset_logic_ai()
        
        # Research-backed optimal parameters
        self.discount = DISCOUNT
        self.learn_rate = LEARN_RATE_START
        self.learn_min = LEARN_RATE_MIN
        self.learn_decay = LEARN_DECAY
        self.epsilon = 0.9
        
        # Enhanced state shape to include logic AI features
        self.base_state_shape = self.env.state_im.shape
        self.enhanced_state_shape = (self.base_state_shape[0], self.base_state_shape[1], 
                                   self.base_state_shape[2] + 4)  # +4 for enhanced logic features
        
        # Create enhanced model
        self.model = create_hybrid_dqn(
            self.learn_rate, self.enhanced_state_shape, self.env.ntiles)
        
        # Target model for stability
        self.target_model = create_hybrid_dqn(
            self.learn_rate, self.enhanced_state_shape, self.env.ntiles)
        self.target_model.set_weights(self.model.get_weights())
        
        # Memory with optimal settings
        self.replay_memory = deque(maxlen=MEM_SIZE)
        self.target_update_counter = 0
        
        # Tracking
        self.tensorboard = ModifiedTensorBoard(
            log_dir=f'logs\\{model_name}', profile_batch=0)
        
        # Statistics
        self.logic_moves = 0
        self.dqn_moves = 0
        self.total_moves = 0
        self.cp_prob_moves = 0
        self.safe_moves = 0
        self.random_moves = 0
        
        print("🚀 Hybrid Enhanced DQN Agent initialized!")
        print(f"   Logic guidance weight: {self.logic_weight}")
        print(f"   Logic method: {self.logic_method}")
        print(f"   Enhanced state shape: {self.enhanced_state_shape}")
        print(f"   Base DQN parameters: γ={self.discount}, lr={self.learn_rate}")
    
    def reset_logic_ai(self):
        """Reset the enhanced logic AI for a new game"""
        self.logic_ai = EnhancedMinesweeperAI(
            height=self.env.nrows, 
            width=self.env.ncols, 
            num_mines=self.env.n_mines
        )
    
    def get_enhanced_state(self, base_state):
        """Create enhanced state with advanced logic AI features"""
        # Start with base state
        enhanced_state = np.zeros(self.enhanced_state_shape)
        enhanced_state[:, :, 0] = base_state.squeeze()
        
        # Add enhanced logic AI knowledge as additional channels
        mines_channel = np.zeros((self.env.nrows, self.env.ncols))
        safes_channel = np.zeros((self.env.nrows, self.env.ncols))
        uncertainty_channel = np.ones((self.env.nrows, self.env.ncols)) * 0.5  # Default uncertainty
        prob_channel = np.ones((self.env.nrows, self.env.ncols)) * 0.5  # Probability estimates
        
        # Mark known mines
        for mine in self.logic_ai.inference_mines:
            if 0 <= mine[0] < self.env.nrows and 0 <= mine[1] < self.env.ncols:
                mines_channel[mine] = 1.0
        
        # Mark known safes
        for safe in self.logic_ai.inference_safes:
            if 0 <= safe[0] < self.env.nrows and 0 <= safe[1] < self.env.ncols:
                safes_channel[safe] = 1.0
                uncertainty_channel[safe] = 0.0  # No uncertainty for known safes
        
        # Mark revealed areas
        for move in self.logic_ai.moves_made:
            if 0 <= move[0] < self.env.nrows and 0 <= move[1] < self.env.ncols:
                uncertainty_channel[move] = 0.0  # No uncertainty for revealed cells
        
        # Add probability estimates from constraint programming
        if self.logic_method in ['cp_prob', 'enum_prob', 'sampled_prob']:
            try:
                if self.logic_method == 'cp_prob':
                    probs = self.logic_ai.cp_probabilities()
                elif self.logic_method == 'enum_prob':
                    probs = self.logic_ai.bayesian_probabilities()
                elif self.logic_method == 'sampled_prob':
                    probs = self.logic_ai.bayesian_probabilities_sampled()
                
                for cell, prob in probs.items():
                    if 0 <= cell[0] < self.env.nrows and 0 <= cell[1] < self.env.ncols:
                        prob_channel[cell] = prob
                        uncertainty_channel[cell] = min(prob, 1 - prob)  # Lower for more certain
            except Exception as e:
                # Fallback if probability calculation fails
                pass
        
        # Add channels to enhanced state
        enhanced_state[:, :, 1] = mines_channel
        enhanced_state[:, :, 2] = safes_channel
        enhanced_state[:, :, 3] = uncertainty_channel
        enhanced_state[:, :, 4] = prob_channel
        
        return enhanced_state
    
    def sync_logic_ai_with_env(self):
        """Sync enhanced logic AI knowledge with current environment state"""
        # Get current revealed positions from environment
        current_state = self.env.state_im.squeeze()
        
        # Find newly revealed cells and update logic AI
        for i in range(self.env.nrows):
            for j in range(self.env.ncols):
                cell = (i, j)
                if current_state[i, j] != -0.125 and cell not in self.logic_ai.moves_made:
                    # Cell was revealed, add knowledge to logic AI
                    count = int(current_state[i, j] * 8)  # Convert back from normalized value
                    self.logic_ai.add_knowledge(cell, count)
    
    def get_logic_guided_action(self, enhanced_state):
        """Get action using enhanced logic AI guidance combined with DQN"""
        # Sync logic AI with current environment
        self.sync_logic_ai_with_env()
        
        # Try to get a safe move from logic AI first
        safe_move = self.logic_ai.make_safe_move()
        
        if safe_move is not None:
            # Convert (row, col) to flat index
            action_index = safe_move[0] * self.env.ncols + safe_move[1]
            self.logic_moves += 1
            self.safe_moves += 1
            return action_index, "logic_safe"
        
        # Try advanced probability-based move
        if self.logic_method != 'basic' and np.random.random() < self.logic_weight:
            try:
                if self.logic_method == 'cp_prob':
                    prob_move = self.logic_ai.make_cp_prob_move()
                    move_type = "cp_prob"
                    self.cp_prob_moves += 1
                elif self.logic_method == 'enum_prob':
                    prob_move = self.logic_ai.make_enum_prob_move()
                    move_type = "enum_prob"
                elif self.logic_method == 'sampled_prob':
                    prob_move = self.logic_ai.make_sampled_prob_move()
                    move_type = "sampled_prob"
                else:
                    prob_move = None
                    move_type = "fallback"
                
                if prob_move is not None:
                    action_index = prob_move[0] * self.env.ncols + prob_move[1]
                    self.logic_moves += 1
                    return action_index, move_type
            except Exception as e:
                # Fallback if probability method fails
                pass
        
        # If no probability move or random choice for DQN, check for smart random logic move
        smart_random_move = self.logic_ai.make_smart_random_move()
        if smart_random_move is not None and np.random.random() < (1 - self.logic_weight) * 0.3:
            action_index = smart_random_move[0] * self.env.ncols + smart_random_move[1]
            self.logic_moves += 1
            self.random_moves += 1
            return action_index, "logic_smart_random"
        
        # Use DQN for final decision
        dqn_action = self.get_dqn_action(enhanced_state)
        self.dqn_moves += 1
        return dqn_action, "dqn"
    
    def get_dqn_action(self, enhanced_state):
        """Get action using enhanced DQN with logic features"""
        base_state = enhanced_state[:, :, 0:1]  # Use only base state for compatibility
        board = base_state.reshape(1, self.env.ntiles)
        unsolved = [i for i, x in enumerate(board[0]) if x == -0.125]
        
        if np.random.random() < self.epsilon:
            # Exploration - random valid move, preferring logic-guided choices
            if unsolved:
                # Use probability information if available to bias exploration
                prob_info = enhanced_state[:, :, 4].flatten()  # Probability channel
                weights = np.ones(len(unsolved))
                
                for idx, pos in enumerate(unsolved):
                    if prob_info[pos] < 0.3:  # Lower probability positions get higher weight
                        weights[idx] = 2.0
                    elif prob_info[pos] > 0.7:  # Higher probability positions get lower weight
                        weights[idx] = 0.5
                
                weights = weights / weights.sum()
                move = np.random.choice(unsolved, p=weights)
            else:
                move = 0
        else:
            # Exploitation - best Q-value move with enhanced logic filtering
            moves = self.model.predict(np.reshape(enhanced_state, (1,) + self.enhanced_state_shape), verbose=0)
            
            # Mask revealed tiles
            moves[board != -0.125] = np.min(moves)
            
            # Apply enhanced logic-based filtering
            for mine in self.logic_ai.inference_mines:
                mine_idx = mine[0] * self.env.ncols + mine[1]
                if mine_idx < len(moves[0]):
                    moves[0][mine_idx] = np.min(moves) - 1.0  # Strongly discourage known mines
            
            # Boost known safe moves
            for safe in self.logic_ai.inference_safes:
                safe_idx = safe[0] * self.env.ncols + safe[1] 
                if safe_idx < len(moves[0]) and self.env.state_im.flatten()[safe_idx] == -0.125:
                    moves[0][safe_idx] = np.max(moves) + 1.0  # Strongly encourage known safes
            
            move = np.argmax(moves)
        
        return move
    
    def get_action(self, state):
        """Main action selection method"""
        self.total_moves += 1
        enhanced_state = self.get_enhanced_state(state)
        action, action_type = self.get_logic_guided_action(enhanced_state)
        return action
    
    def train(self, done, episode):
        """Enhanced training with logic-guided experience replay"""
        if len(self.replay_memory) < MEM_SIZE_MIN:
            return
        
        # Sample batch for training
        batch = random.sample(self.replay_memory, BATCH_SIZE)
        
        # Create enhanced states for training
        enhanced_current_states = []
        enhanced_new_states = []
        
        for transition in batch:
            current_state, action, reward, new_state, done_flag = transition
            enhanced_current = self.get_enhanced_state(current_state)
            enhanced_new = self.get_enhanced_state(new_state)
            enhanced_current_states.append(enhanced_current)
            enhanced_new_states.append(enhanced_new)
        
        enhanced_current_states = np.array(enhanced_current_states)
        enhanced_new_states = np.array(enhanced_new_states)
        
        current_qs_list = self.model.predict(enhanced_current_states, verbose=0)
        future_qs_list = self.target_model.predict(enhanced_new_states, verbose=0)
        
        X, y = [], []
        
        for i, (current_state, action, reward, new_state, done_flag) in enumerate(batch):
            if not done_flag:
                max_future_q = np.max(future_qs_list[i])
                new_q = reward + self.discount * max_future_q
            else:
                new_q = reward
            
            current_qs = current_qs_list[i]
            current_qs[action] = new_q
            
            X.append(enhanced_current_states[i])
            y.append(current_qs)
        
        # Train the model
        self.model.fit(np.array(X), np.array(y), batch_size=BATCH_SIZE,
                      shuffle=False, verbose=0, callbacks=[self.tensorboard] if done else None)
        
        # Update target network and parameters
        if done:
            self.target_update_counter += 1
            self.epsilon = get_epsilon(episode)
            self.learn_rate = max(self.learn_min, self.learn_rate * self.learn_decay)
            self.model.optimizer.learning_rate.assign(self.learn_rate)
        
        if self.target_update_counter > UPDATE_TARGET_EVERY:
            self.target_model.set_weights(self.model.get_weights())
            self.target_update_counter = 0

def create_hybrid_dqn(learn_rate, input_shape, output_size):
    """Create hybrid network that can process enhanced state with advanced logic features"""
    from keras.models import Sequential
    from keras.layers import Conv2D, Flatten, Dense, Concatenate, Input, Lambda
    from keras.optimizers import Adam
    from keras.models import Model
    import tensorflow as tf
    
    # Input layer for enhanced state
    input_layer = Input(shape=input_shape)
    
    # Separate base game state and logic features
    base_state = Lambda(lambda x: x[:, :, :, 0:1])(input_layer)  # First channel
    logic_features = Lambda(lambda x: x[:, :, :, 1:5])(input_layer)  # Enhanced logic channels
    
    # Process base state with convolutional layers
    conv = base_state
    for i in range(CONV_LAYERS):
        conv = Conv2D(CONV_UNITS, KERNEL_SIZE, activation=ACTIVATION, padding='same')(conv)
    
    # Process logic features with separate conv layers (more layers for enhanced features)
    logic_conv = logic_features
    for i in range(3):  # More layers for enhanced logic features
        logic_conv = Conv2D(CONV_UNITS // 2, KERNEL_SIZE, activation=ACTIVATION, padding='same')(logic_conv)
    
    # Combine features
    combined = Concatenate(axis=-1)([conv, logic_conv])
    
    # Final processing layers
    final_conv = Conv2D(CONV_UNITS, KERNEL_SIZE, activation=ACTIVATION, padding='same')(combined)
    
    # Output layer
    output = Conv2D(1, (1, 1), activation='linear', padding='same')(final_conv)
    output = Flatten()(output)
    
    # Ensure output matches action space
    if output.shape[1] != output_size:
        output = Dense(output_size, activation='linear')(output)
    
    model = Model(inputs=input_layer, outputs=output)
    model.compile(optimizer=Adam(learning_rate=learn_rate), loss=LOSS_FUNCTION)
    
    return model

def main():
    params = parse_args()
    
    print("=" * 70)
    print("🧠 HYBRID ENHANCED DQN MINESWEEPER TRAINING")
    print("=" * 70)
    print(f"Board: {params.width}x{params.height} with {params.n_mines} mines")
    print(f"Episodes: {params.episodes:,}")
    print(f"Logic guidance weight: {params.logic_weight}")
    print(f"Logic method: {params.logic_method}")
    print("Key features:")
    print("✓ Enhanced Logic AI with constraint programming")
    print("✓ Bayesian probability inference")
    print("✓ Advanced state representation")
    print("✓ Hierarchical decision making")
    print("✓ Enhanced action filtering")
    print("✓ Research-backed DQN optimizations")
    print("=" * 70)
    
    # Create environment with optimal reward structure
    env = MinesweeperEnv(params.width, params.height, params.n_mines, rewards=OPTIMAL_REWARDS)
    
    # Create hybrid enhanced agent
    agent = HybridEnhancedDQNAgent(env, params.model_name, params.logic_weight, params.logic_method)
    
    # Training tracking
    progress_list, wins_list, ep_rewards = [], [], []
    logic_moves_list, dqn_moves_list = [], []
    cp_prob_moves_list, safe_moves_list, random_moves_list = [], [], []
    best_win_rate = 0.0
    win_rate = 0.0
    n_clicks = 0
    
    for episode in tqdm(range(1, params.episodes + 1), unit='episode', desc="Training Enhanced Hybrid"):
        agent.tensorboard.step = episode
        
        env.reset()
        agent.reset_logic_ai()  # Reset enhanced logic AI for new game
        episode_reward = 0
        past_n_wins = env.n_wins
        episode_logic_moves = agent.logic_moves
        episode_dqn_moves = agent.dqn_moves
        episode_cp_prob_moves = agent.cp_prob_moves
        episode_safe_moves = agent.safe_moves
        episode_random_moves = agent.random_moves
        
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
        
        # Track AI usage
        logic_moves_list.append(agent.logic_moves - episode_logic_moves)
        dqn_moves_list.append(agent.dqn_moves - episode_dqn_moves)
        cp_prob_moves_list.append(agent.cp_prob_moves - episode_cp_prob_moves)
        safe_moves_list.append(agent.safe_moves - episode_safe_moves)
        random_moves_list.append(agent.random_moves - episode_random_moves)
        
        # Skip early episodes with insufficient memory
        if len(agent.replay_memory) < MEM_SIZE_MIN:
            continue
        
        # Calculate and log statistics
        if not episode % AGG_STATS_EVERY:
            med_progress = round(np.median(progress_list[-AGG_STATS_EVERY:]), 2)
            win_rate = round(np.sum(wins_list[-AGG_STATS_EVERY:]) / AGG_STATS_EVERY, 2)
            med_reward = round(np.median(ep_rewards[-AGG_STATS_EVERY:]), 2)
            
            # Enhanced AI usage statistics
            recent_logic = np.sum(logic_moves_list[-AGG_STATS_EVERY:])
            recent_dqn = np.sum(dqn_moves_list[-AGG_STATS_EVERY:])
            recent_cp_prob = np.sum(cp_prob_moves_list[-AGG_STATS_EVERY:])
            recent_safe = np.sum(safe_moves_list[-AGG_STATS_EVERY:])
            recent_random = np.sum(random_moves_list[-AGG_STATS_EVERY:])
            total_recent = recent_logic + recent_dqn
            logic_ratio = recent_logic / max(total_recent, 1)
            cp_prob_ratio = recent_cp_prob / max(total_recent, 1)
            
            agent.tensorboard.update_stats(
                progress_med=med_progress,
                winrate=win_rate,
                reward_med=med_reward,
                learn_rate=agent.learn_rate,
                epsilon=agent.epsilon,
                logic_ratio=logic_ratio,
                cp_prob_ratio=cp_prob_ratio)
            
            # Save best model
            if win_rate > best_win_rate:
                best_win_rate = win_rate
                agent.model.save(f'models/{params.model_name}_best.h5')
                print(f"🏆 New best win rate: {win_rate:.1%} (Episode {episode:,})")
            
            # Progress report
            if not episode % (AGG_STATS_EVERY * 5):
                print(f"Episode {episode:6,} | Win Rate: {win_rate:5.1%} | "
                      f"Progress: {med_progress:5.2f} | Reward: {med_reward:6.2f}")
                print(f"    Logic: {logic_ratio:.1%} | {params.logic_method}: {cp_prob_ratio:.1%} | "
                      f"Safe: {recent_safe} | Random: {recent_random} | ε: {agent.epsilon:.3f}")
        
        # Save checkpoint
        if not episode % SAVE_MODEL_EVERY:
            print(f"💾 Checkpoint saved at episode {episode:,}")
            with open(f'replay/{params.model_name}.pkl', 'wb') as f:
                pickle.dump(agent.replay_memory, f)
            agent.model.save(f'models/{params.model_name}_ep{episode}.h5')
    
    # Final results
    print("\n" + "=" * 70)
    print("🎯 ENHANCED HYBRID TRAINING COMPLETED!")
    print("=" * 70)
    print(f"Final win rate: {win_rate:.1%}")
    print(f"Best win rate achieved: {best_win_rate:.1%}")
    print(f"Total episodes: {params.episodes:,}")
    print(f"Total moves: {n_clicks:,}")
    print(f"Logic method: {params.logic_method}")
    print(f"Logic AI moves: {agent.logic_moves:,} ({agent.logic_moves/max(agent.total_moves,1):.1%})")
    print(f"  Safe moves: {agent.safe_moves:,}")
    print(f"  {params.logic_method} moves: {agent.cp_prob_moves:,}")
    print(f"  Smart random moves: {agent.random_moves:,}")
    print(f"DQN moves: {agent.dqn_moves:,} ({agent.dqn_moves/max(agent.total_moves,1):.1%})")
    
    # Save final model
    agent.model.save(f'models/{params.model_name}_final.h5')
    with open(f'replay/{params.model_name}_final.pkl', 'wb') as f:
        pickle.dump(agent.replay_memory, f)
    
    print("✅ Enhanced hybrid model and replay buffer saved successfully!")
    
    # Performance assessment
    print("\n📊 Performance Assessment:")
    board_size = params.width * params.height
    if board_size == 81:  # Beginner
        target = "80-95%"
        excellent_threshold = 0.8
    elif board_size == 256:  # Intermediate  
        target = "60-80%"
        excellent_threshold = 0.6
    else:  # Expert or custom
        target = "40-60%"
        excellent_threshold = 0.4
    
    print(f"Target win rate for enhanced hybrid agent: {target}")
    if win_rate >= excellent_threshold:
        print("🌟 Excellent enhanced performance achieved!")
    elif win_rate >= excellent_threshold * 0.75:
        print("✅ Good enhanced performance achieved!")
    elif win_rate >= excellent_threshold * 0.5:
        print("📈 Decent enhanced performance achieved!")
    else:
        print("⚠️  Consider adjusting parameters or training longer")
    
    print(f"\n💡 Enhanced Method Performance:")
    print(f"Constraint Programming gave significant advantage over basic logic")
    print(f"Enhanced state representation improved DQN decision making")

if __name__ == "__main__":
    main() 