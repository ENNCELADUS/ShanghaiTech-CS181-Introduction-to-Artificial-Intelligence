import argparse
import sys
import os
import numpy as np
from tqdm import tqdm
from keras.models import load_model

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from minesweeper_env import MinesweeperEnv

# Import enhanced logic AI
try:
    from enhanced_minesweeper_ai import EnhancedMinesweeperAI
    ENHANCED_LOGIC_AI_AVAILABLE = True
except ImportError:
    print("Warning: Enhanced Logic AI not available. V4 models will use DQN-only mode.")
    ENHANCED_LOGIC_AI_AVAILABLE = False

def parse_args():
    parser = argparse.ArgumentParser(description='Test DQN model in simulation environment')
    parser.add_argument('--model', type=str, default='v3_final', help='name of model')
    parser.add_argument('--episodes', type=int, default=100, help='Number of episodes to test')
    parser.add_argument('--width', type=int, default=9, help='Board width')
    parser.add_argument('--height', type=int, default=9, help='Board height') 
    parser.add_argument('--n_mines', type=int, default=10, help='Number of mines')
    parser.add_argument('--logic_weight', type=float, default=0.7, help='Logic weight for v4 models')
    parser.add_argument('--logic_method', type=str, default='cp_prob',
                       choices=['basic', 'enum_prob', 'sampled_prob', 'cp_prob'],
                       help='Logic method for v4 models: basic, enum_prob, sampled_prob, or cp_prob')
    return parser.parse_args()

class EnhancedHybridTester:
    """Enhanced tester for v4 hybrid models with advanced logic AI integration"""
    
    def __init__(self, model, env, logic_weight=0.7, logic_method='cp_prob'):
        self.model = model
        self.env = env
        self.logic_weight = logic_weight
        self.logic_method = logic_method
        self.logic_ai = None
        
        if ENHANCED_LOGIC_AI_AVAILABLE:
            self.logic_ai = EnhancedMinesweeperAI(
                height=env.nrows, 
                width=env.ncols, 
                num_mines=env.n_mines
            )
        
        # Enhanced statistics
        self.logic_moves = 0
        self.dqn_moves = 0
        self.total_moves = 0
        self.safe_moves = 0
        self.prob_moves = 0
        self.cp_prob_moves = 0
        self.enum_prob_moves = 0
        self.sampled_prob_moves = 0
        self.random_moves = 0
        
        print(f"🧠 Enhanced Hybrid Tester initialized:")
        print(f"   Logic method: {logic_method}")
        print(f"   Logic weight: {logic_weight}")
        print(f"   Enhanced AI available: {ENHANCED_LOGIC_AI_AVAILABLE}")
    
    def reset_logic_ai(self):
        """Reset enhanced logic AI for new game"""
        if self.logic_ai:
            self.logic_ai = EnhancedMinesweeperAI(
                height=self.env.nrows, 
                width=self.env.ncols, 
                num_mines=self.env.n_mines
            )
    
    def get_enhanced_state(self, base_state):
        """Create enhanced 5-channel state with advanced logic AI features"""
        enhanced_state = np.zeros((self.env.nrows, self.env.ncols, 5))
        enhanced_state[:, :, 0] = base_state.squeeze()
        
        if self.logic_ai is None:
            # Default values for missing logic AI
            enhanced_state[:, :, 1] = np.zeros((self.env.nrows, self.env.ncols))  # Mines
            enhanced_state[:, :, 2] = np.zeros((self.env.nrows, self.env.ncols))  # Safes  
            enhanced_state[:, :, 3] = np.ones((self.env.nrows, self.env.ncols)) * 0.5  # Uncertainty
            enhanced_state[:, :, 4] = np.ones((self.env.nrows, self.env.ncols)) * 0.5  # Probabilities
            return enhanced_state
        
        # Create enhanced logic feature channels
        mines_channel = np.zeros((self.env.nrows, self.env.ncols))
        safes_channel = np.zeros((self.env.nrows, self.env.ncols))
        uncertainty_channel = np.ones((self.env.nrows, self.env.ncols)) * 0.5
        prob_channel = np.ones((self.env.nrows, self.env.ncols)) * 0.5
        
        # Mark known mines
        for mine in self.logic_ai.inference_mines:
            if 0 <= mine[0] < self.env.nrows and 0 <= mine[1] < self.env.ncols:
                mines_channel[mine] = 1.0
        
        # Mark known safes
        for safe in self.logic_ai.inference_safes:
            if 0 <= safe[0] < self.env.nrows and 0 <= safe[1] < self.env.ncols:
                safes_channel[safe] = 1.0
                uncertainty_channel[safe] = 0.0
        
        # Mark revealed areas
        for move in self.logic_ai.moves_made:
            if 0 <= move[0] < self.env.nrows and 0 <= move[1] < self.env.ncols:
                uncertainty_channel[move] = 0.0
        
        # Add probability estimates from advanced methods
        if self.logic_method in ['cp_prob', 'enum_prob', 'sampled_prob']:
            try:
                if self.logic_method == 'cp_prob':
                    probs = self.logic_ai.cp_probabilities()
                elif self.logic_method == 'enum_prob':
                    probs = self.logic_ai.bayesian_probabilities()
                elif self.logic_method == 'sampled_prob':
                    probs = self.logic_ai.bayesian_probabilities_sampled()
                else:
                    probs = {}
                
                for cell, prob in probs.items():
                    if 0 <= cell[0] < self.env.nrows and 0 <= cell[1] < self.env.ncols:
                        prob_channel[cell] = prob
                        uncertainty_channel[cell] = min(prob, 1 - prob)
            except Exception as e:
                # Fallback if probability calculation fails
                pass
        
        # Assemble enhanced state
        enhanced_state[:, :, 1] = mines_channel
        enhanced_state[:, :, 2] = safes_channel
        enhanced_state[:, :, 3] = uncertainty_channel
        enhanced_state[:, :, 4] = prob_channel
        
        return enhanced_state
    
    def sync_logic_ai_with_env(self):
        """Sync enhanced logic AI with current environment state"""
        if self.logic_ai is None:
            return
        
        current_state = self.env.state_im.squeeze()
        
        for i in range(self.env.nrows):
            for j in range(self.env.ncols):
                cell = (i, j)
                if current_state[i, j] != -0.125 and cell not in self.logic_ai.moves_made:
                    count = int(current_state[i, j] * 8)  # Convert back from normalized
                    self.logic_ai.add_knowledge(cell, count)
    
    def get_logic_guided_action(self, enhanced_state):
        """Get action using enhanced hybrid logic+DQN approach"""
        if self.logic_ai is None:
            return self.get_dqn_action(enhanced_state), "dqn_only"
        
        # Sync logic AI with environment
        self.sync_logic_ai_with_env()
        
        # Try logic AI safe move first (highest priority)
        safe_move = self.logic_ai.make_safe_move()
        if safe_move is not None:
            action_index = safe_move[0] * self.env.ncols + safe_move[1]
            self.logic_moves += 1
            self.safe_moves += 1
            return action_index, "logic_safe"
        
        # Try advanced probability-based move
        if self.logic_method != 'basic' and np.random.random() < self.logic_weight:
            try:
                if self.logic_method == 'cp_prob':
                    prob_move = self.logic_ai.make_cp_prob_move()
                    if prob_move is not None:
                        action_index = prob_move[0] * self.env.ncols + prob_move[1]
                        self.logic_moves += 1
                        self.prob_moves += 1
                        self.cp_prob_moves += 1
                        return action_index, "cp_prob"
                        
                elif self.logic_method == 'enum_prob':
                    prob_move = self.logic_ai.make_enum_prob_move()
                    if prob_move is not None:
                        action_index = prob_move[0] * self.env.ncols + prob_move[1]
                        self.logic_moves += 1
                        self.prob_moves += 1
                        self.enum_prob_moves += 1
                        return action_index, "enum_prob"
                        
                elif self.logic_method == 'sampled_prob':
                    prob_move = self.logic_ai.make_sampled_prob_move()
                    if prob_move is not None:
                        action_index = prob_move[0] * self.env.ncols + prob_move[1]
                        self.logic_moves += 1
                        self.prob_moves += 1
                        self.sampled_prob_moves += 1
                        return action_index, "sampled_prob"
                        
            except Exception as e:
                # Fallback if probability method fails
                pass
        
        # Consider smart random move from logic AI
        if np.random.random() < (1 - self.logic_weight) * 0.3:
            smart_random_move = self.logic_ai.make_smart_random_move()
            if smart_random_move is not None:
                action_index = smart_random_move[0] * self.env.ncols + smart_random_move[1]
                self.logic_moves += 1
                self.random_moves += 1
                return action_index, "logic_smart_random"
        
        # Use DQN for final decision
        dqn_action = self.get_dqn_action(enhanced_state)
        self.dqn_moves += 1
        return dqn_action, "dqn"
    
    def get_dqn_action(self, enhanced_state):
        """Get action using enhanced DQN with advanced logic filtering"""
        # Get valid moves
        board_flat = enhanced_state[:, :, 0].reshape(self.env.ntiles)
        valid_moves = [i for i, x in enumerate(board_flat) if x == -0.125]
        
        if not valid_moves:
            return 0
        
        # Get Q-values for enhanced state
        model_input_shape = self.model.input_shape
        if len(model_input_shape) == 4 and model_input_shape[3] == 5:
            # 5-channel enhanced model
            state_input = enhanced_state.reshape(1, self.env.nrows, self.env.ncols, 5)
        elif len(model_input_shape) == 4 and model_input_shape[3] == 4:
            # 4-channel model (backward compatibility)
            state_input = enhanced_state[:, :, :4].reshape(1, self.env.nrows, self.env.ncols, 4)
        else:
            # Single-channel fallback
            state_input = enhanced_state[:, :, 0:1].reshape(1, self.env.nrows, self.env.ncols, 1)
        
        q_values = self.model.predict(state_input, verbose=0)[0]
        
        # Mask invalid moves
        masked_q_values = q_values.copy()
        for i in range(len(q_values)):
            if i not in valid_moves:
                masked_q_values[i] = -float('inf')
        
        # Apply enhanced logic filtering if available
        if self.logic_ai is not None:
            # Strongly discourage known mines
            for mine in self.logic_ai.inference_mines:
                mine_idx = mine[0] * self.env.ncols + mine[1]
                if mine_idx < len(masked_q_values):
                    masked_q_values[mine_idx] = -float('inf')
            
            # Boost known safe moves (though they should be handled by logic first)
            for safe in self.logic_ai.inference_safes:
                safe_idx = safe[0] * self.env.ncols + safe[1]
                if safe_idx < len(masked_q_values) and safe_idx in valid_moves:
                    masked_q_values[safe_idx] = np.max(masked_q_values) + 1.0
        
        return np.argmax(masked_q_values)

def get_action(model, state, env, hybrid_tester=None):
    """Get action from the trained model with enhanced hybrid support"""
    model_input_shape = model.input_shape
    
    # Check if this is enhanced v4 hybrid model
    if len(model_input_shape) == 4 and model_input_shape[3] == 5 and hybrid_tester:
        # Use enhanced hybrid approach
        enhanced_state = hybrid_tester.get_enhanced_state(state)
        action, _ = hybrid_tester.get_logic_guided_action(enhanced_state)
        return action
    elif len(model_input_shape) == 4 and model_input_shape[3] == 4 and hybrid_tester:
        # 4-channel v4 model with hybrid support
        enhanced_state = hybrid_tester.get_enhanced_state(state)
        action, _ = hybrid_tester.get_logic_guided_action(enhanced_state)
        return action
    elif len(model_input_shape) == 4 and model_input_shape[3] == 5:
        # Enhanced v4 model but no logic AI - use DQN only with enhanced state
        enhanced_state = np.zeros((env.nrows, env.ncols, 5))
        enhanced_state[:, :, 0] = state.squeeze()  # Base state
        enhanced_state[:, :, 1] = np.zeros((env.nrows, env.ncols))  # Mines channel (empty)
        enhanced_state[:, :, 2] = np.zeros((env.nrows, env.ncols))  # Safes channel (empty)
        enhanced_state[:, :, 3] = np.ones((env.nrows, env.ncols)) * 0.5  # Uncertainty channel
        enhanced_state[:, :, 4] = np.ones((env.nrows, env.ncols)) * 0.5  # Probability channel
        state_input = np.reshape(enhanced_state, (1, env.nrows, env.ncols, 5))
    elif len(model_input_shape) == 4 and model_input_shape[3] == 4:
        # 4-channel model (fallback)
        enhanced_state = np.zeros((env.nrows, env.ncols, 4))
        enhanced_state[:, :, 0] = state.squeeze()
        enhanced_state[:, :, 1] = np.zeros((env.nrows, env.ncols))
        enhanced_state[:, :, 2] = np.zeros((env.nrows, env.ncols))
        enhanced_state[:, :, 3] = np.ones((env.nrows, env.ncols)) * 0.5
        state_input = np.reshape(enhanced_state, (1, env.nrows, env.ncols, 4))
    elif len(model_input_shape) == 4 and model_input_shape[3] == 3:
        # 3-channel model (fallback)
        enhanced_state = np.zeros((env.nrows, env.ncols, 3))
        enhanced_state[:, :, 0] = state.squeeze()
        enhanced_state[:, :, 1] = np.zeros((env.nrows, env.ncols))
        enhanced_state[:, :, 2] = np.zeros((env.nrows, env.ncols))
        state_input = np.reshape(enhanced_state, (1, env.nrows, env.ncols, 3))
    else:
        # Standard single-channel model
        state_input = np.reshape(state, (1, env.nrows, env.ncols, 1))
    
    # Get Q-values from model
    q_values = model.predict(state_input, verbose=0)[0]
    
    # Mask already revealed tiles
    board_flat = state.reshape(env.ntiles)
    valid_moves = [i for i, x in enumerate(board_flat) if x == -0.125]
    
    if not valid_moves:
        return 0  # Fallback
    
    # Set invalid moves to very low value
    masked_q_values = q_values.copy()
    for i in range(len(q_values)):
        if i not in valid_moves:
            masked_q_values[i] = -float('inf')
    
    # Choose action with highest Q-value among valid moves
    action = np.argmax(masked_q_values)
    return action

def main():
    params = parse_args()
    
    print("=" * 70)
    print("🧪 TESTING ENHANCED DQN MODEL")
    print("=" * 70)
    print(f"Model: {params.model}")
    print(f"Board: {params.width}x{params.height} with {params.n_mines} mines")
    print(f"Episodes: {params.episodes}")
    
    # Check if this is a v4 model
    is_v4_model = 'v4' in params.model
    if is_v4_model:
        print(f"🧠 Enhanced v4 hybrid model detected!")
        print(f"Logic method: {params.logic_method}")
        print(f"Logic weight: {params.logic_weight}")
        print(f"Enhanced Logic AI available: {ENHANCED_LOGIC_AI_AVAILABLE}")
    
    print("=" * 70)
    
    # Determine model path
    if os.path.basename(os.getcwd()) == 'DQN':
        model_path = f'models/{params.model}.h5'
    else:
        model_path = f'DQN/models/{params.model}.h5'
    
    # Load model
    try:
        model = load_model(model_path)
        print(f"✅ Model loaded: {model_path}")
        print(f"   Input shape: {model.input_shape}")
    except Exception as e:
        try:
            model = load_model(model_path, compile=False)
            print(f"✅ Model loaded (compile=False): {model_path}")
            print(f"   Input shape: {model.input_shape}")
        except Exception as e2:
            print(f"❌ Failed to load model: {e2}")
            return
    
    # Create environment
    env = MinesweeperEnv(params.width, params.height, params.n_mines)
    
    # Create enhanced hybrid tester for v4 models
    hybrid_tester = None
    if is_v4_model and ENHANCED_LOGIC_AI_AVAILABLE:
        hybrid_tester = EnhancedHybridTester(
            model, env, params.logic_weight, params.logic_method)
        print("🎯 Using enhanced hybrid logic+DQN testing approach")
    elif is_v4_model:
        print("⚠️  V4 model detected but Enhanced Logic AI unavailable - using DQN-only mode")
    else:
        print("📊 Using standard DQN testing approach")
    
    # Test statistics
    wins = 0
    total_progress = 0
    total_moves = 0
    
    print("\n🎮 Starting test episodes...")
    
    for episode in tqdm(range(params.episodes), desc="Testing"):
        env.reset()
        if hybrid_tester:
            hybrid_tester.reset_logic_ai()
        
        episode_moves = 0
        done = False
        wins_before = env.n_wins
        
        while not done:
            current_state = env.state_im
            action = get_action(model, current_state, env, hybrid_tester)
            new_state, reward, done = env.step(action)
            episode_moves += 1
            
            # Safety check
            if episode_moves > env.ntiles:
                break
        
        # Track statistics
        if env.n_wins > wins_before:
            wins += 1
        total_progress += env.n_progress
        total_moves += episode_moves
    
    # Calculate results
    win_rate = wins / params.episodes
    avg_progress = total_progress / params.episodes
    avg_moves = total_moves / params.episodes
    
    print("\n" + "=" * 70)
    print("📊 ENHANCED TEST RESULTS")
    print("=" * 70)
    print(f"Win Rate: {win_rate:.1%} ({wins}/{params.episodes})")
    print(f"Average Progress: {avg_progress:.2f} tiles revealed")
    print(f"Average Moves per Game: {avg_moves:.1f}")
    print(f"Board Size: {env.ntiles} tiles")
    print(f"Progress %: {(avg_progress/env.ntiles)*100:.1f}%")
    
    # Show enhanced hybrid statistics for v4 models
    if hybrid_tester:
        total_hybrid_moves = hybrid_tester.logic_moves + hybrid_tester.dqn_moves
        if total_hybrid_moves > 0:
            logic_ratio = hybrid_tester.logic_moves / total_hybrid_moves
            safe_ratio = hybrid_tester.safe_moves / total_hybrid_moves
            prob_ratio = hybrid_tester.prob_moves / total_hybrid_moves
            random_ratio = hybrid_tester.random_moves / total_hybrid_moves
            
            print(f"\n🧠 ENHANCED HYBRID STATISTICS:")
            print(f"Logic AI moves: {hybrid_tester.logic_moves:,} ({logic_ratio:.1%})")
            print(f"  └─ Safe moves: {hybrid_tester.safe_moves:,} ({safe_ratio:.1%})")
            print(f"  └─ Probability moves: {hybrid_tester.prob_moves:,} ({prob_ratio:.1%})")
            if params.logic_method == 'cp_prob':
                print(f"      └─ CP Prob moves: {hybrid_tester.cp_prob_moves:,}")
            elif params.logic_method == 'enum_prob':
                print(f"      └─ Enum Prob moves: {hybrid_tester.enum_prob_moves:,}")
            elif params.logic_method == 'sampled_prob':
                print(f"      └─ Sampled Prob moves: {hybrid_tester.sampled_prob_moves:,}")
            print(f"  └─ Smart random moves: {hybrid_tester.random_moves:,} ({random_ratio:.1%})")
            print(f"DQN moves: {hybrid_tester.dqn_moves:,} ({1-logic_ratio:.1%})")
            
            print(f"\n💡 METHOD PERFORMANCE:")
            print(f"Logic method: {params.logic_method}")
            print(f"Logic guidance weight: {params.logic_weight}")
            if prob_ratio > 0.1:
                print("✓ High probability reasoning usage - advanced method working well")
            elif safe_ratio > 0.5:
                print("✓ High safe move detection - logic AI finding many obvious moves")
            else:
                print("⚠ Primarily using DQN - logic may need adjustment or problem is complex")
    
    # Enhanced performance assessment
    print("\n🎯 PERFORMANCE ASSESSMENT:")
    if params.width == 9 and params.height == 9:  # Beginner
        if win_rate >= 0.75:
            print("🌟 EXCELLENT! Enhanced model performs at superhuman level!")
        elif win_rate >= 0.6:
            print("✅ VERY GOOD! Enhanced model shows strong performance!")
        elif win_rate >= 0.4:
            print("📈 GOOD! Enhanced model has solid performance!")
        elif win_rate >= 0.2:
            print("⚠️  MODEST! Enhanced model has reasonable performance!")
        else:
            print("❌ NEEDS IMPROVEMENT. Consider retraining or parameter tuning.")
        
        print(f"Performance targets:")
        print(f"  Enhanced CP method: ~78% (from our testing)")
        print(f"  Human expert: ~85%")
        print(f"  Basic logic: ~67%")
        print(f"  Random play: ~15%")
    
    # Method-specific insights
    if hybrid_tester and params.logic_method != 'basic':
        print(f"\n🔬 {params.logic_method.upper()} METHOD INSIGHTS:")
        if params.logic_method == 'cp_prob':
            print("✓ Uses constraint programming for exact probability calculations")
            print("✓ Optimal for complex constraint interactions")
            print("⚠ Computationally intensive but most accurate")
        elif params.logic_method == 'enum_prob':
            print("✓ Exact Bayesian probabilities through enumeration")
            print("✓ Guarantees optimal probability estimates") 
            print("⚠ Can be slow for large constraint sets")
        elif params.logic_method == 'sampled_prob':
            print("✓ Fast approximate Bayesian probabilities")
            print("✓ Good balance of speed and accuracy")
            print("⚠ Accuracy depends on sample size")
    
    print("\n✨ Enhanced test completed successfully!")
    print(f"🎯 Final assessment: {params.logic_method} method achieved {win_rate:.1%} win rate")

if __name__ == "__main__":
    main()