import os
import sys
import numpy as np

try:
    from keras.models import load_model
    KERAS_AVAILABLE = True
except ImportError:
    KERAS_AVAILABLE = False
    print("Warning: TensorFlow/Keras not available. Hybrid agent will use logic AI only.")

try:
    from minesweeper import MinesweeperAI
    LOGIC_AI_AVAILABLE = True
except ImportError:
    LOGIC_AI_AVAILABLE = False
    print("Warning: Logic AI not available. Hybrid agent will use DQN only.")

class HybridAgentPygame:
    """
    Hybrid Logic-DQN Agent adapted to work with pygame minesweeper interface
    Combines logic AI reasoning with DQN learning for superior performance
    """
    
    def __init__(self, height=9, width=9, mines=10, model_path=None, logic_weight=0.9, epsilon=0.01):
        self.height = height
        self.width = width
        self.mines = mines
        self.ntiles = height * width
        self.logic_weight = logic_weight
        self.epsilon = epsilon
        self.model = None
        self.model_loaded = False
        self.logic_ai = None
        
        # Initialize Logic AI if available
        if LOGIC_AI_AVAILABLE:
            self.reset_logic_ai()
            print(f"✓ Logic AI initialized for {height}x{width} board")
        else:
            print("✗ Logic AI not available")
        
        # Load DQN model if Keras is available
        if KERAS_AVAILABLE:
            if model_path is None:
                # Default paths to hybrid model
                possible_paths = [
                    "v4_final.h5",
                    "DQN/models/v4_final.h5",
                    "../Minesweeper-AI-Reinforcement-Learning/DQN/models/v4_final.h5",
                    "Minesweeper-AI-Reinforcement-Learning/DQN/models/v4_final.h5"
                ]
                model_path = None
                for path in possible_paths:
                    if os.path.exists(path):
                        model_path = path
                        break
                
                if model_path is None:
                    model_path = "v4_final.h5"  # Fallback
            
            if os.path.exists(model_path):
                try:
                    self.model = load_model(model_path)
                    self.model_loaded = True
                    print(f"✓ Successfully loaded Hybrid model from {model_path}")
                    print(f"✓ Model input shape: {self.model.input_shape}")
                    print(f"✓ Expected board dimensions: {height}x{width}")
                except Exception as e:
                    try:
                        self.model = load_model(model_path, compile=False)
                        self.model_loaded = True
                        print(f"✓ Successfully loaded Hybrid model from {model_path} (compile=False)")
                        print(f"✓ Model input shape: {self.model.input_shape}")
                        print(f"✓ Expected board dimensions: {height}x{width}")
                    except Exception as e2:
                        print(f"✗ Error loading Hybrid model: {e}")
                        print(f"✗ Error loading Hybrid model (compile=False): {e2}")
                        print("→ Hybrid agent will fall back to logic AI only")
                        self.model = None
                        self.model_loaded = False
            else:
                print(f"✗ Model not found at {model_path}")
                print("→ Hybrid agent will fall back to logic AI only")
        else:
            print("→ Hybrid agent will use logic AI only (TensorFlow not available)")
        
        # Statistics
        self.logic_moves = 0
        self.dqn_moves = 0
        self.total_moves = 0
        
        print(f"🧠 Hybrid Logic-DQN Agent initialized!")
        print(f"   Logic guidance weight: {self.logic_weight}")
        print(f"   Logic AI available: {LOGIC_AI_AVAILABLE}")
        print(f"   DQN model loaded: {self.model_loaded}")
        
    def reset_logic_ai(self):
        """Reset the logic AI for a new game"""
        if LOGIC_AI_AVAILABLE:
            self.logic_ai = MinesweeperAI(height=self.height, width=self.width)
        else:
            self.logic_ai = None
    
    def get_state_representation(self, game, revealed, flags):
        """
        Convert pygame game state to enhanced state representation for hybrid model
        """
        # Get base state representation
        state = np.full((self.height, self.width), 'U', dtype='object')
        
        # Fill in revealed cells with their neighbor counts
        for (i, j) in revealed:
            if not game.is_mine((i, j)):
                state[i, j] = game.nearby_mines((i, j))
        
        # Convert 'U' to -1 and normalize
        state_im = state.copy()
        state_im[state_im == 'U'] = -1
        state_im = state_im.astype(np.int8) / 8.0
        state_im = state_im.astype(np.float16)
        
        return state_im
    
    def get_enhanced_state(self, base_state, game, revealed, flags):
        """Create enhanced 4-channel state with logic AI features"""
        enhanced_state = np.zeros((self.height, self.width, 4))
        enhanced_state[:, :, 0] = base_state
        
        if self.logic_ai is None:
            # Default values for missing logic AI
            enhanced_state[:, :, 1] = np.zeros((self.height, self.width))  # Mines
            enhanced_state[:, :, 2] = np.zeros((self.height, self.width))  # Safes  
            enhanced_state[:, :, 3] = np.ones((self.height, self.width)) * 0.5  # Uncertainty
            return enhanced_state
        
        # Create logic feature channels
        mines_channel = np.zeros((self.height, self.width))
        safes_channel = np.zeros((self.height, self.width))
        uncertainty_channel = np.ones((self.height, self.width)) * 0.5
        
        # Mark known mines
        for mine in self.logic_ai.mines:
            if 0 <= mine[0] < self.height and 0 <= mine[1] < self.width:
                mines_channel[mine] = 1.0
        
        # Mark known safes
        for safe in self.logic_ai.safes:
            if 0 <= safe[0] < self.height and 0 <= safe[1] < self.width:
                safes_channel[safe] = 1.0
                uncertainty_channel[safe] = 0.0
        
        # Mark revealed areas
        for move in self.logic_ai.moves_made:
            if 0 <= move[0] < self.height and 0 <= move[1] < self.width:
                uncertainty_channel[move] = 0.0
        
        # Assemble enhanced state
        enhanced_state[:, :, 1] = mines_channel
        enhanced_state[:, :, 2] = safes_channel
        enhanced_state[:, :, 3] = uncertainty_channel
        
        return enhanced_state
    
    def sync_logic_ai_with_game(self, game, revealed, flags):
        """Sync logic AI with current pygame game state"""
        if self.logic_ai is None:
            return
        
        # Update logic AI with all revealed cells
        for (i, j) in revealed:
            if (i, j) not in self.logic_ai.moves_made and not game.is_mine((i, j)):
                count = game.nearby_mines((i, j))
                self.logic_ai.add_knowledge((i, j), count)
    
    def get_logic_guided_action(self, game, revealed, flags):
        """Get action using hybrid logic+DQN approach"""
        self.total_moves += 1
        
        if self.logic_ai is None:
            return self.get_dqn_action(game, revealed, flags)
        
        # Sync logic AI with game state
        self.sync_logic_ai_with_game(game, revealed, flags)
        
        # Try logic AI safe move first
        safe_move = self.logic_ai.make_safe_move()
        if safe_move is not None:
            self.logic_moves += 1
            return safe_move, "logic_safe"
        
        # Consider logic AI random move
        random_move = None
        if np.random.random() < (1 - self.logic_weight):
            random_move = self.logic_ai.make_random_move()
        
        # Get DQN action
        dqn_action = self.get_dqn_action(game, revealed, flags)
        
        # Use logic random move sometimes
        if random_move is not None and np.random.random() < 0.3:
            self.logic_moves += 1
            return random_move, "logic_random"
        else:
            self.dqn_moves += 1
            return dqn_action, "dqn"
    
    def get_dqn_action(self, game, revealed, flags):
        """Get action using DQN with logic filtering"""
        if not self.model_loaded or self.model is None:
            return self._random_move(revealed, flags), "random"
        
        try:
            # Get base state
            base_state = self.get_state_representation(game, revealed, flags)
            
            # Create enhanced state for v4 models
            model_input_shape = self.model.input_shape
            if len(model_input_shape) == 4 and model_input_shape[3] == 4:
                # v4 hybrid model - use enhanced state
                enhanced_state = self.get_enhanced_state(base_state, game, revealed, flags)
                state_input = enhanced_state.reshape(1, self.height, self.width, 4)
            else:
                # Fallback to base state
                state_input = base_state.reshape(1, self.height, self.width, 1)
            
            # Get Q-values
            q_values = self.model.predict(state_input, verbose=0)[0]
            
            # Find valid moves
            board_flat = base_state.reshape(self.height * self.width)
            valid_moves = [i for i, x in enumerate(board_flat) if x == -0.125]
            
            if not valid_moves:
                return self._random_move(revealed, flags), "random"
            
            # Epsilon-greedy action selection
            if np.random.random() < self.epsilon:
                random_idx = np.random.choice(valid_moves)
                row = random_idx // self.width
                col = random_idx % self.width
                return (int(row), int(col)), "dqn_random"
            
            # Mask invalid moves
            masked_q_values = q_values.copy()
            for i in range(len(q_values)):
                if i not in valid_moves:
                    masked_q_values[i] = -float('inf')
            
            # Apply logic filtering if available
            if self.logic_ai is not None:
                for mine in self.logic_ai.mines:
                    mine_idx = mine[0] * self.width + mine[1]
                    if mine_idx < len(masked_q_values):
                        masked_q_values[mine_idx] = -float('inf')
            
            # Select best action
            best_linear_index = np.argmax(masked_q_values)
            best_row = best_linear_index // self.width
            best_col = best_linear_index % self.width
            
            return (int(best_row), int(best_col)), "dqn_exploit"
            
        except Exception as e:
            print(f"Error during hybrid prediction: {e}")
            print("Falling back to random move")
            return self._random_move(revealed, flags), "random"
    
    def _random_move(self, revealed, flags):
        """Make a random move among available cells"""
        available_moves = []
        for i in range(self.height):
            for j in range(self.width):
                if (i, j) not in revealed and (i, j) not in flags:
                    available_moves.append((i, j))
        
        if not available_moves:
            return None
            
        return available_moves[np.random.choice(len(available_moves))]
    
    def get_action(self, game, revealed, flags):
        """Main action selection method - returns (row, col) or None"""
        self.total_moves += 1
        
        if self.logic_ai is None:
            # Only DQN available
            action, _ = self.get_dqn_action(game, revealed, flags)
            self.dqn_moves += 1
            return action
        
        # Sync logic AI with game state
        self.sync_logic_ai_with_game(game, revealed, flags)
        
        # Try logic AI safe move first
        safe_move = self.logic_ai.make_safe_move()
        if safe_move is not None:
            self.logic_moves += 1
            return safe_move
        
        # Consider logic AI random move
        random_move = None
        if np.random.random() < (1 - self.logic_weight):
            random_move = self.logic_ai.make_random_move()
        
        # Get DQN action
        dqn_action, _ = self.get_dqn_action(game, revealed, flags)
        
        # Use logic random move sometimes
        if random_move is not None and np.random.random() < 0.3:
            self.logic_moves += 1
            return random_move
        else:
            self.dqn_moves += 1
            return dqn_action
    
    def add_knowledge(self, cell, count):
        """Compatibility method for interface consistency"""
        if self.logic_ai is not None:
            self.logic_ai.add_knowledge(cell, count)
    
    def reset(self):
        """Reset agent state for new game"""
        self.reset_logic_ai()
        # Reset statistics for this game
        self.logic_moves = 0
        self.dqn_moves = 0
        self.total_moves = 0
        
    def is_model_loaded(self):
        """Check if the hybrid model is successfully loaded"""
        return self.model_loaded
    
    def get_stats(self):
        """Get usage statistics"""
        if self.total_moves == 0:
            return {"logic_ratio": 0.0, "dqn_ratio": 0.0, "total_moves": 0}
        
        logic_ratio = self.logic_moves / self.total_moves
        dqn_ratio = self.dqn_moves / self.total_moves
        
        return {
            "logic_ratio": logic_ratio,
            "dqn_ratio": dqn_ratio,
            "logic_moves": self.logic_moves,
            "dqn_moves": self.dqn_moves,
            "total_moves": self.total_moves
        } 