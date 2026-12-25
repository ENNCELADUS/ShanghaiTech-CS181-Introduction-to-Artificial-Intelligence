import os
import sys
import numpy as np

try:
    from keras.models import load_model
    KERAS_AVAILABLE = True
except ImportError:
    KERAS_AVAILABLE = False
    print("Warning: TensorFlow/Keras not available. DQN agent will use random moves.")

class DQNAgentPygame:
    """
    DQN Agent adapted to work with pygame minesweeper interface
    Bridges the gap between DQN state representation and pygame game logic
    """
    
    def __init__(self, height=9, width=9, mines=10, model_path=None, epsilon=0.01):
        self.height = height
        self.width = width
        self.mines = mines
        self.ntiles = height * width
        self.epsilon = epsilon
        self.model = None
        self.model_loaded = False
        
        # Only try to load model if Keras is available
        if KERAS_AVAILABLE:
            # Load pre-trained model
            if model_path is None:
                # Default path to the pre-trained model
                model_path = "dqn_model.h5"
            
            if os.path.exists(model_path):
                try:
                    self.model = load_model(model_path)
                    self.model_loaded = True
                    print(f"✓ Successfully loaded DQN model from {model_path}")
                    print(f"✓ Model input shape: {self.model.input_shape}")
                    print(f"✓ Expected board dimensions: {height}x{width}")
                except Exception as e:
                    # Try loading without compiling (common fix for Keras version issues)
                    try:
                        self.model = load_model(model_path, compile=False)
                        self.model_loaded = True
                        print(f"✓ Successfully loaded DQN model from {model_path} (compile=False)")
                        print(f"✓ Model input shape: {self.model.input_shape}")
                        print(f"✓ Expected board dimensions: {height}x{width}")
                    except Exception as e2:
                        print(f"✗ Error loading DQN model: {e}")
                        print(f"✗ Error loading DQN model (compile=False): {e2}")
                        print("→ DQN agent will fall back to random moves")
                        self.model = None
                        self.model_loaded = False
            else:
                print(f"✗ Model not found at {model_path}")
                print("→ DQN agent will fall back to random moves")
        else:
            print("→ DQN agent will use random moves (TensorFlow not available)")
            
        # Keep track of game state
        self.moves_made = set()
        
    def get_state_representation(self, game, revealed, flags):
        """
        Convert pygame game state to DQN state representation
        Must match the original training environment exactly!
        
        Args:
            game: Minesweeper game object
            revealed: set of revealed cells
            flags: set of flagged cells
            
        Returns:
            state_im: normalized state representation for DQN
        """
        # Initialize state as 'U' (unrevealed) then convert to -1
        state = np.full((self.height, self.width), 'U', dtype='object')
        
        # Fill in revealed cells with their neighbor counts
        for (i, j) in revealed:
            if not game.is_mine((i, j)):
                state[i, j] = game.nearby_mines((i, j))
        
        # Convert 'U' to -1 (unrevealed cells) - EXACTLY like original environment
        state_im = state.copy()
        state_im[state_im == 'U'] = -1
        
        # Convert to numeric and normalize (divide by 8) - EXACTLY like original
        state_im = state_im.astype(np.int8) / 8.0
        state_im = state_im.astype(np.float16)
        
        # Add channel dimension for CNN
        state_im = state_im.reshape(self.height, self.width, 1)
        
        return state_im
    
    def get_action(self, game, revealed, flags):
        """
        Get next action from DQN agent
        Uses EXACT same logic as original test_simple.py
        
        Args:
            game: Minesweeper game object
            revealed: set of revealed cells
            flags: set of flagged cells
            
        Returns:
            tuple: (row, col) of next move, or None if no valid moves
        """
        if not self.model_loaded or self.model is None:
            return self._random_move(revealed, flags)
            
        try:
            state = self.get_state_representation(game, revealed, flags)
            
            # Get Q-values from model - reshape to add batch dimension
            state_input = state.reshape(1, self.height, self.width, 1)
            q_values = self.model.predict(state_input, verbose=0)[0]
            
            # Find valid moves - EXACTLY like original: look for -0.125 values
            board_flat = state.reshape(self.height * self.width)
            valid_moves = [i for i, x in enumerate(board_flat) if x == -0.125]
            
            if not valid_moves:
                return None
                
            # Epsilon-greedy action selection
            if np.random.random() < self.epsilon:
                # Random move among valid moves
                random_idx = np.random.choice(valid_moves)
                row = random_idx // self.width
                col = random_idx % self.width
                return (row, col)
            
            # Mask invalid moves - set to very low value
            masked_q_values = q_values.copy()
            for i in range(len(q_values)):
                if i not in valid_moves:
                    masked_q_values[i] = -float('inf')
            
            # Select best available move
            best_linear_index = np.argmax(masked_q_values)
            best_row = best_linear_index // self.width
            best_col = best_linear_index % self.width
            
            return (best_row, best_col)
            
        except Exception as e:
            print(f"Error during DQN prediction: {e}")
            print("Falling back to random move")
            return self._random_move(revealed, flags)
    
    def _random_move(self, revealed, flags):
        """
        Make a random move among available cells
        """
        available_moves = []
        for i in range(self.height):
            for j in range(self.width):
                if (i, j) not in revealed and (i, j) not in flags:
                    available_moves.append((i, j))
        
        if not available_moves:
            return None
            
        return available_moves[np.random.choice(len(available_moves))]
    
    def add_knowledge(self, cell, count):
        """
        Compatibility method - DQN doesn't need explicit knowledge updates
        but we keep this for interface compatibility
        """
        pass
    
    def reset(self):
        """
        Reset agent state for new game
        """
        self.moves_made = set()
        
    def is_model_loaded(self):
        """
        Check if the DQN model is successfully loaded
        """
        return self.model_loaded 