#!/usr/bin/env python3
"""
Setup script to prepare the DQN-integrated minesweeper game.
This script copies necessary files and checks dependencies.
"""

import os
import shutil
import sys
import argparse

def check_and_copy_files(model_choice="v3_final.h5"):
    """Check if DQN files exist and copy them if needed"""
    
    # Source path to DQN implementation
    dqn_source_dir = "../Minesweeper-AI-Reinforcement-Learning"
    
    # Available model options
    model_options = {
        # Latest v3 models (smallest size, likely most efficient)
        "v3_final.h5": "DQN/models/v3_final.h5",
        "v3_best.h5": "DQN/models/v3_best.h5",
        
        # v2 models  
        "v2.h5": "DQN/models/v2.h5",
        
        # v1 models
        "v1.h5": "DQN/models/v1.h5",
        "v1_best.h5": "DQN/models/v1_best.h5",
        
        # Original model
        "original": "DQN/models/conv64x4_dense512x2_y0.1_minlr0.001.h5"
    }
    
    # Determine which model to use
    if model_choice in model_options:
        model_source = model_options[model_choice]
        print(f"Using model: {model_choice}")
    else:
        print(f"Available models: {list(model_options.keys())}")
        print(f"Unknown model choice: {model_choice}")
        return False
    
    # Files we need - copy to default name for compatibility
    required_files = [
        (model_source, "dqn_model.h5"),
        ("my_tensorboard2.py", "my_tensorboard2.py"),
        ("minesweeper_env.py", "minesweeper_env.py")
    ]
    
    print("Setting up DQN integration...")
    
    # Check if source directory exists
    if not os.path.exists(dqn_source_dir):
        print(f"Warning: DQN source directory not found at {dqn_source_dir}")
        print("Please ensure the Minesweeper-AI-Reinforcement-Learning directory is in the parent folder.")
        return False
    
    # Copy required files
    for src_file, dst_file in required_files:
        src_path = os.path.join(dqn_source_dir, src_file)
        dst_path = dst_file
        
        if os.path.exists(src_path):
            try:
                shutil.copy2(src_path, dst_path)
                print(f"✓ Copied {src_file} -> {dst_file}")
            except Exception as e:
                print(f"✗ Failed to copy {src_file}: {e}")
                return False
        else:
            print(f"✗ Required file not found: {src_path}")
            print(f"Available files in models directory:")
            models_dir = os.path.join(dqn_source_dir, "DQN/models")
            if os.path.exists(models_dir):
                for f in os.listdir(models_dir):
                    if f.endswith('.h5'):
                        print(f"  - {f}")
            return False
    
    return True

def check_dependencies():
    """Check if required Python packages are installed"""
    
    required_packages = [
        'pygame',
        'numpy', 
        'tensorflow',  # or 'keras' depending on installation
        'pandas'
    ]
    
    print("\nChecking dependencies...")
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
            print(f"✓ {package} is installed")
        except ImportError:
            if package == 'tensorflow':
                # Try keras as standalone
                try:
                    __import__('keras')
                    print(f"✓ keras is installed (instead of tensorflow)")
                    continue
                except ImportError:
                    pass
            
            missing_packages.append(package)
            print(f"✗ {package} is missing")
    
    if missing_packages:
        print(f"\nPlease install missing packages:")
        print(f"pip install {' '.join(missing_packages)}")
        return False
    
    return True

def update_model_path():
    """Update the model path in the DQN agent file"""
    
    agent_file = "dqn_agent_pygame.py"
    
    if not os.path.exists(agent_file):
        print(f"✗ Agent file {agent_file} not found")
        return False
    
    # Read the file
    with open(agent_file, 'r') as f:
        content = f.read()
    
    # Update the default model path to point to local file
    old_path = "../Minesweeper-AI-Reinforcement-Learning/DQN/models/conv64x4_dense512x2_y0.1_minlr0.001.h5"
    new_path = "dqn_model.h5"
    
    if old_path in content:
        content = content.replace(old_path, new_path)
        
        with open(agent_file, 'w') as f:
            f.write(content)
        
        print(f"✓ Updated model path in {agent_file} to use {new_path}")
    
    return True

def main():
    """Main setup function"""
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Setup DQN Minesweeper Integration')
    parser.add_argument('--model', type=str, default='v3_final.h5', 
                        choices=['v3_final.h5', 'v3_best.h5', 'v3_ep50000.h5', 'v3_ep45000.h5', 'v3_ep40000.h5', 'v3_ep35000.h5', 'v3_ep30000.h5', 'v3_ep25000.h5', 'v3_ep20000.h5', 'v3_ep15000.h5', 'v3_ep10000.h5', 'v3_ep5000.h5', 'v2.h5', 'v2_ep1000.h5', 'v1.h5', 'v1_best.h5', 'v1_ep10000.h5', 'v1_ep9000.h5', 'v1_ep8000.h5', 'v1_ep7000.h5', 'v1_ep6000.h5', 'v1_ep5000.h5', 'v1_ep4000.h5', 'v1_ep3000.h5', 'v1_ep2000.h5', 'v1_ep1000.h5', 'original'],
                        help='Choose which DQN model to use (default: v3_final.h5)')
    
    args = parser.parse_args()
    
    print("=" * 50)
    print("DQN Minesweeper Integration Setup")
    print("=" * 50)
    
    # Check dependencies first
    if not check_dependencies():
        print("\n❌ Setup failed: Missing dependencies")
        return False
    
    # Copy required files
    if not check_and_copy_files(model_choice=args.model):
        print("\n❌ Setup failed: Could not copy required files")
        return False
    
    # Update model path
    if not update_model_path():
        print("\n❌ Setup failed: Could not update model path")
        return False
    
    print("\n" + "=" * 50)
    print("✅ Setup completed successfully!")
    print(f"Using model: {args.model}")
    print("=" * 50)
    print("\nYou can now run the integrated minesweeper with:")
    print("python runner_with_dqn.py")
    print("\nControls:")
    print("- Click 'Logic AI Move' to see the logical AI play")
    print("- Click 'DQN AI Move' to see the neural network AI play") 
    print("- Click 'Auto-play' to watch continuous AI gameplay")
    print("- Press SPACE to toggle auto-play mode")
    print("- Press R to reset the game")
    print(f"\nNote: Currently using {args.model} as the DQN model")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1) 