#!/usr/bin/env python3
"""
List available DQN models and provide setup commands
"""

import os
import sys

def list_available_models():
    """List all available models and their details"""
    
    models_dir = "../Minesweeper-AI-Reinforcement-Learning/DQN/models"
    
    if not os.path.exists(models_dir):
        print(f"❌ Models directory not found: {models_dir}")
        print("Please ensure the Minesweeper-AI-Reinforcement-Learning directory exists.")
        return False
    
    print("=" * 70)
    print("Available DQN Models")
    print("=" * 70)
    
    models = []
    for filename in os.listdir(models_dir):
        if filename.endswith('.h5'):
            filepath = os.path.join(models_dir, filename)
            size_mb = os.path.getsize(filepath) / (1024 * 1024)
            models.append((filename, size_mb))
    
    # Sort models by version and episode number
    def sort_key(model):
        name = model[0]
        if name.startswith('v3'):
            version = 3
        elif name.startswith('v2'):
            version = 2
        elif name.startswith('v1'):
            version = 1
        else:
            version = 0
        
        # Extract episode number if present
        if 'ep' in name:
            try:
                ep_part = name.split('ep')[1].split('.')[0]
                episode = int(ep_part)
            except:
                episode = 0
        elif 'final' in name:
            episode = 999999  # Put final versions at the end
        elif 'best' in name:
            episode = 999998  # Put best versions near the end
        else:
            episode = 0
        
        return (version, episode)
    
    models.sort(key=sort_key, reverse=True)
    
    print("\n📊 Model Summary:")
    print(f"{'Model Name':<25} {'Size (MB)':<12} {'Setup Command'}")
    print("-" * 70)
    
    # Group by version
    current_version = None
    for model_name, size_mb in models:
        if model_name.startswith('v3') and current_version != 'v3':
            print("\n🚀 Version 3 Models (Latest):")
            current_version = 'v3'
        elif model_name.startswith('v2') and current_version != 'v2':
            print("\n📈 Version 2 Models:")
            current_version = 'v2'
        elif model_name.startswith('v1') and current_version != 'v1':
            print("\n📦 Version 1 Models:")
            current_version = 'v1'
        elif not model_name.startswith(('v1', 'v2', 'v3')) and current_version != 'other':
            print("\n📋 Original Models:")
            current_version = 'other'
        
        # Create simple model key for setup command
        if model_name == "conv64x4_dense512x2_y0.1_minlr0.001.h5":
            model_key = "original"
        else:
            model_key = model_name
        
        print(f"  {model_name:<23} {size_mb:>8.1f} MB    --model {model_key}")
    
    print("\n" + "=" * 70)
    print("📋 Quick Setup Commands:")
    print("=" * 70)
    
    # Highlight recommended models
    recommended = [
        ("v3_final.h5", "Latest final model (recommended)"),
        ("v3_best.h5", "Best performing v3 model"),
        ("v2.h5", "Version 2 final model"),
        ("v1_best.h5", "Best performing v1 model"),
        ("original", "Original baseline model")
    ]
    
    for model_key, description in recommended:
        print(f"🎯 {description}:")
        print(f"   python setup_dqn.py --model {model_key}")
        print()
    
    print("=" * 70)
    print("💡 Usage Tips:")
    print("=" * 70)
    print("1. Start with 'v3_final.h5' - it's the latest and smallest")
    print("2. Try 'v3_best.h5' if you want the best performing model")
    print("3. Compare different episode checkpoints to see training progress")
    print("4. After setup, run: python runner_with_dqn.py")
    print("5. Use 'Auto-play' mode to watch AI battle each other!")
    
    return True

def main():
    """Main function"""
    print("🎮 DQN Minesweeper Model Manager")
    
    if not list_available_models():
        sys.exit(1)
    
    print("\n✨ Ready to set up and play! Choose a model above and run the setup command.")

if __name__ == "__main__":
    main() 