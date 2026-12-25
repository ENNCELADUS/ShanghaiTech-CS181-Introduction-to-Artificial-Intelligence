import argparse, pickle
from tqdm import tqdm
from keras.models import load_model
from DQN_agent import *

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# intake MinesweeperEnv parameters, beginner mode by default
def parse_args():
    parser = argparse.ArgumentParser(description='Train a DQN to play Minesweeper - Version 1')
    parser.add_argument('--width', type=int, default=9,
                        help='width of the board')
    parser.add_argument('--height', type=int, default=9,
                        help='height of the board')
    parser.add_argument('--n_mines', type=int, default=10,
                        help='Number of mines on the board')
    parser.add_argument('--episodes', type=int, default=10_000,
                        help='Number of episodes to train on')
    parser.add_argument('--model_name', type=str, default='v1_model',
                        help='Name of model')

    return parser.parse_args()

params = parse_args()

AGG_STATS_EVERY = 100  # calculate stats every 100 games for tensorboard
SAVE_MODEL_EVERY = 1_000  # save model every 1,000 episodes for v1
PRINT_STATS_EVERY = 500  # print progress more often

def main():
    print(f"Starting DQN training for model v1.h5")
    print(f"Board: {params.width}x{params.height} with {params.n_mines} mines")
    print(f"Training for {params.episodes} episodes")
    print("=" * 50)
    
    env = MinesweeperEnv(params.width, params.height, params.n_mines)
    agent = DQNAgent(env, params.model_name)

    progress_list, wins_list, ep_rewards = [], [], []
    n_clicks = 0
    best_win_rate = 0.0

    for episode in tqdm(range(1, params.episodes+1), unit='episode'):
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
            agent.train(done)

            n_clicks += 1

        progress_list.append(env.n_progress) # n of non-guess moves
        ep_rewards.append(episode_reward)

        if env.n_wins > past_n_wins:
            wins_list.append(1)
        else:
            wins_list.append(0)

        if len(agent.replay_memory) < MEM_SIZE_MIN:
            continue

        if not episode % AGG_STATS_EVERY:
            med_progress = round(np.median(progress_list[-AGG_STATS_EVERY:]), 2)
            win_rate = round(np.sum(wins_list[-AGG_STATS_EVERY:]) / AGG_STATS_EVERY, 2)
            med_reward = round(np.median(ep_rewards[-AGG_STATS_EVERY:]), 2)

            agent.tensorboard.update_stats(
                progress_med = med_progress,
                winrate = win_rate,
                reward_med = med_reward,
                learn_rate = agent.learn_rate,
                epsilon = agent.epsilon)

            # Save best model
            if win_rate > best_win_rate:
                best_win_rate = win_rate
                agent.model.save(f'models/v1_best.h5')

            if not episode % PRINT_STATS_EVERY:
                print(f'Episode: {episode:6d} | Progress: {med_progress:5.2f} | Reward: {med_reward:6.2f} | '
                      f'Win Rate: {win_rate:4.2f} | ε: {agent.epsilon:.4f} | LR: {agent.learn_rate:.6f}')

        if not episode % SAVE_MODEL_EVERY:
            print(f'Saving checkpoint at episode {episode}...')
            # Save replay buffer
            with open(f'replay/{params.model_name}.pkl', 'wb') as output:
                pickle.dump(agent.replay_memory, output)
            # Save intermediate model
            agent.model.save(f'models/{params.model_name}_ep{episode}.h5')

    # Final save as v1.h5
    print("\nTraining completed!")
    print(f"Final win rate: {win_rate:.3f}")
    print(f"Best win rate achieved: {best_win_rate:.3f}")
    
    agent.model.save('models/v1.h5')
    print("Model saved as: models/v1.h5")
    
    # Save final replay buffer
    with open(f'replay/{params.model_name}_final.pkl', 'wb') as output:
        pickle.dump(agent.replay_memory, output)
    print("Training data saved successfully!")

if __name__ == "__main__":
    main() 