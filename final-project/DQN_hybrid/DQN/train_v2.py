import argparse, pickle
from tqdm import tqdm
from keras.models import load_model
from DQN_agent import *

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# intake MinesweeperEnv parameters, beginner mode by default
def parse_args():
    parser = argparse.ArgumentParser(description='Train a DQN to play Minesweeper - Version 2 (Improved)')
    parser.add_argument('--width', type=int, default=9,
                        help='width of the board')
    parser.add_argument('--height', type=int, default=9,
                        help='height of the board')
    parser.add_argument('--n_mines', type=int, default=10,
                        help='Number of mines on the board')
    parser.add_argument('--episodes', type=int, default=15_000,
                        help='Number of episodes to train on')
    parser.add_argument('--model_name', type=str, default='v2_model',
                        help='Name of model')

    return parser.parse_args()

params = parse_args()

AGG_STATS_EVERY = 100  # calculate stats every 100 games for tensorboard
SAVE_MODEL_EVERY = 1_000  # save model every 1,000 episodes
PRINT_STATS_EVERY = 500  # print progress more often

def main():
    print(f"Starting DQN training for model v2.h5 (IMPROVED)")
    print(f"Board: {params.width}x{params.height} with {params.n_mines} mines")
    print(f"Training for {params.episodes} episodes")
    print("=" * 50)
    print("IMPROVEMENTS:")
    print("- Higher discount factor (0.95 vs 0.1)")
    print("- Better reward structure")
    print("- Lower initial learning rate")
    print("- Higher epsilon minimum")
    print("=" * 50)
    
    # Improved reward structure - more balanced
    improved_rewards = {
        'win': 10,           # Much higher reward for winning
        'lose': -5,          # Moderate penalty for losing
        'progress': 1,       # Good reward for progress
        'guess': -0.1,       # Small penalty for guessing
        'no_progress': -0.1  # Small penalty for no progress
    }
    
    env = MinesweeperEnv(params.width, params.height, params.n_mines, rewards=improved_rewards)
    
    # Create agent with improved hyperparameters
    agent = DQNAgentImproved(env, params.model_name)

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
                agent.model.save(f'models/v2_best.h5')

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

    # Final save as v2.h5
    print("\nTraining completed!")
    print(f"Final win rate: {win_rate:.3f}")
    print(f"Best win rate achieved: {best_win_rate:.3f}")
    
    agent.model.save('models/v2.h5')
    print("Model saved as: models/v2.h5")
    
    # Save final replay buffer
    with open(f'replay/{params.model_name}_final.pkl', 'wb') as output:
        pickle.dump(agent.replay_memory, output)
    print("Training data saved successfully!")

# Improved DQN Agent class with better hyperparameters
class DQNAgentImproved(DQNAgent):
    def __init__(self, env, model_name):
        self.env = env

        # IMPROVED Deep Q-learning Parameters
        self.discount = 0.95        # Much higher discount factor
        self.learn_rate = 0.001     # Lower initial learning rate
        self.epsilon = 0.9          # Start with high exploration
        
        # Better decay rates
        self.learn_decay = 0.9995   # Slower learning rate decay
        self.epsilon_decay = 0.9995 # Slower epsilon decay  
        self.learn_min = 0.0001     # Higher minimum learning rate
        self.epsilon_min = 0.05     # Higher minimum epsilon for continued exploration

        self.model = create_dqn(
            self.learn_rate, self.env.state_im.shape, self.env.ntiles, 64, 512)

        # target model - this is what we predict against every step
        self.target_model = create_dqn(
            self.learn_rate, self.env.state_im.shape, self.env.ntiles, 64, 512)
        self.target_model.set_weights(self.model.get_weights())

        self.replay_memory = deque(maxlen=MEM_SIZE)
        self.target_update_counter = 0

        self.tensorboard = ModifiedTensorBoard(
            log_dir=f'logs\\{model_name}', profile_batch=0)

    def train(self, done):
        if len(self.replay_memory) < MEM_SIZE_MIN:
            return

        batch = random.sample(self.replay_memory, BATCH_SIZE)

        current_states = np.array([transition[0] for transition in batch])
        current_qs_list = self.model.predict(current_states)

        new_current_states = np.array([transition[3] for transition in batch])
        future_qs_list = self.target_model.predict(new_current_states)

        X,y = [], []

        for i, (current_state, action, reward, new_current_state, done) in enumerate(batch):
            if not done:
                max_future_q = np.max(future_qs_list[i])
                new_q = reward + self.discount * max_future_q  # Use improved discount
            else:
                new_q = reward

            current_qs = current_qs_list[i]
            current_qs[action] = new_q

            X.append(current_state)
            y.append(current_qs)

        self.model.fit(np.array(X), np.array(y), batch_size=BATCH_SIZE,
                       shuffle=False, verbose=0, callbacks=[self.tensorboard]\
                       if done else None)

        # updating to determine if we want to update target_model yet
        if done:
            self.target_update_counter += 1

        if self.target_update_counter > UPDATE_TARGET_EVERY:
            self.target_model.set_weights(self.model.get_weights())
            self.target_update_counter = 0

        # Use improved decay rates
        self.learn_rate = max(self.learn_min, self.learn_rate * self.learn_decay)
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

if __name__ == "__main__":
    main() 