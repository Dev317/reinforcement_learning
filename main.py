from dataclasses import dataclass
from datetime import datetime
from typing import Generator, List, Tuple
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import gymnasium as gym

class NeuralNetwork(nn.Module):
    def __init__(self, observation_size: int, hidden_size: int, num_actions: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(observation_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, num_actions)
        )

    def forward(self, input: torch.Tensor):
        return self.network(input)

@dataclass
class EpisodeStep:
    observations: np.ndarray
    action: int

@dataclass
class Episode:
    reward: float
    steps: List[EpisodeStep]

def get_batch(env: gym.Env, model: NeuralNetwork, batch_size: int) -> Generator[List[Episode], None, None]:
    batch: List[Episode] = []

    episode_reward = 0.0
    episode_steps: List[EpisodeStep] = []

    observations, _ = env.reset()

    softmax_layer = nn.Softmax(dim=1)

    while True:
        input = torch.tensor(observations, dtype=torch.float32).unsqueeze(0)
        logits = model(input)
        probs = softmax_layer(logits)

        action_probabilities = probs.data.numpy()[0]
        action = np.random.choice(len(action_probabilities), p=action_probabilities)

        next_observations, reward, is_done, is_trunc, _ = env.step(action)
        episode_reward += float(reward)
        step = EpisodeStep(observations=observations, action=action)
        episode_steps.append(step)

        if is_done or is_trunc:
            episode = Episode(reward=episode_reward, steps=episode_steps)
            batch.append(episode)

            episode_reward = 0.0
            episode_steps = []
            next_observations, _ = env.reset()

            if len(batch) == batch_size:
                yield batch
                batch = []

        observations = next_observations

def filter_batch(batch: List[Episode], percentile: float) -> Tuple[torch.FloatTensor, torch.LongTensor, float, float]:
    rewards: List[float] = list(map(lambda e: e.reward, batch))
    rewards_upper_bound = float(np.percentile(rewards, percentile))
    rewards_mean = float(np.mean(rewards))

    training_observations: List[np.ndarray] = []
    training_actions: List[int] = []

    for episode in batch:
        if episode.reward < rewards_upper_bound:
            continue

        training_observations.extend(map(lambda step: step.observations, episode.steps))
        training_actions.extend(map(lambda step: step.action, episode.steps))

    training_observations_tensor = torch.FloatTensor(np.vstack(training_observations))
    training_actions_tensor = torch.LongTensor(training_actions)

    return training_observations_tensor, training_actions_tensor, rewards_upper_bound, rewards_mean


if __name__ == '__main__':
    env = gym.make('CartPole-v1', render_mode='rgb_array')
    env = gym.wrappers.RecordVideo(env, video_folder=f'videos/cart-pole-{datetime.now().isoformat()}')

    observation_size = env.observation_space.shape[0]
    num_actions = int(env.action_space.n)

    BATCH_SIZE = 32
    PERCENTILE = 0.8
    SCORE_THRESHOLD = 500
    HIDDEN_SIZE = 256

    model = NeuralNetwork(observation_size=observation_size, hidden_size=HIDDEN_SIZE, num_actions=num_actions)
    optimizer = optim.Adam(params=model.parameters(), lr=0.01)
    loss_function = nn.CrossEntropyLoss()
    writer = SummaryWriter(comment='-cartpole')

    for iteration_num, batch in enumerate(get_batch(env, model, BATCH_SIZE)):
        obs, acts, rewards_upper_bound, rewards_mean = filter_batch(batch, PERCENTILE)

        action_scores = model(obs)
        loss = loss_function(action_scores, acts)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        print("%d: loss=%.3f, rewards_mean=%.1f, rewards_upper_bound=%.1f" % (
                    iteration_num, loss.item(), rewards_mean, rewards_upper_bound))

        writer.add_scalar('loss', loss.item(), iteration_num)
        writer.add_scalar('rewards_upper_bound', rewards_upper_bound, iteration_num)
        writer.add_scalar('rewards_mean', rewards_mean, iteration_num)

        if rewards_mean >= SCORE_THRESHOLD:
            break

    writer.close()
