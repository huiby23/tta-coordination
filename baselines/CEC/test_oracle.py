"""
Based on PureJaxRL Implementation of PPO.

Note, this file will only work for MPE environments with homogenous agents (e.g. Simple Spread).

"""
import os
import pickle
import jax
import jax.numpy as jnp
import flax.linen as nn
import numpy as np
import optax
from flax.linen.initializers import constant, orthogonal
from typing import Sequence, NamedTuple, Any, Dict
from flax.training.train_state import TrainState
import distrax
import hydra
from omegaconf import OmegaConf
import gc
# from sklearn.manifold import TSNE

import jaxmarl


import imageio
import matplotlib.pyplot as plt

import wandb
import functools
import pdb
from jax_tqdm import scan_tqdm
import pandas as pd
from tqdm import tqdm
# import tsnex
from env_adapter import (
    default_reference_layout,
    get_action_space,
    get_observation_space,
    get_stacked_agent_positions,
    has_layout_env,
    initialize_environment as initialize_environment_common,
    is_overcooked_env,
    render_env_states,
    wrap_env,
)


def initialize_environment(config):
    return initialize_environment_common(config)


class ScannedRNN(nn.Module):
    @functools.partial(
        nn.scan,
        variable_broadcast="params",
        in_axes=0,
        out_axes=0,
        split_rngs={"params": False},
    )
    @nn.compact
    def __call__(self, carry, x):
        """Applies the module."""
        lstm_state = carry
        ins, resets = x
        
        # Reset LSTM state on episode boundaries
        lstm_state = jax.tree_map(
            lambda x: jnp.where(resets[:, np.newaxis], jnp.zeros_like(x), x),
            lstm_state
        )
        
        new_lstm_state, y = nn.OptimizedLSTMCell(features=ins.shape[-1])(lstm_state, ins)
        return new_lstm_state, y

    @staticmethod
    def initialize_carry(batch_size, hidden_size):
        return nn.OptimizedLSTMCell(features=hidden_size).initialize_carry(
            jax.random.PRNGKey(0), (batch_size, hidden_size)
        )


class ActorCriticRNN(nn.Module):
    action_dim: Sequence[int]
    config: Dict
    oracle: bool = False

    @nn.compact
    def __call__(self, hidden, x):
        obs, dones, agent_positions = x
        use_large_encoder = (
            is_overcooked_env(self.config["ENV_NAME"])
            or self.oracle
            or "9" in str(self.config.get("layout_name", ""))
        )
        if self.config["GRAPH_NET"]:
            batch_size, num_envs, flattened_obs_dim = obs.shape
            reshaped_obs = obs.reshape(-1, *self.config["obs_shape"])

            embedding = nn.Conv(
                features=64 if use_large_encoder else 2 * self.config["FC_DIM_SIZE"],
                kernel_size=(2, 2),
                kernel_init=orthogonal(np.sqrt(2)),
                bias_init=constant(0.0),
            )(reshaped_obs)
            embedding = nn.relu(embedding)
            embedding = nn.Conv(
                features=32 if use_large_encoder else self.config["FC_DIM_SIZE"],
                kernel_size=(2, 2),
                kernel_init=orthogonal(np.sqrt(2)),
                bias_init=constant(0.0),
            )(embedding)
            embedding = nn.relu(embedding)

            embedding = embedding.reshape((batch_size, num_envs, -1))
        else:
            embedding = obs

        embedding = nn.Dense(
            self.config["FC_DIM_SIZE"] * 2, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0)
        )(embedding)
        embedding = nn.relu(embedding)

        embedding = nn.Dense(
            self.config["FC_DIM_SIZE"] * 2 if use_large_encoder else self.config["FC_DIM_SIZE"], kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0)
        )(embedding)
        embedding = nn.relu(embedding)

        if self.config["LSTM"]:
            rnn_in = (embedding, dones)
            hidden, embedding = ScannedRNN()(hidden, rnn_in)
        else:
            # embedding = embedding.reshape((batch_size, num_envs, -1))
            embedding = nn.Dense(self.config["GRU_HIDDEN_DIM"], kernel_init=orthogonal(2), bias_init=constant(0.0))(embedding)
            embedding = nn.relu(embedding)

        #########
        # Actor
        #########
        actor_mean = nn.Dense(self.config["GRU_HIDDEN_DIM"] , kernel_init=orthogonal(2), bias_init=constant(0.0))(
            embedding
        )
        actor_mean = nn.relu(actor_mean)
        actor_mean = nn.Dense(self.config["GRU_HIDDEN_DIM"] * 3 // 4, kernel_init=orthogonal(2), bias_init=constant(0.0))(
            actor_mean
        )
        actor_mean = nn.relu(actor_mean)
        actor_mean = nn.Dense(
            self.config["GRU_HIDDEN_DIM"] // 2, kernel_init=orthogonal(2), bias_init=constant(0.0)
        )(actor_mean)
        actor_mean = nn.relu(actor_mean)
        if is_overcooked_env(self.config["ENV_NAME"]) or self.oracle:
            actor_mean = nn.Dense(self.config["GRU_HIDDEN_DIM"] // 4, kernel_init=orthogonal(2), bias_init=constant(0.0))(
                actor_mean
            )
            actor_mean = nn.relu(actor_mean)  # extra layer 1

        actor_mean = nn.Dense(
            self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0)
        )(actor_mean)        

        pi = distrax.Categorical(logits=actor_mean)

        #########
        # Critic
        #########
        critic = nn.Dense(self.config["FC_DIM_SIZE"]*2, kernel_init=orthogonal(2), bias_init=constant(0.0))(
            embedding
        )
        critic = nn.relu(critic)
        critic = nn.Dense(self.config["FC_DIM_SIZE"], kernel_init=orthogonal(2), bias_init=constant(0.0))(
            critic
        )
        critic = nn.relu(critic)
        if is_overcooked_env(self.config["ENV_NAME"]) or self.oracle:
            critic = nn.Dense(self.config["FC_DIM_SIZE"] * 3 // 4, kernel_init=orthogonal(2), bias_init=constant(0.0))(
                critic
            )
            critic = nn.relu(critic)  # extra layer 1
            critic = nn.Dense(self.config["FC_DIM_SIZE"] // 2, kernel_init=orthogonal(2), bias_init=constant(0.0))(
                critic
            )
            critic = nn.relu(critic)  # extra layer 2
        critic = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(
            critic
        )

        return hidden, pi, jnp.squeeze(critic, axis=-1)


def get_rollouts(model_param_1, model_param_2, config, env, network_1, network_2, seed=0):
    
    def _step(carry, unused):
        train_state_params_1, train_state_params_2, env_state, last_obs, last_done, hstate_1, hstate_2, rng = carry
        
        # Select action
        rng, _rng = jax.random.split(rng)
        obs_batch = jnp.stack([last_obs[a].flatten() for a in env.agents])

        agent_positions = get_stacked_agent_positions(
            env_state, config["ENV_NAME"], env.agents
        )
        ac_in = (
            obs_batch[np.newaxis, :],
            last_done[np.newaxis, :],
            agent_positions[np.newaxis, :]
        )
        hstate_1, pi_1, value_1 = network_1.apply(train_state_params_1, hstate_1, ac_in)
        pi_1 = distrax.Categorical(logits=pi_1.logits * config["TEST_KWARGS"]["beta"])
        hstate_2, pi_2, value_2 = network_2.apply(train_state_params_2, hstate_2, ac_in)
        pi_2 = distrax.Categorical(logits=pi_2.logits * config["TEST_KWARGS"]["beta"])

        action_1 = pi_1.sample(seed=_rng)[0]
        action_1 = jnp.where(config["TEST_KWARGS"]["argmax"], jnp.argmax(pi_1.probs, 2)[0], action_1)
        action_1_prob_distrib = pi_1.probs[0, 0, :]
        action_2 = pi_2.sample(seed=_rng)[0]
        action_2 = jnp.where(config["TEST_KWARGS"]["argmax"], jnp.argmax(pi_2.probs, 2)[0], action_2)
        action_2_prob_distrib = pi_2.probs[0, 1, :]
        action_prob_dict = {env.agents[0]: action_1_prob_distrib, env.agents[1]: action_2_prob_distrib}

        # Convert action to env format
        env_act = {env.agents[0]: action_1[0], env.agents[1]: action_2[1]}

        # Step environment
        rng, _rng = jax.random.split(rng)
        obsv, env_state, reward, done, info = env.step(_rng, env_state, env_act)
        
        done_batch = jnp.array([done[a] for a in env.agents])
        transition = (env_state.env_state, obsv, done_batch, env_act, reward, action_prob_dict)
        carry = (train_state_params_1, train_state_params_2, env_state, obsv, done_batch, hstate_1, hstate_2, rng)
        return carry, transition
    
    # Initialize environment and RNN state
    rng = jax.random.PRNGKey(seed)

    def get_rollout(rng, train_state_params_1=model_param_1, train_state_params_2=model_param_2, env=env, config=config):
        rng, _rng = jax.random.split(rng)
        obsv, env_state = env.reset(_rng)
        init_hstate_1 = ScannedRNN.initialize_carry(env.num_agents, config["GRU_HIDDEN_DIM"])
        init_hstate_2 = ScannedRNN.initialize_carry(env.num_agents, config["GRU_HIDDEN_DIM"])
        done_batch = jnp.zeros(env.num_agents, dtype=bool)
        
        init_carry = (train_state_params_1, train_state_params_2, env_state, obsv, done_batch, init_hstate_1, init_hstate_2, rng)
        _, trajectory = jax.lax.scan(_step, init_carry, None, config["NUM_STEPS"])
        return trajectory, env_state.env_state, obsv

    rollouts_fn = jax.jit(jax.vmap(get_rollout, in_axes=(0,)))
    rollouts_res = rollouts_fn(jax.random.split(rng, config["TEST_KWARGS"]["num_trajs"]))
    trajectories, init_env_states, init_obsvs = rollouts_res
    return (trajectories, init_env_states, init_obsvs)


@hydra.main(version_base=None, config_path="config", config_name="ippo_final")
def main(config):
    config = OmegaConf.to_container(config)
    if config["FCP"]:
        fcp_str = "fcp_"
    else:
        fcp_str = ""
    if config["TRAIN_KWARGS"]["finetune"]:
        finetune_appendage = "_improved_finetune"
    else:
        finetune_appendage = "_improved"

    if config['ENV_KWARGS']['partial_obs']:
        finetune_appendage += "_partial_obs"
    if not config['LSTM']:
        finetune_appendage += "_no_lstm"

    config["ENV_KWARGS"]["shuffle_inv_and_pot"] = False
    config["ENV_KWARGS"]["check_held_out"] = False
    filepath = f"ckpts/ippo/{config['ENV_NAME']}"
    if has_layout_env(config["ENV_NAME"]):
        filepath += f"/{config['ENV_KWARGS']['layout']}"
    filepath = f'{filepath}/ik{config["TEST_KWARGS"]["ik"]}/{config["ENV_KWARGS"]["random_reset_fn"]}/graph{config["GRAPH_NET"]}'
    # make path if it doesn't exist
    os.makedirs(filepath, exist_ok=True)

    if config['FCP_KWARGS']['train_oracle'] and config['FCP']:
        finetune_appendage += '_oracle'

    ##################
    # Load all models for current ckpt id
    ##################
    param_list = []
    seed_list = []

    iter_range = range(6)
    for seed in iter_range:
        # try:
        if config["TEST_KWARGS"]["ik"] and is_overcooked_env(config["ENV_NAME"]):
            load_path = (
                f"ckpts/ippo/{config['ENV_NAME']}/"
                f"{default_reference_layout(config['ENV_NAME'])}/"
                f"ik{config['TEST_KWARGS']['ik']}/"
                f"{config['ENV_KWARGS']['random_reset_fn']}/"
                f"graph{config['GRAPH_NET']}"
            )
        else:
            load_path = filepath
        try:
            with open(f"{load_path}/{fcp_str}seed{seed}_ckpt{config['TRAIN_KWARGS']['ckpt_id']}{finetune_appendage}.pkl", "rb") as f:
                previous_ckpt = pickle.load(f)
                model_params = previous_ckpt['params']
                param_list.append(model_params)
                seed_list.append(seed)
                del previous_ckpt
            print(f"Loaded model from {load_path}/{fcp_str}seed{seed}_ckpt{config['TRAIN_KWARGS']['ckpt_id']}{finetune_appendage}.pkl")
        except:
            continue

    
    # load both of the strategies
    frozen_param_stack = []
    if config['FCP_KWARGS']['train_oracle']:
        # only load 2 strategies
        path = f"ckpts/ippo/{config['ENV_NAME']}"
        if has_layout_env(config["ENV_NAME"]):
            path += f"/{config['ENV_KWARGS']['layout']}"
        path = f"{path}/ikFalse/{config['ENV_KWARGS']['random_reset_fn']}/graph{config['GRAPH_NET']}"
        path1 = f"{path}/seed3_ckpt16_improved_incentivize_strat_0.pkl"
        path2 = f"{path}/seed3_ckpt16_improved_incentivize_strat_1.pkl"
        with open(path1, "rb") as f:
            frozen_ckpt = pickle.load(f)
            frozen_param_stack.append(frozen_ckpt['params'])
        with open(path2, "rb") as f:
            frozen_ckpt = pickle.load(f)
            frozen_param_stack.append(frozen_ckpt['params'])
    num_stacked_params = len(frozen_param_stack)
    frozen_param_stack = jax.tree_map(lambda *x: jnp.stack(x), *frozen_param_stack)
    other_seed_list = jnp.arange(num_stacked_params)

    if len(param_list) == 0:
        print(f"No models found")
        print(f"Loading from {load_path}/{fcp_str}seed{seed}_ckpt{config['TRAIN_KWARGS']['ckpt_id']}{finetune_appendage}.pkl")
        exit(0)
    seed_list = jnp.array(seed_list)

    param_stack = jax.tree_map(lambda *x: jnp.stack(x), *param_list)      # stack params

    # i want to get all pairs of seeds as a single array of (# pairs, 2)
    seed_pairs = jnp.array(jnp.meshgrid(jnp.arange(len(seed_list)), jnp.arange(len(other_seed_list))))
    seed_pairs = seed_pairs.reshape((2, -1)).T

    ##################
    # Initialize environment and network
    ##################
    env = initialize_environment(config)
    config["obs_dim"] = get_observation_space(env, env.agents[0]).shape
    env = wrap_env(env, config)
    network_1 = ActorCriticRNN(get_action_space(env, "agent_0").n, config=config, oracle=False)
    network_2 = ActorCriticRNN(get_action_space(env, "agent_0").n, config=config, oracle=True)

    
    ##################
    # Evaluate pairs
    ##################
    @jax.jit
    def eval_pair(seed_pair, seed_list, other_seed_list, param_stack, other_param_stack, config=config, env=env, network_1=network_1, network_2=network_2):
        seed_1, seed_2 = seed_pair[0], seed_pair[1]
        param_1 = jax.tree_map(lambda x: x[seed_1], param_stack)
        param_2 = jax.tree_map(lambda x: x[seed_2], other_param_stack)

        (trajectories, init_env_states, init_obsvs) = get_rollouts(param_1, param_2, config, env, network_1, network_2)
        rewards = trajectories[4]['agent_0'].sum(axis=1)  # axis 1 is originally each timestep in a single trajectory, want cumulative reward by end
        true_seed_1 = seed_list[seed_1]
        true_seed_2 = other_seed_list[seed_2]
        return (true_seed_1, true_seed_2, rewards, trajectories, init_env_states)
    
    if not config['TEST_KWARGS']['plot']:
        eval_pair_fn = jax.jit(jax.vmap(eval_pair, in_axes=(0, None, None, None, None)))
        eval_pair_res = eval_pair_fn(seed_pairs, seed_list, other_seed_list, param_stack, frozen_param_stack)
        true_seed_1, true_seed_2, rewards, trajectories, init_env_states = eval_pair_res
        ##################
        # Save data
        ##################
        df_dict = {'seed_1': [], 'seed_2': [], 'reward': []}
        for i in tqdm(range(len(true_seed_1))):
            seed_1, seed_2 = true_seed_1[i], true_seed_2[i]
            for j in range(rewards.shape[1]):
                reward = rewards[i][j]
                df_dict['seed_1'].append(seed_1)
                df_dict['seed_2'].append(seed_2)
                df_dict['reward'].append(reward)
        df = pd.DataFrame(df_dict)
        if '_oracle' not in finetune_appendage:
            finetune_appendage += '_oracle'
        df.to_csv(f"{filepath}/{fcp_str}eval_on_ik{config['ENV_KWARGS']['random_reset']}_ckpt{config['TRAIN_KWARGS']['ckpt_id']}{finetune_appendage}.csv", index=False)
        print(f"Saved data to {filepath}/{fcp_str}eval_on_ik{config['ENV_KWARGS']['random_reset']}_ckpt{config['TRAIN_KWARGS']['ckpt_id']}{finetune_appendage}.csv")
    else:
        # iterate over all self play pairs
        for sp_seeds in tqdm(range(len(seed_pairs))):
            seed_val = seed_pairs[sp_seeds]
            seed_0, seed_1 = seed_val[0], seed_val[1]

            seed_0, seed_1, rewards, trajectories, init_env_states = eval_pair([seed_0, seed_1], seed_list, other_seed_list, param_stack, frozen_param_stack)
            all_freq_counts = []
            all_coordinate_embeddings = []
            for traj_num in tqdm(range(config['TEST_KWARGS']['num_trajs'])):
                traj = jax.tree_map(lambda x: x[traj_num], trajectories)
                env_states = [jax.tree_map(lambda x: x[traj_num], init_env_states)]
                traj_rewards = [0]
                action_probs_0 = []
                action_probs_1 = []
                action_0 = []
                action_1 = []
                coordinate_embeddings = []
                freq_count = None
                for timepoint in range(config['NUM_STEPS']):
                    timestep = jax.tree_map(lambda x: x[timepoint], traj)

                    action_dict = timestep[3]
                    action_0.append(action_dict[env.agents[0]])
                    action_1.append(action_dict[env.agents[1]])

                    action_prob_dict = timestep[-1]
                    action_probs_0.append(action_prob_dict[env.agents[0]])
                    action_probs_1.append(action_prob_dict[env.agents[1]])
                    
                    env_state = timestep[0]
                    traj_rewards.append(timestep[4]['agent_0'])
                    env_states.append(env_state)

                    
                # add arbitrary final actions and action probs
                action_0.append(4)
                action_1.append(4)
                action_dim = get_action_space(env, "agent_0").n
                action_probs_0.append(jnp.ones(action_dim) / action_dim)
                action_probs_1.append(jnp.ones(action_dim) / action_dim)
                env_images = render_env_states(config["ENV_NAME"], env_states)
                traj_rewards = jnp.cumsum(jnp.array(traj_rewards))
                
                frames = []
                for t in range(len(env_images)):
                    # Create figure with subplots
                    fig = plt.figure(figsize=(16, 8))
                    
                    # Environment image
                    ax1 = plt.subplot(221)
                    ax1.imshow(env_images[t])
                    ax1.axis('off')
                    ax1.set_title('Environment')
                    
                    # Reward plot
                    ax2 = plt.subplot(222)
                    ax2.plot(range(len(traj_rewards)), traj_rewards, 'b-')
                    ax2.scatter(t, traj_rewards[t], color='red', s=100)
                    ax2.set_xlabel('Timestep')
                    ax2.set_ylabel('Cumulative Reward')
                    ax2.set_title('Reward Over Time')
                    
                    # Agent 0 action probabilities
                    ax3 = plt.subplot(223)
                    probs = action_probs_0[t]
                    bars = ax3.bar(range(len(probs)), probs)
                    chosen_action = action_0[t]
                    bars[chosen_action].set_color('green')
                    ax3.set_xlabel('Action')
                    ax3.set_ylabel('Probability')
                    ax3.set_title('Agent 0 Action Probabilities')
                    
                    # Agent 1 action probabilities  
                    ax4 = plt.subplot(224)
                    probs = action_probs_1[t]
                    bars = ax4.bar(range(len(probs)), probs)
                    chosen_action = action_1[t]
                    bars[chosen_action].set_color('green')
                    ax4.set_xlabel('Action')
                    ax4.set_ylabel('Probability')
                    ax4.set_title('Agent 1 Action Probabilities')
                    
                    plt.tight_layout()
                    
                    # Convert figure to image array
                    fig.canvas.draw()
                    image = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
                    image = image.reshape(fig.canvas.get_width_height()[::-1] + (3,))
                    frames.append(image)
                    plt.close()

                # Save as gif with explicit loop parameter and duration
                imageio.mimsave(
                    f"{filepath}/{fcp_str}seed{seed_0}x{seed_1}_{fcp_str}eval_on_ik{config['ENV_KWARGS']['random_reset']}_ckpt{config['TRAIN_KWARGS']['ckpt_id']}{finetune_appendage}_traj{traj_num}.gif",
                    frames,
                    fps=10,
                    loop=0  # 0 means loop forever
                )
                print(f"Saved gif to {filepath}/{fcp_str}seed{seed_0}x{seed_1}_{fcp_str}eval_on_ik{config['ENV_KWARGS']['random_reset']}_ckpt{config['TRAIN_KWARGS']['ckpt_id']}{finetune_appendage}_traj{traj_num}.gif")
            break
if __name__ == "__main__":
    main()


    # FOR FUTURE REFERENCE:
    '''
        loop over graph/no graph  (this will be config)
        loop over ik train vs sk train  (this will be test kwargs)
        loop over ckpt id  (this will be train kwargs)
        loop over eval on ik vs eval on sk  (this will be env kwargs)
    '''

    # For overcooked
    '''
    # first eval sk grids on sk model
    for layout in "cramped_room_padded" "counter_circuit_padded" "forced_coord_padded" "asymm_advantages_padded" "coord_ring_padded"
        for graph vs no graph
            for train sk
                for test ik = False vs True
                    for ckpt id
                        run eval
    '''
