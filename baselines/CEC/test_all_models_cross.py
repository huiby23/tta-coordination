import copy
import pickle
import re
from dataclasses import dataclass
from pathlib import Path

import distrax
import hydra
import jax
import jax.numpy as jnp
import pandas as pd
from omegaconf import OmegaConf
from tqdm import tqdm

from actor_networks import ActorCriticE3T, ActorCriticRNN, ScannedRNN
from env_adapter import (
    get_action_space,
    get_observation_space,
    get_stacked_agent_positions,
    has_layout_env,
    initialize_environment as initialize_environment_common,
    wrap_env,
)


CHECKPOINT_RE = re.compile(
    r"^(?P<prefix>fcp_)?seed(?P<seed>\d+)_ckpt(?P<ckpt>\d+)(?P<suffix>.*)\.pkl$"
)
INCENTIVE_RE = re.compile(r"_incentivize_strat_(?P<value>\d+)")


@dataclass(frozen=True)
class ModelSpec:
    path: Path
    seed: int
    ckpt_id: int
    algo: str
    family: str
    graph_net: bool
    lstm: bool
    ik_train: bool
    reset_fn: str
    train_layout: str | None
    partial_obs: bool
    oracle: bool
    finetune: bool
    incentivize_strat: int | None


def initialize_environment(config):
    return initialize_environment_common(config)


def parse_model_spec(path: Path, env_name: str):
    match = CHECKPOINT_RE.match(path.name)
    if match is None:
        return None

    suffix = match.group("suffix")
    algo = "fcp" if match.group("prefix") else "e3t" if "_e3t" in suffix else "ippo"
    finetune = "finetune" in suffix
    oracle = "_oracle" in suffix
    partial_obs = "_partial_obs" in suffix
    incentive_match = INCENTIVE_RE.search(suffix)
    incentivize_strat = int(incentive_match.group("value")) if incentive_match else 2

    family = algo
    if finetune:
        family += "_finetune"
    if oracle:
        family += "_oracle"

    graph_dir = path.parent.name
    reset_fn = path.parent.parent.name
    ik_dir = path.parent.parent.parent.name

    if has_layout_env(env_name):
        train_layout = path.parent.parent.parent.parent.name
    else:
        train_layout = None

    return ModelSpec(
        path=path,
        seed=int(match.group("seed")),
        ckpt_id=int(match.group("ckpt")),
        algo=algo,
        family=family,
        graph_net=graph_dir == "graphTrue",
        lstm="_no_lstm" not in suffix,
        ik_train=ik_dir == "ikTrue",
        reset_fn=reset_fn,
        train_layout=train_layout,
        partial_obs=partial_obs,
        oracle=oracle,
        finetune=finetune,
        incentivize_strat=incentivize_strat,
    )


def discover_models(config):
    root = Path("ckpts") / "ippo" / config["ENV_NAME"]
    if not root.exists():
        return []

    if has_layout_env(config["ENV_NAME"]):
        candidates = root.glob("*/*/*/graph*/*.pkl")
    else:
        candidates = root.glob("ik*/*/graph*/*.pkl")

    target_ckpt = int(config["TRAIN_KWARGS"]["ckpt_id"])
    target_partial_obs = bool(config["ENV_KWARGS"].get("partial_obs", False))

    model_specs = []
    for candidate in candidates:
        spec = parse_model_spec(candidate, config["ENV_NAME"])
        if spec is None:
            continue
        if spec.ckpt_id != target_ckpt:
            continue
        if spec.partial_obs != target_partial_obs:
            continue
        model_specs.append(spec)

    model_specs.sort(
        key=lambda spec: (
            spec.family,
            spec.train_layout or "",
            spec.ik_train,
            spec.graph_net,
            spec.lstm,
            spec.seed,
            str(spec.path),
        )
    )
    return model_specs


def load_model_runtime(spec: ModelSpec, base_config, env):
    runtime_config = copy.deepcopy(base_config)
    runtime_config["GRAPH_NET"] = spec.graph_net
    runtime_config["LSTM"] = spec.lstm
    runtime_config["obs_dim"] = tuple(
        int(dim) for dim in get_observation_space(env, env.agents[0]).shape
    )
    runtime_config["obs_shape"] = runtime_config["obs_dim"]
    runtime_config["layout_name"] = runtime_config["ENV_KWARGS"].get("layout")

    network_cls = ActorCriticE3T if spec.algo == "e3t" else ActorCriticRNN
    network = network_cls(get_action_space(env, "agent_0").n, config=runtime_config)

    with spec.path.open("rb") as handle:
        checkpoint = pickle.load(handle)

    return {
        "spec": spec,
        "network": network,
        "config": runtime_config,
        "params": checkpoint["params"],
    }


def get_rollouts(model_1, model_2, config, env, seed=0):
    def _step(carry, _):
        params_1, params_2, env_state, last_obs, last_done, hstate_1, hstate_2, rng = carry

        rng, policy_rng = jax.random.split(rng)
        obs_batch = jnp.stack([last_obs[a].flatten() for a in env.agents])
        agent_positions = get_stacked_agent_positions(
            env_state, config["ENV_NAME"], env.agents
        )
        ac_in = (
            obs_batch[jnp.newaxis, :],
            last_done[jnp.newaxis, :],
            agent_positions[jnp.newaxis, :],
        )

        res_1 = model_1["network"].apply(params_1, hstate_1, ac_in)
        hstate_1, pi_1 = res_1[0], res_1[1]
        pi_1 = distrax.Categorical(logits=pi_1.logits * config["TEST_KWARGS"]["beta"])

        res_2 = model_2["network"].apply(params_2, hstate_2, ac_in)
        hstate_2, pi_2 = res_2[0], res_2[1]
        pi_2 = distrax.Categorical(logits=pi_2.logits * config["TEST_KWARGS"]["beta"])

        action_1 = pi_1.sample(seed=policy_rng)[0]
        action_2 = pi_2.sample(seed=policy_rng)[0]
        if config["TEST_KWARGS"]["argmax"]:
            action_1 = jnp.argmax(pi_1.probs, axis=2)[0]
            action_2 = jnp.argmax(pi_2.probs, axis=2)[0]

        env_act = {env.agents[0]: action_1[0], env.agents[1]: action_2[1]}

        rng, step_rng = jax.random.split(rng)
        obsv, env_state, reward, done, _ = env.step(step_rng, env_state, env_act)
        done_batch = jnp.array([done[a] for a in env.agents])
        carry = (
            params_1,
            params_2,
            env_state,
            obsv,
            done_batch,
            hstate_1,
            hstate_2,
            rng,
        )
        return carry, reward[env.agents[0]]

    def get_single_rollout(rng):
        rng, reset_rng = jax.random.split(rng)
        obsv, env_state = env.reset(reset_rng)
        init_hstate_1 = ScannedRNN.initialize_carry(
            env.num_agents, model_1["config"]["GRU_HIDDEN_DIM"]
        )
        init_hstate_2 = ScannedRNN.initialize_carry(
            env.num_agents, model_2["config"]["GRU_HIDDEN_DIM"]
        )
        done_batch = jnp.zeros(env.num_agents, dtype=bool)
        init_carry = (
            model_1["params"],
            model_2["params"],
            env_state,
            obsv,
            done_batch,
            init_hstate_1,
            init_hstate_2,
            rng,
        )
        _, rewards = jax.lax.scan(_step, init_carry, None, config["NUM_STEPS"])
        return rewards.sum()

    rng = jax.random.PRNGKey(seed)
    rollout_fn = jax.jit(jax.vmap(get_single_rollout, in_axes=(0,)))
    rollout_keys = jax.random.split(rng, config["TEST_KWARGS"]["num_trajs"])
    return rollout_fn(rollout_keys)


@hydra.main(version_base=None, config_path="config", config_name="ippo_final")
def main(config):
    config = OmegaConf.to_container(config)
    config["ENV_KWARGS"]["shuffle_inv_and_pot"] = False
    config["ENV_KWARGS"]["check_held_out"] = False

    env = initialize_environment(config)
    env = wrap_env(env, config)

    model_specs = discover_models(config)
    if len(model_specs) == 0:
        print("No local checkpoints found for test_all_models_cross.")
        print(
            f"Searched under ckpts/ippo/{config['ENV_NAME']} "
            f"for ckpt_id={config['TRAIN_KWARGS']['ckpt_id']}."
        )
        return

    print(f"Discovered {len(model_specs)} local checkpoints.")
    loaded_models = [load_model_runtime(spec, config, env) for spec in model_specs]

    records = []
    for model_1 in tqdm(loaded_models, desc="model_1"):
        for model_2 in loaded_models:
            rewards = get_rollouts(model_1, model_2, config, env)
            spec_1 = model_1["spec"]
            spec_2 = model_2["spec"]
            for reward in rewards:
                records.append(
                    {
                        "eval_env": config["ENV_NAME"],
                        "eval_layout": config["ENV_KWARGS"].get("layout"),
                        "seed_1": spec_1.seed,
                        "seed_2": spec_2.seed,
                        "reward": float(reward),
                        "family_1": spec_1.family,
                        "family_2": spec_2.family,
                        "algo_1": spec_1.algo,
                        "algo_2": spec_2.algo,
                        "graph_1": spec_1.graph_net,
                        "graph_2": spec_2.graph_net,
                        "lstm_1": spec_1.lstm,
                        "lstm_2": spec_2.lstm,
                        "ik_train_1": spec_1.ik_train,
                        "ik_train_2": spec_2.ik_train,
                        "train_layout_1": spec_1.train_layout,
                        "train_layout_2": spec_2.train_layout,
                        "reset_fn_1": spec_1.reset_fn,
                        "reset_fn_2": spec_2.reset_fn,
                        "partial_obs_1": spec_1.partial_obs,
                        "partial_obs_2": spec_2.partial_obs,
                        "oracle_1": spec_1.oracle,
                        "oracle_2": spec_2.oracle,
                        "finetune_1": spec_1.finetune,
                        "finetune_2": spec_2.finetune,
                        "incentivize_strat_1": spec_1.incentivize_strat,
                        "incentivize_strat_2": spec_2.incentivize_strat,
                        "ckpt_id_1": spec_1.ckpt_id,
                        "ckpt_id_2": spec_2.ckpt_id,
                        "path_1": str(spec_1.path),
                        "path_2": str(spec_2.path),
                    }
                )

    df = pd.DataFrame.from_records(records)
    save_dir = Path("analysis_results") / "csvs"
    save_dir.mkdir(parents=True, exist_ok=True)
    save_name = save_dir / f"test_all_models_cross_{config['ENV_NAME']}.csv"
    df.to_csv(save_name, index=False)
    print(f"Saved {len(df)} rows to {save_name}")


if __name__ == "__main__":
    main()
