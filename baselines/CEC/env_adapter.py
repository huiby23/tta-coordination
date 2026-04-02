import copy
from typing import Dict, Iterable, List

import jax
import jax.numpy as jnp
import numpy as np
from jax_tqdm import scan_tqdm

import jaxmarl
from jaxmarl.environments.overcooked.layouts import (
    overcooked_layouts,
    make_asymm_advantages_9x9,
    make_coord_ring_9x9,
    make_counter_circuit_9x9,
    make_cramped_room_9x9,
    make_forced_coord_9x9,
)
from jaxmarl.environments.overcooked_v2.layouts import overcooked_v2_layouts
from jaxmarl.viz.overcooked_jitted_visualizer import render_fn as render_overcooked
from jaxmarl.viz.overcooked_v2_visualizer import OvercookedV2Visualizer
from jaxmarl.viz.toy_coop_jitted_visualizer import render_fn as render_toy_coop
from jaxmarl.wrappers.baselines import LogWrapper, OvercookedV2LogWrapper


OVERCOOKED_V1 = "overcooked"
OVERCOOKED_V2 = "overcooked_v2"
TOY_COOP = "ToyCoop"


def is_overcooked_v1(env_name: str) -> bool:
    return env_name == OVERCOOKED_V1


def is_overcooked_v2(env_name: str) -> bool:
    return env_name == OVERCOOKED_V2


def is_overcooked_env(env_name: str) -> bool:
    return env_name in {OVERCOOKED_V1, OVERCOOKED_V2}


def has_layout_env(env_name: str) -> bool:
    return is_overcooked_env(env_name)


def get_layout_name(config: Dict) -> str:
    layout_name = config.get("layout_name")
    if layout_name is not None:
        return layout_name
    return config["ENV_KWARGS"].get("layout", "default")


def default_reference_layout(env_name: str) -> str:
    if env_name == OVERCOOKED_V1:
        return "cramped_room_9"
    if env_name == OVERCOOKED_V2:
        return "cramped_room"
    raise ValueError(f"{env_name} does not use a reference overcooked layout")


def build_checkpoint_dir(config: Dict, ik_flag: bool, layout_name: str = None) -> str:
    path = f"ckpts/ippo/{config['ENV_NAME']}"
    if has_layout_env(config["ENV_NAME"]):
        path += f"/{layout_name or get_layout_name(config)}"
    random_reset_fn = config["ENV_KWARGS"].get("random_reset_fn", "reset_all")
    return f"{path}/ik{ik_flag}/{random_reset_fn}/graph{config['GRAPH_NET']}"


def get_env_params(config: Dict) -> Dict | None:
    if config["ENV_NAME"] in {OVERCOOKED_V1, TOY_COOP}:
        return {"random_reset_fn": config["ENV_KWARGS"]["random_reset_fn"]}
    return None


def reset_env(env, key, config: Dict):
    env_params = get_env_params(config)
    if env_params is None:
        return env.reset(key)
    return env.reset(key, params=env_params)


def get_observation_space(env, agent: str):
    try:
        return env.observation_space(agent)
    except TypeError:
        return env.observation_space()


def get_action_space(env, agent: str):
    try:
        return env.action_space(agent)
    except TypeError:
        return env.action_space()


def wrap_env(env, config: Dict, replace_info: bool = False):
    if is_overcooked_v2(config["ENV_NAME"]):
        return OvercookedV2LogWrapper(env, replace_info=replace_info)
    return LogWrapper(
        env,
        replace_info=replace_info,
        env_params=get_env_params(config),
    )


def _populate_overcooked_v1_held_out(env) -> None:
    def reset_env_fn(key):
        def reset_sub_dict(local_key, fn):
            local_key, subkey = jax.random.split(local_key)
            sampled_layout_dict = fn(subkey, ik=True)
            _, temp_state = env.custom_reset(
                local_key,
                layout=sampled_layout_dict,
                random_reset=False,
                shuffle_inv_and_pot=False,
            )
            local_key, _ = jax.random.split(local_key)
            return temp_state, local_key

        asymm_reset, key_out = reset_sub_dict(key, make_asymm_advantages_9x9)
        coord_ring_reset, key_out = reset_sub_dict(key_out, make_coord_ring_9x9)
        counter_circuit_reset, key_out = reset_sub_dict(
            key_out, make_counter_circuit_9x9
        )
        forced_coord_reset, key_out = reset_sub_dict(key_out, make_forced_coord_9x9)
        cramped_room_reset, key_out = reset_sub_dict(key_out, make_cramped_room_9x9)
        layout_resets = [
            asymm_reset,
            coord_ring_reset,
            counter_circuit_reset,
            forced_coord_reset,
            cramped_room_reset,
        ]
        stacked_layout_reset = jax.tree_util.tree_map(
            lambda *x: jnp.stack(x), *layout_resets
        )
        index = jax.random.randint(key_out, (), minval=0, maxval=len(layout_resets))
        return jax.tree_util.tree_map(lambda x: x[index], stacked_layout_reset)

    @scan_tqdm(100)
    def gen_held_out(runner_state, _):
        (i,) = runner_state
        held_out_state = reset_env_fn(jax.random.key(i))
        res = (held_out_state.goal_pos, held_out_state.wall_map, held_out_state.pot_pos)
        return (i + 1,), res

    _, res = jax.lax.scan(gen_held_out, (0,), jnp.arange(100), 100)

    hand_authored = []
    for layout_name, layout_dict in overcooked_layouts.items():
        if "9" not in layout_name:
            continue
        _, held_out_state = env.custom_reset(
            jax.random.PRNGKey(0),
            random_reset=False,
            shuffle_inv_and_pot=False,
            layout=layout_dict,
        )
        hand_authored.append(held_out_state)

    if hand_authored:
        ho_goal = jnp.stack([state.goal_pos for state in hand_authored], axis=0)
        ho_wall = jnp.stack([state.wall_map for state in hand_authored], axis=0)
        ho_pot = jnp.stack([state.pot_pos for state in hand_authored], axis=0)
        env.held_out_goal = jnp.concatenate([res[0], ho_goal], axis=0)
        env.held_out_wall = jnp.concatenate([res[1], ho_wall], axis=0)
        env.held_out_pot = jnp.concatenate([res[2], ho_pot], axis=0)
    else:
        env.held_out_goal, env.held_out_wall, env.held_out_pot = res


def _populate_toycoop_held_out(env) -> None:
    @scan_tqdm(100)
    def gen_held_out_toycoop(runner_state, _):
        (i,) = runner_state
        key = jax.random.key(i)
        state = env.custom_reset_fn(key, random_reset=True)
        res = (state.agent_pos, state.goal_pos, state.other_goal_pos)
        return (i + 1,), res

    _, res = jax.lax.scan(gen_held_out_toycoop, (0,), jnp.arange(100), 100)
    env.held_out_agent_pos, env.held_out_goal_pos, env.held_out_other_goal_pos = res


def build_env_kwargs(config: Dict) -> Dict:
    env_kwargs = copy.deepcopy(config["ENV_KWARGS"])
    env_name = config["ENV_NAME"]
    layout_name = env_kwargs.get("layout")
    if layout_name is not None:
        config["layout_name"] = layout_name

    if is_overcooked_v1(env_name):
        if isinstance(layout_name, str):
            env_kwargs["layout"] = overcooked_layouts[layout_name]
    elif is_overcooked_v2(env_name):
        if isinstance(layout_name, str) and layout_name not in overcooked_v2_layouts:
            raise ValueError(
                f"Unknown overcooked_v2 layout: {layout_name}. "
                f"Available layouts: {sorted(overcooked_v2_layouts.keys())}"
            )
    return env_kwargs


def initialize_environment(config: Dict):
    env = jaxmarl.make(config["ENV_NAME"], **build_env_kwargs(config))

    if is_overcooked_v1(config["ENV_NAME"]):
        _populate_overcooked_v1_held_out(env)
    elif config["ENV_NAME"] == TOY_COOP:
        _populate_toycoop_held_out(env)

    obs_shape = tuple(int(dim) for dim in get_observation_space(env, env.agents[0]).shape)
    config["obs_dim"] = obs_shape
    config["obs_shape"] = obs_shape
    return env


def extract_agent_positions(env_state, env_name: str):
    if is_overcooked_v2(env_name):
        return jnp.stack([env_state.agents.pos.x, env_state.agents.pos.y], axis=-1)
    return env_state.agent_pos


def get_batched_agent_positions(log_state, env_name: str, agents: Iterable[str]):
    base_positions = extract_agent_positions(log_state.env_state, env_name)
    return {agent: base_positions for agent in agents}


def get_stacked_agent_positions(log_state, env_name: str, agents: List[str]):
    base_positions = extract_agent_positions(log_state.env_state, env_name)
    return jnp.stack([base_positions for _ in agents])


def render_env_states(env_name: str, env_states: List, agent_view_size=None):
    if is_overcooked_v2(env_name):
        visualizer = OvercookedV2Visualizer()
        state_seq = jax.tree_util.tree_map(lambda *x: jnp.stack(x), *env_states)
        frames = visualizer.render_sequence(
            state_seq, agent_view_size=agent_view_size
        )
        return [np.asarray(frame) for frame in frames]

    render_fn = render_overcooked if is_overcooked_v1(env_name) else render_toy_coop
    return [np.asarray(render_fn(state)) for state in env_states]
