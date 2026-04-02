import os


def _clean_optional(value):
    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None
    return value


def _layout_tag(config):
    env_kwargs = config.get("ENV_KWARGS", {})
    if env_kwargs.get("random_reset"):
        return f"proc-{env_kwargs.get('random_reset_fn', 'reset_all')}"
    return str(env_kwargs.get("layout", config.get("ENV_NAME", "env")))


def _train_mode_tag(config):
    train_kwargs = config.get("TRAIN_KWARGS", {})
    tags = []
    if config.get("ENV_KWARGS", {}).get("random_reset"):
        tags.append("cec")
    else:
        tags.append("single")
    if train_kwargs.get("finetune"):
        tags.append("ft")
    if config.get("GRAPH_NET"):
        tags.append("graph")
    if not config.get("LSTM", True):
        tags.append("no-lstm")
    if config.get("FCP_KWARGS", {}).get("train_oracle") and config.get("FCP"):
        tags.append("oracle")
    return "-".join(tags)


def build_wandb_init_kwargs(config, algo_name, tags):
    project = (
        _clean_optional(config.get("PROJECT"))
        or _clean_optional(os.environ.get("WANDB_PROJECT"))
        or "cec-formal-repro"
    )
    entity = (
        _clean_optional(config.get("ENTITY"))
        or _clean_optional(os.environ.get("WANDB_ENTITY"))
    )
    mode = (
        _clean_optional(config.get("WANDB_MODE"))
        or _clean_optional(os.environ.get("WANDB_MODE"))
        or "disabled"
    )
    anonymous = (
        _clean_optional(config.get("WANDB_ANONYMOUS"))
        or _clean_optional(os.environ.get("WANDB_ANONYMOUS"))
    )

    group = (
        f"{algo_name}-"
        f"{config['ENV_NAME']}-"
        f"{_layout_tag(config)}-"
        f"{_train_mode_tag(config)}"
    )
    name = (
        f"{group}-"
        f"seed{config['SEED']}-"
        f"ckpt{config['TRAIN_KWARGS']['ckpt_id']}"
    )

    init_kwargs = {
        "project": project,
        "tags": tags,
        "config": config,
        "mode": mode,
        "group": group,
        "name": name,
        "job_type": "train",
    }
    if entity is not None:
        init_kwargs["entity"] = entity
    if anonymous is not None:
        init_kwargs["anonymous"] = anonymous
    return init_kwargs
