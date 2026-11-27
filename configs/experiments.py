"""All experiments of the final study in one place.

Each experiment varies ONE thing relative to BASE. Conditions that end up identical
to BASE (e.g. gap=8 in the distance sweep and cost=0.1 in the cost sweep) share the
same trained models, so nothing is trained twice.
"""

BASE = dict(
    size=60, horizon=300, background=0.05, uptake_rate=1.0, growth_cost=0.10,
    resource_mult=1.0, layout="lattice", lattice_gap=8, lattice_radius=4,
    lattice_strength=0.8, lattice_resource=8.0, include_position=False,
    regen_rate=0.0, env_type="single",
)

SEEDS = [0, 1, 2, 3, 4]

# Generalisation experiments use a 50x50 grid with 4 random patches.
GEN = dict(BASE, size=50, layout="random", n_patches=4)

EXPERIMENTS = {
    # H1 (MVT): patches further apart -> stay longer
    "distance": dict(var="lattice_gap", values=[4, 8, 12, 16], base=BASE, algo="ppo"),
    # H2 (MVT): a growth cost paid everywhere should NOT change residence,
    #           but should change when the root stops growing
    "cost": dict(var="growth_cost", values=[0.0, 0.05, 0.10, 0.20, 0.30], base=BASE, algo="ppo"),
    # H3 (MVT): richer patches (bigger pools) -> stay longer
    "resource": dict(var="resource_mult", values=[0.5, 1.0, 2.0], base=BASE, algo="ppo"),
    # Generalisation: trained on many random layouts, no absolute position
    "gen_random": dict(var=None, values=[None], base=GEN, algo="ppo"),
    # Same, with memory (LSTM policy)
    "gen_random_lstm": dict(var=None, values=[None], base=GEN, algo="recurrent"),
    # The old (v2-style) setup: one fixed layout + absolute position -> expected to memorise
    "gen_fixed_pos": dict(var=None, values=[None],
                          base=dict(GEN, layout="classic", include_position=True), algo="ppo"),
}

# ----------------------------------------------------------------- phase 2 (future work)
# 3D soil: spherical patches (radius 3) on a jittered 3D lattice in a 26^3 volume.
# Same s0, R0, cost and horizon as BASE, so the gain curve and MVT maths are identical.
SOIL3D = dict(BASE, env_type="3d", size=26, lattice_radius=3, lattice_gap=6)
# Branching: up to 6 tips share one 300-decision budget; a lateral costs 0.2 extra.
BRANCHING = dict(BASE, env_type="branching", max_tips=6, branch_cost=0.2)

EXPERIMENTS.update({
    # Nutrient resupply (diffusion refilling depleted patches)
    "regen": dict(var="regen_rate", values=[0.0, 0.005, 0.02], base=BASE, algo="ppo", phase=2),
    # Memory (POMDP): LSTM policy on the base MVT condition
    "base_lstm": dict(var=None, values=[None], base=BASE, algo="recurrent", phase=2),
    # Off-policy value-based learner on the base condition (SAC needs continuous actions;
    # DQN is the standard off-policy method for this discrete action space)
    "base_dqn": dict(var=None, values=[None], base=BASE, algo="dqn", phase=2),
    # Branching roots: cheap vs expensive laterals
    "branching": dict(var="branch_cost", values=[0.05, 0.2], base=BRANCHING, algo="ppo", phase=2),
    # 3D soil: distance sweep (does residence get closer to MVT without 2D self-blocking?)
    "soil3d": dict(var="lattice_gap", values=[3, 6, 9], base=SOIL3D, algo="ppo", phase=2),
})

DQN_KW = dict(
    learning_rate=1e-4, buffer_size=100_000, learning_starts=10_000, batch_size=128,
    gamma=0.99, train_freq=4, gradient_steps=1, target_update_interval=2_000,
    exploration_fraction=0.2, exploration_final_eps=0.02, policy_kwargs=dict(net_arch=[64, 64]),
)

# held-out test layouts for the generalisation experiments
N_TEST_LAYOUTS = 50
TEST_LAYOUT_SEED = 999_000
EVAL_SEEDS = list(range(100_000, 100_100))     # 100 evaluation episodes
TUNE_SEEDS = list(range(0, 50))                # for tuning the MVT baseline threshold

PPO_KW = dict(
    n_steps=512, batch_size=256, n_epochs=10, learning_rate=3e-4, gamma=0.99,
    gae_lambda=0.95, clip_range=0.2, ent_coef=0.01, policy_kwargs=dict(net_arch=[64, 64]),
)
RECURRENT_KW = dict(
    n_steps=256, batch_size=256, n_epochs=10, learning_rate=3e-4, gamma=0.99,
    gae_lambda=0.95, clip_range=0.2, ent_coef=0.01,
)
N_ENVS = 8
TIMESTEPS = 1_000_000


def env_config(exp_name, value):
    e = EXPERIMENTS[exp_name]
    cfg = dict(e["base"])
    if e["var"] is not None:
        cfg[e["var"]] = value
    return cfg


def run_name(exp_name, value, seed):
    """Name runs by how they differ from BASE so identical conditions are shared."""
    e = EXPERIMENTS[exp_name]
    cfg = env_config(exp_name, value)
    if e["base"] is BASE:
        diff = {k: v for k, v in cfg.items() if BASE.get(k) != v}
        cond = "base" if not diff else "_".join(f"{k}{v}" for k, v in sorted(diff.items()))
    elif e["var"] is not None:
        cond = f"{exp_name}_{e['var']}{value}"
    else:
        cond = exp_name
    return f"{cond}__{e['algo']}__s{seed}"


def all_runs():
    """Unique (run_name, cfg, algo, seed) across all experiments."""
    seen = {}
    for name, e in EXPERIMENTS.items():
        for v in e["values"]:
            for s in SEEDS:
                rn = run_name(name, v, s)
                if rn not in seen:
                    seen[rn] = dict(run=rn, cfg=env_config(name, v), algo=e["algo"], seed=s)
    return list(seen.values())


def index():
    """Every (experiment, variable, value, seed, run_name) -- used by the analysis."""
    rows = []
    for name, e in EXPERIMENTS.items():
        for v in e["values"]:
            for s in SEEDS:
                rows.append(dict(exp=name, var=e["var"], value=v, seed=s,
                                 run=run_name(name, v, s), algo=e["algo"]))
    return rows


def condition_key(exp_name, value):
    """Run name without the algo/seed suffix -- used to name baseline results."""
    return run_name(exp_name, value, 0).split("__")[0]
