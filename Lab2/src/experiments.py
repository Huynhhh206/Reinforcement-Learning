from src.agents.q_learning import train_q_learning

## q-learning
def run_epsilon_decay_sweep(
    decay_values=(0.99, 0.995, 0.999, 0.9995),
    episodes=5000,
    is_slippery=False,
    seed=42
):
    curves_q_learning = {}

    for decay in decay_values:
        print(f"Running epsilon_decay = {decay}")

        q_table, rewards = train_q_learning(
            episodes=episodes,
            epsilon_decay=decay,
            is_slippery=is_slippery,
            seed=seed
        )

        curves_q_learning[f"Decay {decay}"] = rewards

    return curves_q_learning

## sara