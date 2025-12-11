import os
import numpy as np
import matplotlib.pyplot as plt


RESULTS_DIR = "results"
FIG_DIR = os.path.join(RESULTS_DIR, "figures")


def moving_average(x, window=50):
    if len(x) < window:
        return x
    cumsum = np.cumsum(np.insert(x, 0, 0))
    return (cumsum[window:] - cumsum[:-window]) / float(window)


def plot_training_curve():
    train_path = os.path.join(RESULTS_DIR, "train_rewards.npy")
    if not os.path.exists(train_path):
        print(f"Missing {train_path} – run training first.")
        return

    rewards = np.load(train_path)
    smoothed = moving_average(rewards, window=50)

    os.makedirs(FIG_DIR, exist_ok=True)

    plt.figure()
    plt.plot(rewards, alpha=0.3, label="Episode Reward")
    plt.plot(range(49, 49 + len(smoothed)), smoothed, label="Moving Average (50)")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title("Training Reward Curve (DQN + LinUCB)")
    plt.grid(True)
    plt.legend()
    out_path = os.path.join(FIG_DIR, "training_rewards.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_path}")


def plot_rl_vs_baseline():
    rl_path = os.path.join(RESULTS_DIR, "rl_test_rewards.npy")
    base_path = os.path.join(RESULTS_DIR, "baseline_test_rewards.npy")

    if not (os.path.exists(rl_path) and os.path.exists(base_path)):
        print("Missing rl_test_rewards.npy or baseline_test_rewards.npy – run training first.")
        return

    rl_rewards = np.load(rl_path)
    base_rewards = np.load(base_path)

    labels = ["Fixed Pipeline", "DQN + LinUCB"]
    means = [np.mean(base_rewards), np.mean(rl_rewards)]
    stds = [np.std(base_rewards), np.std(rl_rewards)]

    x = np.arange(len(labels))

    os.makedirs(FIG_DIR, exist_ok=True)

    plt.figure()
    plt.bar(x, means, yerr=stds, capsize=5)
    plt.xticks(x, labels)
    plt.ylabel("Performance Score (Reward)")
    plt.title("RL Agent vs Fixed Pipeline on Test Set")
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    out_path = os.path.join(FIG_DIR, "rl_vs_baseline.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_path}")


def plot_histograms():
    rl_path = os.path.join(RESULTS_DIR, "rl_test_rewards.npy")
    base_path = os.path.join(RESULTS_DIR, "baseline_test_rewards.npy")

    if not (os.path.exists(rl_path) and os.path.exists(base_path)):
        print("Missing rl_test_rewards.npy or baseline_test_rewards.npy – run training first.")
        return

    rl_rewards = np.load(rl_path)
    base_rewards = np.load(base_path)

    os.makedirs(FIG_DIR, exist_ok=True)

    plt.figure()
    plt.hist(base_rewards, bins=20, alpha=0.5, label="Fixed Pipeline")
    plt.hist(rl_rewards, bins=20, alpha=0.5, label="DQN + LinUCB")
    plt.xlabel("Performance Score (Reward)")
    plt.ylabel("Count")
    plt.title("Reward Distribution on Test Set")
    plt.legend()
    plt.grid(True)
    out_path = os.path.join(FIG_DIR, "reward_histograms.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_path}")


if __name__ == "__main__":
    plot_training_curve()
    plot_rl_vs_baseline()
    plot_histograms()
