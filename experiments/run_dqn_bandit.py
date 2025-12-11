import os
import numpy as np
import matplotlib.pyplot as plt

from research_env import ResearchEnv
from rl.dqn import DQNAgent
from rl.bandit import LinUCBBandit
from orchestrator.controller import Orchestrator

from agents.search_agent import SearchAgent
from agents.doc_reader_agent import DocReaderAgent
from agents.summarizer_agent import SummarizerAgent
from agents.synthesizer_agent import SynthesizerAgent


def build_dummy_qa_dataset(n=200):
    """
    Build a synthetic QA dataset of the form:
      Q: "What is the code for item i?"
      A: "CODE_i"
    """
    dataset = []
    for i in range(n):
        q = f"What is the code for item {i}?"
        a = f"CODE_{i}"
        dataset.append((q, a))
    return dataset


def train_rl_agent(
    n_train=150,
    n_test=50,
    n_episodes=1000,
    max_steps=10,
    state_dim=64,
    bandit_context_dim=32,
):
    """
    Train the DQN + LinUCB agent and evaluate against a fixed baseline.
    """

    # 1. Build dataset and split
    qa_dataset = build_dummy_qa_dataset(n_train + n_test)
    train_set = qa_dataset[:n_train]
    test_set = qa_dataset[n_train:]

    # 2. Environment
    env = ResearchEnv(train_set, max_steps=max_steps, state_dim=state_dim)

    # 3. RL agents
    n_actions = len(Orchestrator.ACTIONS)
    dqn_agent = DQNAgent(state_dim=state_dim, n_actions=n_actions)
    bandit = LinUCBBandit(n_arms=3, context_dim=bandit_context_dim, alpha=1.0)
    orchestrator = Orchestrator(env, dqn_agent, bandit)

    rewards = []

    # 4. Training loop
    for ep in range(n_episodes):
        ep_reward, done = orchestrator.run_episode(train=True, max_steps=max_steps)
        rewards.append(ep_reward)

        if (ep + 1) % 50 == 0:
            avg_r = np.mean(rewards[-50:])
            print(
                f"[TRAIN] Episode {ep+1:4d}, "
                f"avg reward (last 50): {avg_r:.3f}, "
                f"epsilon: {dqn_agent.epsilon:.3f}"
            )

    # 5. Save models + training curve
    os.makedirs("results", exist_ok=True)

    # Save DQN weights
    dqn_path = os.path.join("results", "dqn_policy.pt")
    import torch

    torch.save(dqn_agent.policy_net.state_dict(), dqn_path)
    print(f"Saved DQN policy to {dqn_path}")

    # Plot training rewards
    plt.figure()
    plt.plot(rewards, label="Episode Reward")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title("Training Reward Curve (DQN + LinUCB)")
    plt.grid(True)
    plt.legend()
    curve_path = os.path.join("results", "training_rewards.png")
    plt.savefig(curve_path, bbox_inches="tight")
    plt.close()
    print(f"Saved training curve to {curve_path}")

    # 6. Evaluate learned policy on test set
    dqn_agent.set_eval_mode()

    test_env = ResearchEnv(test_set, max_steps=max_steps, state_dim=state_dim)
    test_bandit = LinUCBBandit(n_arms=3, context_dim=bandit_context_dim, alpha=1.0)
    test_orchestrator = Orchestrator(test_env, dqn_agent, test_bandit)

    n_eval_episodes = len(test_set)
    rl_rewards = []
    for i in range(n_eval_episodes):
        r, done = test_orchestrator.run_episode(
            question_idx=i, max_steps=max_steps, train=False
        )
        rl_rewards.append(r)

    avg_rl_reward = float(np.mean(rl_rewards))
    print(f"[EVAL] RL policy average reward on test set: {avg_rl_reward:.3f}")

    # 7. Baseline: fixed 3-step pipeline (SEARCH -> SUMMARIZE -> STOP_AND_ANSWER)
    baseline_rewards = evaluate_fixed_pipeline(test_set, max_steps=max_steps)
    avg_baseline_reward = float(np.mean(baseline_rewards))
    print(
        f"[EVAL] Fixed baseline average reward on test set: {avg_baseline_reward:.3f}"
    )

    return {
        "train_rewards": rewards,
        "rl_test_rewards": rl_rewards,
        "baseline_test_rewards": baseline_rewards,
    }


def evaluate_fixed_pipeline(test_set, max_steps=10):
    """
    Baseline: simple hand-crafted pipeline:

      For each question:
        1) SEARCH with "WEB_SEARCH"
        2) SUMMARIZE
        3) STOP_AND_ANSWER

    No learning, no bandit, no DQN.
    """
    env = ResearchEnv(test_set, max_steps=max_steps, state_dim=64)

    search_agent = SearchAgent()
    doc_reader = DocReaderAgent()
    summarizer = SummarizerAgent()
    synthesizer = SynthesizerAgent()

    # Map action names to indices based on Orchestrator.ACTIONS
    action_to_idx = {name: i for i, name in enumerate(Orchestrator.ACTIONS)}

    rewards = []

    for idx in range(len(test_set)):
        state = env.reset(idx)
        total_reward = 0.0

        question, _ = test_set[idx]

        # Step 1: SEARCH (use web search)
        docs = [doc_reader.read(d) for d in search_agent.search_web(question)]
        outputs = {"docs": docs}
        _, r1, done1, _ = env.step(action_to_idx["SEARCH"], outputs)
        total_reward += r1
        if done1:
            rewards.append(total_reward)
            continue

        # Step 2: SUMMARIZE
        summary = summarizer.summarize(docs)
        outputs = {"summary": summary}
        _, r2, done2, _ = env.step(action_to_idx["SUMMARIZE"], outputs)
        total_reward += r2
        if done2:
            rewards.append(total_reward)
            continue

        # Step 3: STOP_AND_ANSWER
        final_answer = synthesizer.answer(question, docs, summary)
        outputs = {"final_answer": final_answer}
        _, r3, done3, _ = env.step(action_to_idx["STOP_AND_ANSWER"], outputs)
        total_reward += r3

        rewards.append(total_reward)

    return rewards


if __name__ == "__main__":
    results = train_rl_agent()
    # Optionally, you can also save results arrays as .npy for further analysis:
    os.makedirs("results", exist_ok=True)
    np.save("results/train_rewards.npy", np.array(results["train_rewards"]))
    np.save("results/rl_test_rewards.npy", np.array(results["rl_test_rewards"]))
    np.save("results/baseline_test_rewards.npy", np.array(results["baseline_test_rewards"]))
    print("Saved reward arrays to 'results/'")
