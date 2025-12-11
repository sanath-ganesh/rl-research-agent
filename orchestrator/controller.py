import numpy as np

from agents.search_agent import SearchAgent
from agents.doc_reader_agent import DocReaderAgent
from agents.summarizer_agent import SummarizerAgent
from agents.critic_agent import CriticAgent
from agents.synthesizer_agent import SynthesizerAgent


class Orchestrator:
    """
    RL-based orchestrator that chooses high-level actions
    and uses a contextual bandit for search-tool selection.
    """

    ACTIONS = ["SEARCH", "READ_DOC", "SUMMARIZE", "CRITIQUE", "STOP_AND_ANSWER"]

    def __init__(self, env, dqn_agent, bandit):
        self.env = env
        self.dqn_agent = dqn_agent
        self.bandit = bandit

        self.search_agent = SearchAgent()
        self.doc_reader = DocReaderAgent()
        self.summarizer = SummarizerAgent()
        self.critic = CriticAgent()
        self.synth = SynthesizerAgent()

        self.docs = []
        self.current_summary = ""
        self.last_answer = ""

    def _build_bandit_context(self, state_vec):
        """
        Build a context vector for the bandit from the current state.
        Here we just take the first context_dim entries.
        """
        context_dim = self.bandit.context_dim
        return state_vec[:context_dim]

    def run_episode(self, question_idx=None, max_steps=10, train=True):
        """
        Run a single RL episode.

        Returns
        -------
        total_reward : float
        done : bool
        """
        state = self.env.reset(question_idx)
        self.docs = []
        self.current_summary = ""
        self.last_answer = ""

        total_reward = 0.0
        done = False

        for _ in range(max_steps):
            action_idx = self.dqn_agent.select_action(state)
            action_name = self.ACTIONS[action_idx]
            outputs = {}

            if action_name == "SEARCH":
                # Bandit chooses which search tool to use
                context_vec = self._build_bandit_context(state)
                arm = self.bandit.select_arm(context_vec)
                # map arm -> tool
                if arm == 0:
                    new_docs = self.search_agent.search_web(self.env.current_question)
                elif arm == 1:
                    new_docs = self.search_agent.search_local(self.env.current_question)
                else:
                    new_docs = self.search_agent.search_scholar(self.env.current_question)

                # Read docs (no-op here but could be extended)
                read_contents = [
                    self.doc_reader.read(doc) for doc in new_docs
                ]
                self.docs.extend(read_contents)

                # Simple bandit reward: more docs => slightly higher, capped
                bandit_reward = min(1.0, len(new_docs) / 3.0)
                self.bandit.update(arm, context_vec, bandit_reward)
                outputs["docs"] = self.docs

            elif action_name == "READ_DOC":
                # In a more complex system we'd choose which doc to read;
                # here docs are already strings so we treat this as a small no-op.
                if self.docs:
                    _ = self.doc_reader.read(self.docs[0])
                    outputs["docs"] = self.docs

            elif action_name == "SUMMARIZE":
                if self.docs:
                    self.current_summary = self.summarizer.summarize(self.docs)
                    outputs["summary"] = self.current_summary

            elif action_name == "CRITIQUE":
                text_to_score = self.current_summary or self.last_answer or ""
                score = self.critic.score(text_to_score)
                outputs["critic_score"] = score

            elif action_name == "STOP_AND_ANSWER":
                self.last_answer = self.synth.answer(
                    self.env.current_question, self.docs, self.current_summary
                )
                outputs["final_answer"] = self.last_answer

            next_state, reward, done, _ = self.env.step(action_idx, outputs)
            total_reward += reward

            if train:
                self.dqn_agent.buffer.push(
                    state, action_idx, reward, next_state, float(done)
                )
                self.dqn_agent.optimize()
                self.dqn_agent.update_epsilon()

            state = next_state
            if done:
                break

        return total_reward, done
