import numpy as np


class ResearchEnv:
    """
    Episodic environment for the RL orchestrator.
    One episode = answer one synthetic question.
    """

    def __init__(self, qa_dataset, max_steps=10, state_dim=64):
        """
        qa_dataset: list of (question, answer) pairs
        """
        self.qa_dataset = qa_dataset
        self.max_steps = max_steps
        self.state_dim = state_dim

        self.current_question = None
        self.current_answer_gt = None
        self.step_count = 0

        # internal state representation
        self.state_vec = None
        self.has_summary = False
        self.has_docs = False
        self.last_critic_score = 0.0

    def reset(self, idx=None):
        """
        Start a new episode.
        If idx is None, randomly choose a QA pair.
        """
        if idx is None:
            idx = np.random.randint(0, len(self.qa_dataset))

        q, a = self.qa_dataset[idx]
        self.current_question = q
        self.current_answer_gt = a
        self.step_count = 0
        self.has_summary = False
        self.has_docs = False
        self.last_critic_score = 0.0

        question_embed = self._text_embed(q)
        self.state_vec = self._build_state(question_embed)
        return self.state_vec

    def _text_embed(self, text):
        """
        Simple deterministic "embedding":
        - seed RNG from hash(text)
        - return 32-dim Gaussian vector
        This makes experiments reproducible without external models.
        """
        rng = np.random.RandomState(abs(hash(text)) % (2**32))
        return rng.normal(size=(32,))

    def _build_state(self, question_embed):
        """
        Combine question embedding with meta-features into fixed-size state vector.
        """
        meta = np.array(
            [
                self.step_count / self.max_steps,
                float(self.has_docs),
                float(self.has_summary),
                self.last_critic_score,
            ],
            dtype=np.float32,
        )
        vec = np.concatenate([question_embed, meta])

        # zero-pad or truncate to state_dim
        if len(vec) < self.state_dim:
            vec = np.pad(vec, (0, self.state_dim - len(vec)))
        else:
            vec = vec[: self.state_dim]

        return vec.astype(np.float32)

    def step(self, action, orchestrator_outputs):
        """
        Apply a high-level action.

        Parameters
        ----------
        action : int
            Index into the orchestrator's ACTIONS list.
        orchestrator_outputs : dict
            Keys may include:
            - 'summary'
            - 'critic_score'
            - 'docs'
            - 'final_answer'

        Returns
        -------
        next_state, reward, done, info
        """
        self.step_count += 1
        done = False
        reward = 0.0

        # Update internal flags based on outputs
        if "docs" in orchestrator_outputs and orchestrator_outputs["docs"]:
            self.has_docs = True

        if "summary" in orchestrator_outputs and orchestrator_outputs["summary"]:
            self.has_summary = True

        if "critic_score" in orchestrator_outputs:
            self.last_critic_score = orchestrator_outputs["critic_score"]

        # Base step cost to encourage shorter workflows
        reward -= 0.01

        # If final answer is provided, episode ends and we score it
        if "final_answer" in orchestrator_outputs:
            done = True
            answer = orchestrator_outputs["final_answer"]
            answer_score = self._answer_similarity(answer, self.current_answer_gt)
            # Reward encourages correctness, penalizes longer episodes
            reward += 1.0 * answer_score
            reward -= 0.001 * self.step_count

        # Force stop if max_steps reached
        if self.step_count >= self.max_steps:
            done = True

        # Rebuild state vector
        question_embed = self._text_embed(self.current_question)
        self.state_vec = self._build_state(question_embed)
        return self.state_vec, reward, done, {}

    def _answer_similarity(self, pred, gt):
        """
        Simple lexical metric: Jaccard similarity over whitespace tokens.
        If both contain the key token (e.g., CODE_i), similarity = 1.
        """
        pred_tokens = set(pred.lower().split())
        gt_tokens = set(gt.lower().split())
        if not pred_tokens or not gt_tokens:
            return 0.0
        inter = len(pred_tokens & gt_tokens)
        union = len(pred_tokens | gt_tokens)
        return inter / union
