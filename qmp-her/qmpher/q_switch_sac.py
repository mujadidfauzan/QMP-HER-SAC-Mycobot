from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch as th
from stable_baselines3 import SAC
from stable_baselines3.common.utils import obs_as_tensor

from .primitives import PrimitiveCandidate, PrimitiveEnsemble
from .utils import call_vec_env_method, first_env_from_vec


SHORT_LABELS = {
    "primitive_grasp": "pg",
    "primitive_insert": "pi",
    "target_policy": "tp",
    "zero_action": "zero",
}


def _short_label(label: str) -> str:
    return SHORT_LABELS.get(str(label), str(label).replace("/", "_").replace(" ", "_"))


@dataclass
class QSwitchConfig:
    """Small set of knobs needed by the QMP-HER selector.

    QMP-HER works by asking primitive policies and the learned SAC actor for
    candidate actions, then letting the SAC critic choose the action with the
    highest Q value. Extra training shortcuts were removed so the
    implementation follows that idea directly.
    """

    enabled: bool = True
    include_zero_action: bool = False
    epsilon_initial: float = 0.20
    epsilon_final: float = 0.02
    epsilon_decay_steps: int = 100_000
    q_aggregation: str = "min"
    use_target_critic_for_selection: bool = True
    debug_to_env: bool = True


class QSwitchSAC(SAC):
    """SAC that executes the best action among primitive and actor candidates."""

    def __init__(
        self,
        *args: Any,
        primitive_ensemble: PrimitiveEnsemble | None = None,
        qswitch_config: QSwitchConfig | None = None,
        **kwargs: Any,
    ):
        self.primitive_ensemble = primitive_ensemble
        self.qswitch_config = qswitch_config or QSwitchConfig()
        self._qswitch_rng = np.random.default_rng()
        self.last_qswitch_debug: dict[str, Any] = {}
        super().__init__(*args, **kwargs)

    def _excluded_save_params(self) -> list[str]:
        excluded = super()._excluded_save_params()
        return excluded + ["primitive_ensemble", "_qswitch_rng"]

    def set_qswitch_ensemble(
        self,
        primitive_ensemble: PrimitiveEnsemble | None,
        qswitch_config: QSwitchConfig | None = None,
    ) -> None:
        self.primitive_ensemble = primitive_ensemble
        if qswitch_config is not None:
            self.qswitch_config = qswitch_config

    def _current_epsilon(self) -> float:
        """Linearly decay exploration over candidate actions."""
        config = self.qswitch_config
        if config.epsilon_decay_steps <= 0:
            return float(config.epsilon_final)
        progress = min(
            1.0,
            float(self.num_timesteps) / float(config.epsilon_decay_steps),
        )
        return float(
            config.epsilon_initial
            + progress * (config.epsilon_final - config.epsilon_initial)
        )

    @staticmethod
    def _repeat_obs_for_candidates(obs: Any, n_candidates: int) -> Any:
        """Repeat one state so the critic can score many actions for that state."""
        if isinstance(obs, dict):
            return {
                key: np.repeat(
                    np.asarray(value, dtype=np.float32).reshape(1, -1),
                    n_candidates,
                    axis=0,
                )
                for key, value in obs.items()
            }
        return np.repeat(
            np.asarray(obs, dtype=np.float32).reshape(1, -1),
            n_candidates,
            axis=0,
        )

    @staticmethod
    def _extract_single_obs(last_obs: Any) -> Any:
        """Convert SB3 vectorized observation format into one environment state."""
        if isinstance(last_obs, dict):
            return {
                key: np.asarray(value, dtype=np.float32)[0]
                for key, value in last_obs.items()
            }
        return np.asarray(last_obs[0], dtype=np.float32)

    @staticmethod
    def _primitive_obs_from_single_obs(single_obs: Any) -> np.ndarray:
        """Primitive adapters only need the flat observation part."""
        if isinstance(single_obs, dict):
            return np.asarray(single_obs["observation"], dtype=np.float32).reshape(-1)
        return np.asarray(single_obs, dtype=np.float32).reshape(-1)

    def _candidate_q_values(
        self,
        *,
        obs: Any,
        candidate_actions: np.ndarray,
    ) -> np.ndarray:
        """Return one scalar critic score for every candidate action."""
        obs_batch = self._repeat_obs_for_candidates(obs, candidate_actions.shape[0])

        # SB3 SAC critic expects scaled actions, not raw env-space actions.
        scaled_actions = self.policy.scale_action(candidate_actions)
        obs_tensor = obs_as_tensor(obs_batch, self.device)
        action_tensor = th.as_tensor(scaled_actions, device=self.device).float()

        with th.no_grad():
            critic = self.policy.critic
            if self.qswitch_config.use_target_critic_for_selection and hasattr(
                self.policy,
                "critic_target",
            ):
                critic = self.policy.critic_target

            q_values = critic(obs_tensor, action_tensor)
            q_stack = th.cat([q.reshape(-1, 1) for q in q_values], dim=1)
            if self.qswitch_config.q_aggregation == "mean":
                selected_q = q_stack.mean(dim=1)
            elif self.qswitch_config.q_aggregation == "q1":
                selected_q = q_stack[:, 0]
            else:
                selected_q = q_stack.min(dim=1).values

        return selected_q.detach().cpu().numpy().astype(np.float64)

    def _push_debug(self, debug: dict[str, Any]) -> None:
        self.last_qswitch_debug = debug
        if self.qswitch_config.debug_to_env and self.env is not None:
            call_vec_env_method(self.env, "set_qswitch_debug", debug)

    def _collect_candidates(
        self,
        *,
        obs: Any,
        parent_action: np.ndarray,
        target_env: Any,
    ) -> tuple[list[PrimitiveCandidate], dict[str, Any]]:
        """Collect all primitive actions and the learned actor action."""
        action_shape = tuple(int(v) for v in self.action_space.shape)
        primitive_obs = self._primitive_obs_from_single_obs(obs)
        primitive_candidates: list[PrimitiveCandidate] = []

        if self.primitive_ensemble is not None:
            primitive_candidates = self.primitive_ensemble.candidate_actions(
                current_obs=primitive_obs,
                target_env=target_env,
                expected_action_shape=action_shape,
            )

        candidates = list(primitive_candidates)
        candidates.append(
            PrimitiveCandidate(
                label="target_policy",
                action=np.asarray(parent_action[0], dtype=np.float32).reshape(-1),
                source="target_policy",
            )
        )

        if self.qswitch_config.include_zero_action:
            candidates.append(
                PrimitiveCandidate(
                    label="zero_action",
                    action=np.zeros(action_shape, dtype=np.float32),
                    source="debug",
                )
            )

        return candidates, {
            "primitive_labels": [candidate.label for candidate in primitive_candidates],
        }

    def qswitch_action(
        self,
        *,
        obs: Any,
        parent_action: np.ndarray,
        target_env: Any,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Select one action with the QMP-HER critic rule.

        This method is shared by rollout training and evaluation so both paths
        explain QMP-HER in the same way: gather candidates, score candidates,
        execute the best candidate.
        """
        candidates, candidate_debug = self._collect_candidates(
            obs=obs,
            parent_action=parent_action,
            target_env=target_env,
        )

        if not candidates:
            return parent_action, self.policy.scale_action(parent_action)

        actions = np.asarray(
            [candidate.action for candidate in candidates],
            dtype=np.float32,
        )
        actions = np.clip(actions, self.action_space.low, self.action_space.high)
        labels = [candidate.label for candidate in candidates]
        epsilon = self._current_epsilon()

        if self._qswitch_rng.random() < epsilon:
            # Exploration still chooses a valid candidate action, not arbitrary IK.
            selected_index = int(self._qswitch_rng.integers(0, len(candidates)))
            q_values = np.full(len(candidates), np.nan, dtype=np.float64)
            selection_mode = "epsilon_candidate"
        else:
            q_values = self._candidate_q_values(obs=obs, candidate_actions=actions)
            finite_q = np.isfinite(q_values)
            if np.any(finite_q):
                selected_index = int(np.argmax(np.where(finite_q, q_values, -np.inf)))
                selection_mode = "critic"
            else:
                selected_index = 0
                selection_mode = "critic_fallback"

        selected_action = actions[selected_index].reshape(1, -1)
        selected_buffer_action = self.policy.scale_action(selected_action)
        selected_q = (
            float(q_values[selected_index])
            if np.isfinite(q_values[selected_index])
            else np.nan
        )
        action_norms = np.linalg.norm(actions, axis=1)
        debug = {
            "enabled": int(self.qswitch_config.enabled),
            "num_candidates": int(len(candidates)),
            "candidate_labels": labels,
            "candidate_sources": [candidate.source for candidate in candidates],
            "candidate_q_values": q_values.tolist(),
            "candidate_action_norms": action_norms.tolist(),
            "primitive_errors": (
                list(self.primitive_ensemble.last_errors)
                if self.primitive_ensemble is not None
                else []
            ),
            "selected_index": int(selected_index),
            "selected_label": labels[selected_index],
            "selected_q": selected_q,
            "selected_action_norm": float(action_norms[selected_index]),
            "epsilon": float(epsilon),
            "selection_mode": selection_mode,
            "num_timesteps": int(self.num_timesteps),
            "target_included": int("target_policy" in labels),
            **candidate_debug,
        }
        for label in sorted(set(labels + ["target_policy"])):
            metric_label = _short_label(label)
            debug[f"cand_{metric_label}"] = int(label in labels)
            debug[f"sel_{metric_label}"] = int(label == labels[selected_index])
        self._push_debug(debug)

        return selected_action, selected_buffer_action

    def _sample_action(self, learning_starts: int, action_noise=None, n_envs: int = 1):
        parent_action, parent_buffer_action = super()._sample_action(
            learning_starts,
            action_noise,
            n_envs,
        )

        if (
            not self.qswitch_config.enabled
            or self._last_obs is None
            or n_envs != 1
        ):
            return parent_action, parent_buffer_action

        obs = self._extract_single_obs(self._last_obs)
        target_env = first_env_from_vec(self.env)
        return self.qswitch_action(
            obs=obs,
            parent_action=parent_action,
            target_env=target_env,
        )
