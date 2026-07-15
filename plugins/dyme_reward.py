"""ms-swift plugin for the paper-aligned DyME-GRPO reward."""

from __future__ import annotations

import os
from typing import Any, Iterable, List, Mapping

from swift.plugin import ORM, orms

from emoomni.dyme import DyMEConfig, compute_reward_components


class DyMERewardORM(ORM):
    # Detected by the EmoOmni ms-swift patch. The trainer then attaches
    # old-policy token probabilities and full-vocabulary entropies.
    requires_token_stats = True

    def __init__(self, tokenizer: Any):
        self.tokenizer = tokenizer
        self.config = DyMEConfig(alpha=float(os.getenv("EMOOMNI_DYME_ALPHA", "0.1")))

    def __call__(
        self,
        completions: Iterable[Any],
        solution: Iterable[Any],
        emoomni_token_stats: Iterable[Mapping[str, Any]],
        **kwargs: Any,
    ) -> List[float]:
        del kwargs
        rewards = []
        for completion, target, stats in zip(completions, solution, emoomni_token_stats):
            result = compute_reward_components(
                completion=str(completion),
                solution=target,
                token_stats=stats,
                tokenizer=self.tokenizer,
                config=self.config,
            )
            rewards.append(result.total_reward)
        return rewards


orms["dyme_reward"] = DyMERewardORM
