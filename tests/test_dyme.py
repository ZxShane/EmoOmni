#!/usr/bin/env python3

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from emoomni.dyme import DyMEConfig, compute_reward_components, has_omnicot_format


class CharacterTokenizer:

    def encode(self, text, add_special_tokens=False):
        del add_special_tokens
        return [ord(char) for char in text]

    def decode(self, ids, skip_special_tokens=False):
        del skip_special_tokens
        return "".join(chr(int(token_id)) for token_id in ids)


def stats_for(text, logp=-1.0, entropy=2.0):
    tokenizer = CharacterTokenizer()
    ids = tokenizer.encode(text)
    return {
        "token_ids": ids,
        "logps": [logp] * len(ids),
        "entropies": [entropy] * len(ids),
    }


def main():
    tokenizer = CharacterTokenizer()
    completion = (
        "<think>[vision] face [audio] voice [dialogue] words "
        "[analysis] combined evidence</think><answer>happy</answer>"
    )
    result = compute_reward_components(completion, "happy", stats_for(completion), tokenizer, DyMEConfig(alpha=0.1))
    assert has_omnicot_format(completion)
    assert result.format_reward == 1.0
    assert result.accuracy_reward == 1.0
    assert math.isclose(result.vision_probability, math.exp(-1.0))
    assert math.isclose(result.audio_probability, math.exp(-1.0))
    assert math.isclose(result.answer_probability, math.exp(-1.0))
    assert math.isclose(result.modality_reward, (1 - math.exp(-1.0)) * 2.0)
    assert math.isclose(result.total_reward, 1.0 + 0.1 * result.modality_reward)

    wrong = compute_reward_components(completion, "sad", stats_for(completion), tokenizer)
    assert wrong.accuracy_reward == 0.0
    assert wrong.answer_probability == 0.0
    assert math.isclose(wrong.total_reward, 0.2)

    bad_order = completion.replace("[vision] face [audio] voice", "[audio] voice [vision] face")
    bad = compute_reward_components(bad_order, "happy", stats_for(bad_order), tokenizer)
    assert bad.format_reward == 0.0

    missing = "<think>[vision] face [analysis] evidence</think><answer>happy</answer>"
    no_audio = compute_reward_components(missing, "happy", stats_for(missing), tokenizer)
    assert no_audio.modality_reward == 0.0
    assert no_audio.total_reward == 0.0
    print("DyME tests OK")


if __name__ == "__main__":
    main()
