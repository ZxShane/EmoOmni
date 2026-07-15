# ms-swift patch

The DyME reward needs the selected-token probability and the Shannon entropy
of the complete vocabulary distribution at each generated token.

The patch targets exactly ms-swift v3.11.1. It makes three minimal changes:

1. Detect rewards declaring requires_token_stats = True.
2. Reuse ms-swift's existing old-policy forward to compute token entropy.
3. Attach masked completion token IDs, selected log-probabilities and entropies
   to the reward call as emoomni_token_stats.

The patch does not globally change model.generation_config and does not retain
full-vocabulary logits after entropy has been computed.

Apply automatically with:

    bash scripts/install_ms_swift.sh

Dynamic sampling and padding-free mode are deliberately rejected for DyME
rewards because they change sample/token alignment. The paper configuration
uses neither option.
