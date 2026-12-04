# Future age-input interface (definition only)

`age_months = simulation_step_index + 1` is a new synthetic convention. History rows carry their own retained age; for a forecast origin of age a, future horizon h has known age a+h. These deterministic ages require no future measurements. Irregular histories must retain their actual age and elapsed gaps rather than be renumbered.

Candidate normalization: fixed design scaling age_months/720 (no fitted data statistics); alternatively any learned center/scale must fit the future experiment training partition only, then freeze. No choice is implemented in a model here. Missing ages require explicit provenance handling, not inference from latent values.

Original origin_time=t0/31 and all original scalers/checkpoints remain untouched. Existing models cannot be described as using this new age field. Month0 contains only actual pre-loop states and parameters, not invented complete observations. None of this calibrates the process to real bridge months.
