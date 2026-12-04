import numpy as np
SEED=20261008
N_CELL,N_PER,T=50,10,720
def simulate(seed=SEED):
    rng = np.random.default_rng(seed)
    n = N_CELL * N_PER
    latent = np.zeros((n, T, 5))
    observed = np.full_like(latent, np.nan)
    cell = np.repeat(np.arange(N_CELL), N_PER)
    kind = np.tile(np.array([0] * 4 + [1] * 6), N_CELL)
    static = np.zeros((n, 2))
    multipliers = np.zeros((n,2))

    # Shared cell regime: exposure, transport, and a persistent wetness anomaly.
    exposure = rng.uniform(0.72, 1.35, N_CELL)
    transport = rng.uniform(0.58, 1.48, N_CELL)
    wet = np.zeros((N_CELL, T))
    wet[:, 0] = rng.normal(0, 0.24, N_CELL)
    for t in range(1, T):
        wet[:, t] = 0.78 * wet[:, t - 1] + rng.normal(0, 0.15, N_CELL)

    for i in range(n):
        c = cell[i]
        cover = rng.uniform(0.75, 1.25)
        barrier = rng.uniform(0.82, 1.18)
        static[i] = [cover, barrier]
        obj_exp, obj_trans = rng.lognormal(0, 0.075, 2)
        multipliers[i] = [obj_exp,obj_trans]
        crebar = 0.015
        damage = 0.0
        for t in range(T):
            season = 1 + 0.12 * np.sin(2 * np.pi * t / 12)
            # Exposure/wetness/transport -> surface concentration and diffusivity.
            csurf = (0.43 + 0.95 * exposure[c] * obj_exp * season)
            deff = 0.095 * transport[c] * obj_trans * barrier * np.exp(0.68 * wet[c, t])
            # Diffusivity + surface chloride -> inward chloride flux.
            jcl = deff * max(csurf - crebar, 0) * np.exp(-0.55 * cover)
            # Delayed accumulation at rebar -> thresholded degradation.
            crebar = crebar + 0.46 * jcl - 0.014 * crebar
            damage = damage + 0.052 * max(crebar - 0.30, 0) * (1 - damage)
            latent[i, t] = [deff, jcl, csurf, crebar, damage]

    # Moderate channel-specific measurement noise; visibility mask is strict.
    noise_sd = np.array([0.0025, 0.003, 0.015, 0.012, 0.003])
    noisy = np.maximum(latent + rng.normal(0, noise_sd, latent.shape), 0)
    observed[kind == 0, :, :2] = noisy[kind == 0, :, :2]
    observed[kind == 1, :, 2:] = noisy[kind == 1, :, 2:]
    reference = np.stack(
        [np.median(observed[(cell == c) & (kind == 0), :, :2], axis=0)
         for c in range(N_CELL)]
    )
    return dict(latent=latent,noisy=noisy,cell=cell,kind=kind,static=static,exposure=exposure,transport=transport,wet=wet,multipliers=multipliers,noise_sd=noise_sd)
