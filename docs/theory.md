# Theory

**Setting.** `y = Hx*` is the LR image. A generative SR model returns `g ~ q(.|y)`; the seeds are drawn without any
access to the truth `x*`. `P` is the orthogonal projector on a frequency ring (or on any subspace). Write
`mu = E[g|y]`, `A = |P mu|^2`, `V = E|P(g - mu)|^2`, and `g_K` for the mean of `K` independent samples.

**1. What changes with the seed says nothing about the scene.** For any fixed `x*`, `E <P(g - mu), P x*> = 0`, because `mu` is the mean of
`g` and `x*` does not depend on the seed. Seed-dependent detail therefore carries no information on the truth, and
one sample cannot have an expected squared error below `V`.

**2. Twin bound.** `E <P g_1, P g_2> = A` for two independent seeds and `E |P g|^2 = A + V`, so `A` and `V` are measured from
twins alone. Then

    <E[P g_K], P x*>                 <P mu, P x*>                    A
    ---------------------------- = ---------------------- <= sqrt( --------- ) = T_K
    sqrt(E|P g_K|^2) |P x*|        sqrt(A + V/K) |P x*|           A + V/K

by the Cauchy-Schwarz inequality. No assumption is made on the generator, the scene or the noise. `T_1` is the square root of
the twin ring correlation `R = A/(A+V)`; `T_2 = sqrt(2R/(1+R))` is the expression used in cryo-EM for the correlation of
a half-map average with a perfect reference (Rosenthal and Henderson, 2003).

**3. Exact factorisation.** The ratio between the true correlation and the bound is
`c = <P mu, P x*>/(|P mu| |P x*|)`, so

    FRC(g_K, x*) = c  x  T_K.

`T_K` measures random hallucination, per image and without a reference. `c` (systematic coherence) measures
what the generator invents identically for every seed; twins cannot see it.

**4. Calibrated generator.** If `x*` is itself distributed as `q(.|y)`, truth and samples are exchangeable and the twin
correlation equals the correlation of one sample with the truth.

**5. Fusion.** Let `x_r` be any regression estimate and let `A, V` be computed on `g - x_r`. The gain minimising the
squared error of `x_r + sum_b lambda_b P_b (g_K - x_r)` is `lambda_b = beta_b A_b/(A_b + V_b/K)` with
`beta_b = <P_b(mu - x_r), P_b(x* - x_r)>/A_b`; `beta = 1` for a calibrated generator. If `x_r` is the MMSE estimate,
orthogonality gives `beta A = 0`: no blend of generated detail can then reduce the squared error.
