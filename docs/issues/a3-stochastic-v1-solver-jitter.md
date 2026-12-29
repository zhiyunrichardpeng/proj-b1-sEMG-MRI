# a3-stochastic-V1 solver jitter

Open · Solver and simulation team · Upstream project `eugene-lab-fall26/nikolay`

## Reported evidence

For a trajectory $x_0,\ldots,x_T$, the wasted-motion ratio is cumulative path length divided by net displacement,

$$
R = \frac{\sum_{t=1}^{T}\|x_t-x_{t-1}\|_2}{\|x_T-x_0\|_2}.
$$

A direct path without reversals scores 1.0×. Use the same state coordinates, sample cadence and norm for each replay. Flag zero net displacement as undefined and inspect stationary drift separately.

| Run | Expression | Steps | Wasted-motion ratio |
| --- | --- | ---: | ---: |
| `hpy` | `AU6_12_25` | 1,772 | 2.619× |
| `au6` | AU6 | 323 | 3.076× |
| `au12` | AU12 | 530 | 2.775× |

The solver travels nearly three times the direct distance. Inspect successive step directions for reversals because curved motion also increases this ratio. Solver iterations do not establish elapsed physiological time.

## Upstream audit findings

- Unregularized stochastic updates can reverse direction from one step to the next.
- A hardcoded `activation = 0.8` fires all muscles simultaneously. In the reported smile trace the lips reach 50% excursion at 20% progress, versus the audit's human reference of 40–45%. Check timing against the same smile onset and peak definitions.
- The pure LBS proxy has no damping or temporal velocity penalty to suppress oscillations.

Treat these as candidate contributors. Replay each change separately with fixed seeds and identical targets to isolate its effect.

## Fix and acceptance checklist

- [ ] **Solver** — Add $\lambda_1 \|\Delta a_t\|^2 + \lambda_2 \|\Delta^2 a_t\|^2$ to the loss for activation vector $a_t$. Tune both weights against endpoint error and path length.
- [ ] **Solver** — Test momentum or trust-region step damping. Log proposed and accepted step lengths and direction reversals.
- [ ] **Simulation** — Replace simultaneous excitation with muscle-specific ramps. Test the Mimetic 2015 latency order using zygomaticus onset as time zero, OOC at +35 ms (0.035 s) and OOR at +188 ms (0.188 s). Verify the reference timing before applying it to other expressions.
- [ ] **CI** — Require `wasted_motion_ratio <= 1.25` (1.25×) for each moving run. Fail on missing or nonfinite ratios. Retain endpoint accuracy checks so reduced excursion cannot hide a regression.

Attach the upstream revision, seeds, activation traces, per-run ratios, endpoint errors and smile half-excursion times to the fix. Compare against the three baselines above before closing.
