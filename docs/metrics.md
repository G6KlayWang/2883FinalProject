# Metrics and evaluation protocol

## Units and horizons

Each block stacks five 2-D pusher actions into ten numbers. Prediction horizons are 1, 2, 4, and 8 blocks. Ranking horizons are 1, 2, and 5 blocks (5, 10, and 25 actions).

## Encoder checks

- Coordinate and random-projection **excess kurtosis** describe achieved distribution shape; Gaussian excess kurtosis is zero.
- Feature mean, covariance eigenvalues, and covariance error measure moment matching.
- Frozen linear/MLP pose probes measure information about T position, wrapped angle, and pusher position. Probe fitting and target normalization use training data only.
- A requested target distribution is not evidence that an encoder achieved it. D failed its moment gate and remains an explicitly flagged raw-feature arm. C uses its saved training-fitted whitening transform.

## Known-action prediction

Given two real context frames and known future action blocks, predict future features and decode them with that encoder's frozen probe. Use the same validation windows for both predictors.

**Feature MSE** averages squared feature errors. **Feature ratio** divides predictor feature MSE by copy-last feature MSE within the same encoder space. Copy-last repeats the last observed feature. True-feature probe scores use the actual future encoded images and quantify readout limitations.

**Pose errors** are dimensionless MSE normalized by training target variance. They are not pixels. Pusher errors use only visible rows. The T-angle probe uses the recorded sine/cosine target representation.

## Fixed-candidate ranking

Each task contains 64 recorded sequences (one expert plus 63 distractors) and four additional diagnostic candidates. **Expert rank** is its rank among the 64 recorded sequences, lower is better. A uniformly random rank has mean 32.5. The historical protocol threshold is 6.4.

**Selection success** chooses the smallest feature-goal distance among the 63 distractors, then evaluates the chosen sequence's actual physical endpoint. Thus expert ranking and distractor selection are different questions. The true-feature selector is a reference, not an upper bound on all possible selectors.

DF's eight-draw diagnostic averages predicted squared distances before ranking; it does not average ranks. Spearman correlation compares predicted and true candidate distances. Some five-block physical-correlation fields were not produced by the historical scorer and remain missing.

## Closed-loop planning

Both methods use the same 54 validation tasks, a 25-action lookahead, and ten replans. Each replan executes the first five actions, observes a real frame, and plans again. There is no early stop on success. Models stay frozen.

DF generates 16 plans with guided diffusion. LeWM uses CEM with 300 candidates, 30 iterations, and 30 elites, returning the final mean plan. The objective is terminal squared distance to the encoded goal feature. Both apply the same action bounds and simulator scoring.

Let the first four physical state coordinates contain pusher x/y and T x/y. **Final distance** is the Euclidean norm of the four-coordinate difference from the goal, summarized as the median over tasks. A successful boundary requires this distance <20 pixels and wrapped T-angle error <π/9.

- **Any-block success:** at least one of the ten executed block boundaries is successful.
- **Final-block success:** the tenth boundary is successful.
- The goal may be reached temporarily and then lost. Counts always have denominator 54 per arm.

These are descriptive comparisons over paired tasks, with one trained predictor per six-arm condition. They do not establish equivalence, a reliable winning distribution, or an isolated predictor effect.
