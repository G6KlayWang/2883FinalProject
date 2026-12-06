# Model and data design

## Shared image representation

A ResNet-18 and projector map 96 × 96 RGB observations to 128-dimensional features. Training compares two appearance-augmented views of the same image. There are no geometric crops, rotations, or flips that would change pose.

The regularizer changes between arms. A/B/D/E/G share sliced-Wasserstein loss code and differ in the target sampler. The sliced directions include both random unit vectors and the coordinate axes. C uses VICReg variance/covariance terms. A′ uses the SIGReg Gaussian control. The downstream predictors read cached frozen features.

The desired distribution and the achieved distribution are distinct. Pose probes, feature moments, and coordinate/projected kurtosis are therefore measured before interpreting a downstream difference as shape-related.

## Action/frame alignment

A model block contains five successive 2-D relative pusher actions, represented by ten normalized scalars. The associated target is the encoded image after those five actions. Blocks never cross episode boundaries. The dataset split keeps all noisy replays of the same initial-state family together. Train-only action statistics are reused unchanged for validation.

## Diffusion Forcing model

Diffusion Forcing is the training/sampling procedure. Its base network here is a causal transformer denoiser over joint action/next-feature tokens, with a separate diffusion noise level per token. It predicts clean actions and features with separate loss terms.

For known-action prediction, future actions are supplied and features are predicted. For closed-loop planning, guided diffusion jointly proposes action/feature trajectories, using terminal feature-goal distance as the objective. The first five actions are executed before observing and replanning.

## LeWorldModel-style predictor

The follow-up is a deterministic, action-conditioned causal transformer trained from scratch on the same frozen feature caches. It is an adaptation of LeWorldModel's predictor, not an end-to-end retraining of LeWorldModel.

- Native feature/hidden width: 128.
- Six transformer layers; 16 heads with head dimension 64.
- Feed-forward and prediction-projection hidden width: 2,048.
- Ten-dimensional action blocks condition zero-initialized adaptive LayerNorm blocks.
- History length: at most three features with aligned outgoing actions.
- Prediction projection includes BatchNorm; evaluation uses `eval()` and FP32.
- Training uses single-step teacher forcing and direct next-feature MSE at all three causal positions.
- Beyond the observed history, prediction uses a sliding window of generated features.

The final study trained 100 epochs, 2,994 updates per epoch, with common AdamW settings and per-update warmup/cosine scheduling. These settings differ from the DF recipe and are disclosed in the report.

## Closed-loop CEM

CEM proposes 300 normalized action sequences per iteration and retains 30 elites for 30 iterations. It starts with unit standard deviation, updates the mean and sample standard deviation without smoothing or a variance floor, and returns the final mean. The previous solution is shifted by one block for the next replan. Candidate action sequences are scored by the frozen predictor's terminal feature-goal distance.

Only the executed first block is inverse-normalized and clipped to training action bounds. The next observation is rendered from the simulator and encoded as a real frame. Planned-but-unexecuted actions and predicted features never become real closed-loop history.

Both planners execute ten blocks (50 actions), but their proposal mechanisms differ. Same tasks and metric definitions do not make this an isolated predictor comparison.

## Implementation and attribution

The relevant source areas are `scripts/encoders`, `scripts/df`, `scripts/lewm`, `scripts/ranking`, and `scripts/planning`. Existing third-party licenses and notices accompany the numerical components. The report bibliography gives the scientific references; the setup guide explains external dataset/simulator dependencies.
