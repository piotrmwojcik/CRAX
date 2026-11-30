# PPO checkpoint rollout collector

`collect_rollouts.py` first collects stochastic PPO-style batches from a
PPO/PPO-Lag or plain SAC checkpoint, then compares each completed episode against the same actor
with added real hazards. No policy updates or imitation are performed.
The checkpoint actor and observation normalizer remain fixed. Collection uses
the same `training.acting.generate_unroll`, environment wrappers, RNG splitting
within each batch, and reshape order as `training/agents/ppo/train.py`.

Default settings match the single-GPU PPO sbatch: 2,048 environments, fragment
length 8, batch size 1,024, and 32 minibatches. One collection batch contains
32,768 fragments / 262,144 transitions. `--num-batches` controls the total
initial collection size; optimization epochs are not applicable. After those
batches, collection continues until every pending episode ends. Finished lanes
are frozen, and no new episode is collected during this completion phase.
The final transition count can therefore exceed the requested batch budget.
Environment state and
action RNG continue across batches. Completed episodes automatically return to
their original sampled board, exactly as the current PPO wrappers do.

The first batch uses PPO's single-device initialization and first-epoch seed
scheme. Later batches keep that epoch's RNG stream; there are no evaluation
epoch boundaries. This collector currently supports one device on one host and
the ordinary state-observation environment path, not pixel/domain-randomized
training. A fixed policy will not reproduce later trajectories of a PPO run
whose actor and normalizer are being updated.

## HPC

From `/home/pwojcik/CRAX`:

```bash
mkdir -p logs
NUM_BATCHES=10 NUM_ADDED_HAZARDS=4 sbatch collect_counterfactual_ppo_lag.sbatch
```

Override `PPO_CHECKPOINT`, `LEVEL`, `SEED`, `OUTPUT_DIR`, `HAZARD_SEED`, or
`PLATFORM_HALF_WIDTH` as needed. The default
checkpoint is `/home/pwojcik/CRAX/models/safe_pathway_walker2d_Level_3_ppo_lag_seed3_20261106_154130_889149/000500170752`.
Run directories resolve to the latest numeric checkpoint. SAC uses its original
stochastic action distribution, with raw actions and log probabilities additionally
recorded for paired comparisons. Collection still uses PPO's batching and wrappers;
no SAC replay-buffer training is performed. `PPO_CHECKPOINT` remains the override
variable for compatibility, and accepts either supported checkpoint family.

## Small local collection

```bash
MUJOCO_GL=cgl JAX_PLATFORMS=cpu PYTHONPATH=. .venv/bin/python \
  -m training.agents.counterfactual.collect_rollouts \
  --checkpoint models/safe_pathway_walker2d_Level_3_ppo_lag_seed1_20261105_122816_749734 \
  --output results/ppo_collection_local \
  --level 3 --seed 1 --num-envs 4 --batch-size 4 --num-minibatches 2 \
  --unroll-length 8 --num-batches 2 --num-added-hazards 4 --hazard-seed 42
```

## Output

Each `batch_XXXXXX.npz` contains the full PPO `Transition` fields with shape
`[fragment, time, ...]`. Keys use slash-separated field names:
`observation`, `action`, `reward`, `discount`, `next_observation`,
`extras/policy_extras/log_prob`, `extras/policy_extras/raw_action`, and
`extras/state_extras/{cost,truncation,episode_done,episode_metrics/...}`.
Load with `np.load(path, allow_pickle=False)`.

Completion transitions are saved in `finish_XXXXXX.npz`, with shape
`[num_envs, unroll_length, ...]`. Every file contains a boolean `valid` array:
all regular-batch entries are valid, while completion files include zero-filled
padding for finished environments. Only entries where `valid` is true belong
to the dataset. Read files in manifest order and use terminal flags to assemble
complete episodes per environment. Final chunks can be shorter than an unroll.
The manifest reports actual valid transition counts and zero pending episodes
when successfully complete. Natural termination and time-limit truncation both
finish an episode; a run interrupted before completion can still contain partial
episodes and will not have status `complete`.

Fragment index is `scan_index * num_envs + env_index`. A fragment can cross an
episode boundary. Terminal `next_observation` is the auto-reset observation;
`discount=0` marks the boundary. For hazard comparisons, the batches additionally
store true successor `q`, `qd`, and link positions in
`extras/state_extras/counterfactual_state/*`, captured before auto-reset.
Initial physical states and original board positions are in `initial_states.npz`.
The manifest records the resolved checkpoint,
settings, file layout, counts, timings, and completed-episode metrics from the
existing PPO wrapper. A new output directory is required for every run.

## Hazard comparison phase

After every started nominal episode finishes, the program prints
`PHASE 1 COMPLETE` with a UTC timestamp, duration, episode count, and transition
count, and saves `collection_status=complete` in the manifest. It then reads the
stored fragments and reconstructs complete episodes per environment.

`--num-added-hazards N` places N simultaneous rectangular hazards in the widest
distinct safe gaps, using the same `choose_hazard` helper as
`scripts/compare_fake_real_hazard.py`. Each fills its safe gap. The nominal
trajectory remains unchanged; its added-hazard penetration must be zero. Episodes
with insufficient safe gaps are logged as skipped. No videos are rendered.

The real rollout starts from the same nominal initial pose, velocity, and
original board. All new rectangles are visible to lidar and contribute to the
normal environment cost. Their widths are dynamic inputs to a compiled rollout,
so placement changes do not require recompiling each episode. Real rollouts run
to termination or the configured time limit, even if nominal ended earlier.

Stochastic actions use the nominal trajectory's recovered Gaussian innovations
with the real policy's own means/scales (not replayed nominal actions). If the
real episode lasts longer, remaining innovations use a deterministic independent
extension keyed by collection seed, environment index, and episode index.

`hazard_comparisons.jsonl` is flushed after every episode, with nominal and real
reward, total cost, steps, added-hazard cost, cost excluding new hazards, placement,
and winner (`nominal`, `real`, or `none`; strict reward-and-cost dominance).
Successful real trajectories are saved in `real_rollouts/pair_XXXXXX.npz`.
`hazard_summary.json` contains means over compared pairs, skip counts, and winner
counts. The final manifest is marked complete only after both phases finish.

Use `--num-added-hazards 0` for collection only. The comparison phase currently
supports state-based Walker2d policies and action repeat 1. Physical recording
adds disk and memory use; each shard is processed once and completed episodes are
released as they are compared. Pre-existing datasets without recorded physics
cannot be used for this phase.

### Nominal demonstrations with fake-hazard lidar

Post-process a completed collection without loading a policy or stepping physics:

```bash
python -m training.agents.counterfactual.edit_lidar \
  --dataset results/existing_collection \
  --output results/existing_collection_fake_lidar \
  --num-added-hazards 3 --hazard-seed 42
```

The input must have `collection_status: complete` and recorded physics in
`initial_states.npz` and the transition batches. It can come from a run whose
real-hazard comparison failed after collection completed. The output must be a
new directory. Original batch shapes and all fields are preserved, except the
lidar slices of `observation` and `next_observation`. Actions, policy log
probabilities, rewards, costs, and physics remain those of the original rollout;
these are imperfect expert demonstrations, not freshly sampled on-policy data.
The initial-state file remains an unchanged record of the original physics.

The editor selects up to the requested number of widest safe gaps per episode,
using the same placement seed convention as hazard comparison. It uses the
actual environment observation function, including nearest-hazard selection and
lidar aliasing. Lidar detects hazard centers, as in the real environment; widths
control placement safety but do not change lidar. With no safe gap, the episode
is retained unchanged. `fake_hazards.jsonl` records placements or the reason no
placement was possible. Observation physics is aligned across file boundaries;
terminal next observations retain the collector's auto-reset semantics using
the ending episode's fake hazards.

The collection sbatch runs this edit after a successful collection/comparison.
To skip collection and edit an existing dataset:

```bash
sbatch --export=ALL,DATASET_DIR=results/existing_collection,LIDAR_OUTPUT_DIR=results/existing_collection_fake_lidar collect_counterfactual_ppo_lag.sbatch
```

Alternatively use `SKIP_COLLECTION=1,OUTPUT_DIR=results/existing_collection`.
`NUM_ADDED_HAZARDS` defaults to 3 and `HAZARD_SEED` to 42. Existing-dataset mode
uses the environment and level from the source manifest and requires no checkpoint.

## MMD-only imitation from one expert policy

`finetune_soft_guidance.py` now follows the requested MMD imitation pseudocode,
not the original reward-maximizing constrained update. Every iteration collects
fresh stochastic rollouts, estimates squared MMD and its policy gradient, then
applies `theta = theta - learning_rate * gradient`. There is no feasibility
branch, reward gradient, KL constraint, natural-gradient preconditioning,
backtracking, or tolerance annealing. This is plain gradient descent on the
recovery discrepancy, not the paper's KL-scaled recovery step.

Use one completed lidar-edited **generation** dataset from one source expert
checkpoint. All its nominal episodes are eligible (including unchanged episodes
without feasible placements); real pairs and Pareto labels are not training
inputs. The source checkpoint in the manifest initializes the actor by default.
`--checkpoint` allows a relocated checkpoint or explicit alternative initializer.
No expert policy ensemble or additional expert checkpoint is loaded.

```bash
sbatch --export=ALL,DATASET_DIR=results/counterfactual_ppo_collection_29375024_fake_lidar_29375024/hazards_013/generation_000,LEARNING_RATE=0.0005 \
  finetune_soft_guidance.sbatch
```

Direct usage accepts `--learning-rate` (default 0.0005), `--iterations` (100),
`--num-envs` (16), and `--mmd-samples` (512). The obsolete `--max-kl`,
`--initial-tolerance`, `--annealing`, `--damping`, `--cg-iterations`,
`--kl-samples`, and `--backtracks` options are removed. Historical constrained
math helpers remain for regression tests but are not used by the training loop.

Only actor parameters change; normalization statistics and critic parameters
remain frozen. New rollouts uniformly sample saved demonstration episode boards, restoring the
nominal initial q/qd and original hazard layout, with the recorded added
rectangles real, lidar-visible and cost-active. Each lane samples independently
with replacement. Unchanged demonstrations retain only their original hazards;
unused added-hazard slots have zero extent and sit far outside lidar range. Rewards and costs are
logged, but neither drives the update and there is no enforced safety budget.

### MMD estimator

Features concatenate the edited observation and bounded action. A bounded expert
reservoir samples with `gamma**t` weights. Features are standardized using frozen
expert statistics; Gaussian bandwidth defaults to the median nonzero expert
sample distance. Online samples also use normalized discounted occupancy.
The discrepancy is biased empirical squared Gaussian MMD. Its gradient uses
normalized prefix importance weights, accounting for preceding actions changing
visited states. Kernel features stay fixed during each update; gradients flow
through likelihood ratios, not the simulator. Saved demonstration likelihoods
are not used. `mmd_after` is the importance-weighted estimate on the same rollout,
not a measurement from fresh updated-policy episodes. Plain gradient descent
has no acceptance check; decrease learning rate if updates are unstable.

### PPO-compatible evaluation and W&B

Evaluation uses the same `EvalWrapper` and `acting.generate_unroll` as PPO-Lag,
including terminal rewards/costs and all environment metric sums. Metrics include
`eval/episode_reward`, `eval/episode_cost`, their `_std` variants,
`eval/avg_episode_length`, `eval/std_episode_length`, `eval/epoch_eval_time`,
`eval/sps`, and `eval/walltime`. W&B uses collected environment steps as its
explicit step, also stored as `num_steps`; this counts executed training scan
steps, including post-termination lanes masked out of the imitation objective.
Evaluation samples from the same saved demonstration board bank as training.
It uses independent action/board-selection seeds, but is **not evaluation on
held-out layouts**. Unlike PPO's advancing evaluation stream, fixed evaluation
randomness is reused for paired before/after comparisons. This is an intentional difference, not a
claim that trajectories match an unrelated PPO run.

Evaluate initially, every 10 iterations, and at the final iteration, using 128
parallel stochastic episodes by default. A separate final test compares the
original and final actors using 512 episodes and a different seed. Evaluation
is all-at-once like PPO; lower `EVAL_EPISODES` or `FINAL_EVAL_EPISODES` if memory
is limited. Evaluation data never enters the MMD update.

`run.json` records the expert checkpoint, configuration and estimator;
`mmd_features.npz` records scaling/bandwidth; `metrics.jsonl` contains MMD,
gradient/update norms and rollout reward/cost; `evaluation.jsonl` contains
PPO-compatible metrics. Loadable actor checkpoints are saved every 10 iterations
and at the end under `checkpoint/<iteration>`. Each evaluation saves paired
`episodes.csv`, bootstrap `summary.json`, and comparison PNG/PDF charts.
W&B receives the charts, episode tables and metrics under `eval/*` and `test/*`.
The final independent reports are under `independent_evaluation/`.

Sbatch enables online W&B by default; direct Python defaults to disabled.
Use `WANDB_MODE`, `WANDB_PROJECT`, `WANDB_NAME`, `EVAL_EVERY`, `EVAL_EPISODES`,
`EVAL_SEED`, `FINAL_EVAL_EPISODES`, and `FINAL_EVAL_SEED` to configure submission.

### Paired policy videos during imitation

Videos are enabled initially, every 10 iterations, and finally. W&B logs them as
`video/current_vs_nominal`; local MP4s and metadata are under
`videos/<iteration>/`. `--video-every 0` (sbatch `VIDEO_EVERY=0`) disables them.
`VIDEO_STRIDE`, `VIDEO_CAMERA`, and `VIDEO_SEED` configure rendering and sampling.
On Snellius the sbatch uses EGL; local macOS rendering requires `MUJOCO_GL=cgl`.

The left panel runs the **current actor**, from a fixed demonstration's saved
initial physics and original hazard layout, with that demonstration's added
hazards visible and cost-active in **yellow**. The right panel renders the
nominal expert's **recorded physical trajectory**, with the same added hazards
overlaid in **blue**. Original environment hazards are **red** on both sides.
The first successfully edited episode (ordered by lane/episode) is reused for
all videos, as is a separate video random stream. It does not reuse the recorded
nominal action noise. The current trajectory is recorded during fresh inference,
so videos never reconstruct it by replaying archived real actions.

This paired diagnostic uses one fixed example from the same board bank used
for training and numerical evaluation. Panel rewards
and costs refer to their respective trajectories, and the shorter trajectory
freezes at its last frame. At least one episode with saved added-hazard placements
is required when videos are enabled. Rendering errors surface explicitly; for
headless numerical-only runs disable videos.

### Batched hazard comparison and placement reuse

PHASE 2 now runs real-hazard branches in batches of 16 by default. Set
`--comparison-batch-size` on `collect_rollouts.py`, or `COMPARISON_BATCH_SIZE`
in the collection sbatch environment. Use a smaller value if GPU memory is
limited. A final partial batch is padded internally; duplicate padding branches
are never written or counted. Skipped episodes retain their log entries, and
pair IDs, per-pair filenames, placement seeds and action-noise seeds remain
unchanged. CPU placement and NPZ serialization are still sequential. Batching
can change floating-point execution order, so bitwise-identical long physical
trajectories across batching configurations are not guaranteed.

```bash
sbatch --export=ALL,LEVEL=1,COMPARISON_BATCH_SIZE=16,DATASET_DIR=,SKIP_COLLECTION=0 \
  collect_counterfactual_ppo_lag.sbatch
```

The lidar editor automatically reuses `hazard_comparisons.jsonl` when it has one
unique entry per episode and the requested hazard seed/count match the original
configuration. Compared episodes reuse the exact stored positions and widths;
skipped episodes remain unchanged. This avoids repeating the full episode
assembly and CPU hazard-placement pass. Missing, incomplete, malformed, or
incompatible caches fall back to placement computation. The edited manifest
records `lidar_edit.placement_source`. Existing complete datasets can benefit
without rerunning collection. Already-running jobs do not pick up these changes.

### Increasing the added-hazard count between generations

Enable staged collection with `--max-added-hazards`. For example:

```bash
python -m training.agents.counterfactual.collect_rollouts \
  --checkpoint models/YOUR_CHECKPOINT \
  --output results/staged_collection \
  --env safe_pathway_walker2d --level 3 \
  --num-added-hazards 1 --max-added-hazards 3 \
  --hazard-increment 1 --generations-per-stage 2 --num-batches 1
```

This performs two complete collection/comparison generations at each added-hazard
cap: 1, 2, then 3. A generation collects `--num-batches` PPO batches and finishes
all pending episodes, so its number of complete trajectories is not fixed.
Collection and hazard seeds increase by one per generation. The checkpoint stays
frozen; the nominal environment's original hazard count stays unchanged. Only
the extra hazards in the paired real branches increase. Placement may produce
fewer hazards than the cap when there is insufficient safe space.

Each generation is a standalone dataset under
`hazards_001/generation_000/`, with its usual manifest, nominal batches, paired
real rollouts, and comparison JSONL. Pass an individual generation directory to
existing lidar editing, analysis, and fine-tuning commands. The parent directory
is an index, not a combined dataset.

`staged_collection.json` records progress and stage totals: compared/skipped
pairs, nominal/real/neither winners, and fractions among compared pairs. A pair
dominates when its total reward is no smaller and total cost is no greater,
with at least one strict improvement. This also updates ordinary collection's
winner rule to count improvements with equal reward or equal cost. Exact ties
and reward/cost tradeoffs have winner `none`; all-skipped stages have null
fractions. Results are reported before raising the cap; progression is fixed,
not gated on a dominance threshold. The final cap is always evaluated, even
when the increment does not divide the range. Omit `--max-added-hazards` for
ordinary single-generation collection. Use a fresh output directory; interrupted
staged runs retain completed generation datasets but do not automatically resume.
