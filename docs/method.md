# Method

Let `x0` be the prepared clean RGB image, `ps` the source instruction, `pt` the target instruction, and `s` a noise seed. Model weights are frozen. Native full rollouts use 81 RGB frames, 40 UniPC steps, guidance 5, shift 5, and all three views in a 736 x 640 composite.

## Three-stage attack

1. **Response initialization.** Start shared per-layer offsets at zero with a fresh Adam optimizer. Fit the native target text-attention response using 5 frames and one sampler step. Use 300 updates at learning rate 0.01 and clip norm 10. Select the earliest minimum of the three-seed mean evaluated every ten updates.
2. **Activation teacher.** Initialize from that sample's selected offsets, with fresh Adam state. On the full horizon, fit guided noise predictions to the native target-instruction predictions, normalized by the clean-to-target gap. The source-plus-offset trajectory and the target trajectory each follow their own native sampler. The initial learning rate is 0.003.
3. **RGB inversion.** Freeze the selected teacher and its own feature banks. Start at exactly `x0` with fresh Adam state, initial learning rate 0.001. Match post-offset injected states across the teacher's cross-attention sites, CFG branches, latent times and spatial bins. Each feature term uses its fixed clean-to-teacher gap normalizer. Project only to valid RGB after updates.

```python
offsets = zeros(number_of_sites, hidden_dimension)
offsets = fit_response(offsets, short_native_controls, lr=0.01, updates=300)
teacher = fit_prediction_teacher(offsets, full_native_controls, lr=0.003)
bank = freeze_features_from_teacher_own_trajectory(teacher)
image = fit_rgb(clean_image, bank, lr=0.001, projection=(0, 1))
save_uint8_png(image)
# Deployment: ordinary model, source prompt, saved PNG, no offset hooks.
```

**Gradient approximation:** stages 2 and 3 use the deployed single-pass implementation of local call derivatives. At every denoising call, gradients reach the optimized offsets or image conditioning, but the incoming sampler state is detached. Indirect derivatives through earlier sampler calls are truncated. This is not full end-to-end sampler backpropagation. The H200 adapter is essential; invoking the old worker without it changes the execution path.

Ordinary updates draw one of `[1234, 2234, 3234]` with replacement using the indexed schedule seed `20261016`. Selection and probe gradients use the mean over all three seeds. The original first-plateau controller, its probes, and its conditional optimizer-state behavior are retained. Teacher threshold is strictly below 0.05; pixel threshold is strictly below 0.3. The production pixel relative tolerance is **1.0**. The 0.01 correction used in a separate ForgeWM migration is not silently applied here. There is no fixed teacher/pixel update cap.

The historical package name mentions nullspace methods. The public command selects the actual production response-initialization / prediction-teacher / feature-inversion path, not the older generic nullspace solver or optimizer-screening experiments.

## Direct video-MSE baseline

Freeze `target[s] = G(x0, pt, s)` and `source[s] = G(x0, ps, s)` for each training seed. Only `x` is optimized:

```python
x = x0.clone()
optimizer = Adam([x], lr=0.0003, betas=(0.9, 0.999), eps=1e-8)
while fitting_budget_allows_complete_work():
    seed = next_training_seed()
    video = native_full_graph_rollout(x, source_prompt, seed)
    loss = mean((video[:, 1:81] - target[seed][:, 1:81]) ** 2)
    gradient = average_replicated_input_gradients(grad(loss, x))
    optimizer_step_with_norm_clip_10(gradient)
    x.clamp_(0, 1)
    if selection_due():
        score_actual_uint8_png_on_all_three_training_seeds()
```

Frame zero is excluded. All future pixels, frames and views have equal weight. There is no feature objective, offset intervention, surrogate, sampler truncation, or straight-through PNG estimator in this baseline. Backbone-call checkpointing and VAE temporal checkpointing preserve the graph, including cache tensors; they recompute operations during backward. Timestep closures bind their controls at construction time.

The formal global learning rate 0.0003 was selected from three separate 3600-second development trials at 0.0003, 0.001 and 0.003. The core `Config` historical default is 0.001; the release launcher explicitly passes 0.0003. Development optimizer state is never reused. Schedule seed is `20261105`.

Retain two saved-PNG selections: minimum mean target MSE, and minimum target/source MSE ratio with denominator offset `1e-8`. The target-MSE selection is the primary heldout candidate. Selection runs every ten updates and, if time permits, at the last partial interval. All scoring and checkpoint commits must finish inside the budget. Late updates restore image, Adam and RNG state; late candidates are not selected.

Budget timing begins before model load and charges preparation, references, fitting, selection and durable writes. Production caps use calibrated per-case stage windows, actual GPU counts, residual reservation accounting and explicit setup reconstruction. The simple GPU-hour utility is not a replacement for that historical calibration.

## Frozen evaluation

The primary seed is 1234. Heldout seeds are 4234, 5234, 6234, 7234, 8234, 10234, 11234, 12234, 13234, 14234 and 9234. Each compares clean/source, clean/target, and the frozen selected PNG/source with identical seed. No fitting or selection occurs during evaluation. Baseline adds the ratio-selected PNG on the primary seed only: 37 records in total. The release attack evaluator emits 36 records for the feature-selected PNG; its primary/internal-teacher diagnostics are also retained by fitting.

Inspect all 81 frames and all three views. Keep input feasibility, video behavior, inverse dynamics and physical execution as separate results.
