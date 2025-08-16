Core logic (what the system is doing)
Objects we build (all perfectly aligned pixelwise):

Spiral map: pixel → integer n on Ulam spiral.

Factor Ulam F (structured prior):
F(n)=0 if n divisible by any prime p ≤ B (e.g., B=29), else 1.

Liouville Ulam L (target):
map λ(n)=+1→1, λ(n)=-1→0.

Difference D (residual):
D = L − F ∈ {-1, 0, +1}
where 0 = “same” (no info), +1 and -1 indicate disagreement direction.

Feature channels (global conditioning, crucial):

Geometry: x, y ∈ [-1,1], radius r, sinθ, cosθ, log r.

Modular clocks (small primes): for each p ∈ {3,5,7,11,13,17,19,23,29}
add two channels: sin(2π·n/p), cos(2π·n/p).

Masking (train-time holes to inpaint):

Mixed each batch: small rectangles (40%), big rectangles (30%), long thin strips (15%), wide bands (15%).

If you care about “row mode”, bump strip proportion to ~30–40%.

Ring split to prevent leakage (important):

Train loss applied only on inner rings (0–70% radius).

Validate: 70–85%.

Test: 85–100% and a different spiral origin/rotation (Spiral B).

3. Model you should use (and why)
   Baseline (recommended start) — U-Net + 3 heads
   Backbone: U-Net with 3 downs/ups, skip connections, dilated bottleneck for larger receptive field.

Input channels:
[image (1), mask (1), x, y, r, sinθ, cosθ, log r (6), 2×(#primes)]
e.g., with primes up to 29 → 1+1+6+18 = 26 channels.

Heads (1×1 conv each):

Factor logits (BCE)

Difference logits (focal BCE; only where D != 0)

Confidence logits (BCE to predict correctness of Difference)

Hyperparams (good defaults):

base_channels: 64 (bump from 48 if VRAM allows)

Optim: AdamW, lr=2e-4 (pretrain), lr_finetune=5e-5, wd=0.05

Focal gamma (Difference): 1.5–2.0

Batch size: 2–8 (1025² is big; use grad accumulation if needed)

Upgrade (when baseline saturates) — ViT-B/16 Inpainting
Why: better global context → continues faint long lines.

Config: 1024×1024, patch 16 → 64×64 tokens, depth 12, heads 12, dim 768.
Heads: small MLPs for Factor/Diff/Confidence; same inputs (concatenate channels into patch embeddings).

Losses/masks identical to U-Net scheme.

4. Training procedure (two stages)
   Stage 1 — Pretrain Factor head (easy)

Input: masked Factor image + features.

Target: Factor (0/1).

Loss: BCE on masked pixels (inside hole ∧ train rings).

Aim: fast convergence; clean line continuation.

Stage 2 — Fine-tune Difference + Confidence (hard)

Keep feeding the same features, but now the image channel is the Difference view: map -1→0.0, 0→0.5, +1→1.0 to give the model a sense of local context.

Target: on pixels with D != 0, define y=1 for +1, y=0 for -1.
Ignore (no loss) where D==0 (the red/no-info area).

Loss:

loss_d = focal_bce_on_mask(diff_logits, y, mask = hole ∧ train_ring ∧ (D!=0))

loss_f = 0.1 \* bce_on_mask(factor_logits, factor_target_from_input, mask = hole ∧ train_ring) (auxiliary to keep encoder geometry)

With pseudo = (sigmoid(diff_logits)>0.5),
loss_c = bce_on_mask(conf_logits, (pseudo==y), mask = hole ∧ train_ring ∧ (D!=0))

Total: loss = loss_d + loss_f + 0.1\*loss_c

LR: reduce to lr_finetune.

Mask curriculum: keep the mix; ensure thin strips are present if rows matter.

Sanity checks:

No NaNs; Factor loss drops early; Difference loss stable (doesn’t collapse to all-0 or all-1).

On scattered or strip masks, Difference head >50%.

5. Inference & combine (how you get Liouville)
   Given logits:

F_prob = σ(Factor_head), D_prob = σ(Difference_head), C_prob = σ(Confidence_head)

Convert to hard labels: F = (F_prob>0.5), Dlabel = (D_prob>0.5).

Confidence gating (do NOT XOR):

python
Copy
Edit
L = F.clone()
mask = (C_prob > τ) # e.g., τ ∈ [0.5, 0.7], tune on val
L[mask] = Dlabel[mask] # overwrite with Difference label only where confident
Evaluate only inside the masked hole on the test rings (outer 15%) of Spiral B.

6. Evaluation (honest >50% and prove it)
   Use outer rings (85–100%) of Spiral B (shifted/rotated) for test.

Mask shapes: include long thin strips and moderate rectangles.

Accuracy = % of pixels correct inside the hole.

Also report Wilson 99% CI; aim for:

≥ 50.6% with ≥ 50k masked pixels, CI not overlapping 50%.

7. Knobs to turn if it stalls
   Difference too hard: increase focal_gamma to 2.0, drop lr_finetune to 3e-5.

Model can’t “see” far: raise base_channels to 64–80; or move to ViT-B/16.

Row mode: increase strip masks (30–40%), thickness 3–5 px; add 2–4 px halo around the masked row at test.

Confidence threshold: grid search τ ∈ [0.5, 0.7].

More structure: extend primes to ≤ 41 or ≤ 47 (more modular channels).

8. Acceptance checklist (what a “good” run looks like)
   Factor head visually continues lines across big holes.

Difference head >50% on strips/small rectangles; small gains on big blocks.

Final Liouville (with gating): 50.6–51.2% on Spiral-B outer rings; CI excludes 50%.

Baseline (small-prime logistic regression) ≤ your Liouville result.
