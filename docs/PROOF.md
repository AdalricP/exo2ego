# Identifiability: what's recoverable, and why backshots don't work

The exo→ego problem has a hard limit independent of how good the model is: if the exo
observation can't *distinguish* two worlds that owe different ego frames, **no** method
can be faithful on both. We formalize this in Lean 4 (`proofs/Exo2Ego/Identifiability.lean`,
pure core, no Mathlib) and mirror it at runtime in `src/observability.py`.

## The formalization

- `EgoPose = (pos, gaze)` — eye position (3 DoF) + look direction (3 DoF).
- `World = (scene, ego)`; `trueEgo w = render w.scene w.ego` is the frame a world owes.
- A method sees only the `Observation`; it is `Faithful` iff `m (obs w) = trueEgo w` for
  **every** world.

### Master theorem — `faithful_iff`
> A faithful method exists **iff** the observation *determines* the ego frame:
> `(∃ m, Faithful render obs m) ↔ (∀ w₁ w₂, obs w₁ = obs w₂ → trueEgo w₁ = trueEgo w₂)`.

Recovery is possible exactly when same-observation ⇒ same-ego-frame. Everything else is a
corollary.

### Impossibility engine — `no_faithful_of_indistinguishable`
> One pair of worlds the cameras can't separate (`obs w₁ = obs w₂`) that owe different ego
> frames (`trueEgo w₁ ≠ trueEgo w₂`) ⇒ no faithful method exists.

A function can't send one input to two outputs. Every failure mode is an instance of this.

### Headline — `backshots_dont_work`
> If the face/eyes are never imaged (`FaceUnobserved`: gaze can't affect the observation)
> and the ego frame genuinely depends on gaze (`GazeSensitive`, always true), then **no
> method is faithful.**

**Backshots (filmed from behind, no face) do not work.** Same scene + same head position
with the eyes pointed differently produce identical exo footage but different ego frames —
an indistinguishable pair. Gaze is 3 unrecoverable DoF, and the resulting image error has
**no depth attenuation** (a pure rotation shifts the whole frame by ~`f·Δθ`).

### The other two failure modes — `missing_measurement_kills_it`
Same engine, different missing measurement:
- **No parallax** (single/static view) → a depth ambiguity invisible to the camera but
  visible to the ego frame.
- **No metric anchor** → a global rescale invisible to the camera but applied by the metric
  eye-offset prior.

### Sufficiency — `recovery_possible_of_determined`
The converse of the master theorem: when the observation determines the frame, a method
exists. The hypotheses are the **minimum measurements a clip must supply**:

| measurement | recovers | if missing |
|-------------|----------|------------|
| ≥2 synchronized views | eye position (3 DoF) | position ambiguous |
| visible face/eyes | gaze (3 DoF) | `backshots_dont_work` |
| parallax (baseline B/Z) | depth | depth ambiguous |
| known length / person | metric scale | global rescale |
| rigid eye-offset prior | head→eye transform | offset mis-applied |

## Error budget (the math behind the verdicts)

- orientation error → `~ f·Δθ` px, uniform, **no** depth falloff (dominant).
- position error → `~ f·Δp/Z` px (worst on near content).
- depth error → `σ_Z/Z ≈ (Z/(f·B))·σ_px` ⇒ usable parallax needs baseline `B ≳ Z/20`.

## Runtime gate (`src/observability.py`)

Heuristic proxies for the formal hypotheses, evaluated on real frames at ingest:

| proxy | hypothesis | thresholds |
|-------|------------|-----------|
| optical-flow median displacement | parallax B/Z | `<2px` none, `≥12px` good |
| Haar face (frontal+profile+mirror) | face ever imaged | `≥1` frame |
| HOG person / visible face | metric scale cue | boolean |

It returns a verdict — `recoverable` / `degraded` / `impossible` — names the Lean theorem
that fires, and predicts the expected image error. `run.py --require-observable` aborts on
`impossible`; otherwise the pipeline renders a best-effort guess and says so. The verdict
is carried into the benchmark report.

## Build / check

```bash
cd proofs && lake build          # or: lean Exo2Ego/Identifiability.lean
```
Toolchain pinned in `proofs/lean-toolchain` (`leanprover/lean4:v4.31.0`). No Mathlib.
