# exo2ego — identifiability proof (Lean 4)

Formal answer to "what's the *minimum* a video must contain to recover a faithful
first-person (ego) view from third-person (exo) footage?" — and the proof that
**backshots (filmed from behind, no face) cannot work**.

`Exo2Ego/Identifiability.lean`:
- `faithful_iff` — a faithful reconstructor exists **iff** the exo observation *determines*
  the ego frame. (The whole game: recovery ⇔ no missing information.)
- `no_faithful_of_indistinguishable` — the impossibility engine: one pair of worlds the
  cameras can't separate that owe different ego frames ⇒ no method is faithful.
- `backshots_dont_work` — face never imaged ⇒ gaze free ⇒ ego frame unrecoverable.
- `missing_measurement_kills_it` — no parallax (depth ambiguity) or no scale anchor (rescale
  ambiguity) ⇒ an indistinguishable pair ⇒ impossible.
- `recovery_possible_of_determined` — the sufficiency direction; its hypotheses are exactly
  the minimum measurements a real clip must supply.

The runtime counterpart is `src/observability.py`, which evaluates these hypotheses on an
actual clip (parallax baseline B/Z, is-a-face-ever-visible, scale cue) and reports **which
theorem would fire** — so the pipeline refuses a backshot with a pointer to
`backshots_dont_work` instead of silently rendering a pan.

## Build

```bash
cd proofs
lake exe cache get      # fetch prebuilt Mathlib (fast; needs the matching toolchain)
lake build              # checks the proofs
```

`elan` will read `lean-toolchain` and install the matching Lean automatically.

### If the Mathlib pin drifts
The `@ "v4.16.0"` pin in `lakefile.lean` and `lean-toolchain` must agree with a real
Mathlib release. If `lake build` complains about a toolchain/version mismatch:

```bash
rm -rf .lake lake-manifest.json
lake update                                   # resolves a compatible Mathlib
cp .lake/packages/mathlib/lean-toolchain .    # sync our toolchain to it
lake exe cache get && lake build
```

The proofs use only core tactics (`rintro`, `obtain`, `rw`, `dif_pos`, `Exists.choose`),
so they are robust across Mathlib versions.
