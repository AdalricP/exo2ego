import Lake
open Lake DSL

-- Pure Lean 4 core — no Mathlib needed. `lake build` (or `lean Exo2Ego/Identifiability.lean`).
package «exo2ego-proofs»

@[default_target]
lean_lib «Exo2Ego» where
  globs := #[.submodules `Exo2Ego]
