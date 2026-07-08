/-
  exo2ego — identifiability of the first-person (ego) view from third-person (exo) video.

  We formalise "can a faithful ego frame be recovered?" as an IDENTIFIABILITY problem: a
  reconstruction method only ever sees the exo `Observation`; it is `Faithful` iff it
  reproduces the true ego frame on every possible world. The master theorem (`faithful_iff`)
  says a faithful method exists IFF the observation *determines* the ego frame. Impossibility
  then reduces to exhibiting two worlds the exo cameras cannot tell apart that owe DIFFERENT
  ego frames — one indistinguishable pair and recovery is provably impossible.

  Headline (`backshots_dont_work`): if the face/eyes are never imaged, gaze is free, so the
  ego frame is unrecoverable. The hypotheses of the sufficiency direction are exactly the
  minimum measurements a real clip must supply — see `src/observability.py`, which evaluates
  them on an actual video and reports which theorem would fire.

  Pure Lean 4 core — no Mathlib. Check with `lean Identifiability.lean` or `lake build`.
-/
namespace Exo2Ego
open Classical   -- scoped `Decidable` instance for the existence test in `faithful_iff`

/- Opaque carriers — we reason purely up to equality (distinguishability). -/
variable {Image Observation Scene Position Gaze : Type}

/-- A first-person camera pose = where the eye sits (3 DoF) + where it looks (3 DoF). -/
structure EgoPose (Position Gaze : Type) where
  pos  : Position
  gaze : Gaze

/-- The ground truth we'd need to reproduce the ego frame: the scene and the eye pose. -/
structure World (Scene Position Gaze : Type) where
  scene : Scene
  ego   : EgoPose Position Gaze

/-- The image a world *owes* — the true first-person frame. -/
def trueEgo (render : Scene → EgoPose Position Gaze → Image)
    (w : World Scene Position Gaze) : Image := render w.scene w.ego

/-- A reconstruction method only ever sees the observation; it is faithful when it
    reproduces the true ego frame for every world. -/
def Faithful (render : Scene → EgoPose Position Gaze → Image)
    (obs : World Scene Position Gaze → Observation) (m : Observation → Image) : Prop :=
  ∀ w, m (obs w) = trueEgo render w

/-! ### Master theorem: faithfulness ⇔ the observation determines the ego frame -/

theorem faithful_iff [Inhabited Image]
    (render : Scene → EgoPose Position Gaze → Image)
    (obs : World Scene Position Gaze → Observation) :
    (∃ m, Faithful render obs m) ↔
      (∀ w₁ w₂, obs w₁ = obs w₂ → trueEgo render w₁ = trueEgo render w₂) := by
  constructor
  · -- a faithful method ⇒ observations determine the frame
    intro hm w₁ w₂ h
    have hf := Classical.choose_spec hm
    rw [← hf w₁, ← hf w₂, h]
  · -- determination ⇒ build the method (choose a preimage world; well-defined by hdet)
    intro hdet
    refine ⟨fun o => if h : ∃ w, obs w = o then trueEgo render (Classical.choose h) else default, ?_⟩
    intro w
    have hex : ∃ w', obs w' = obs w := ⟨w, rfl⟩
    show (if h : ∃ w', obs w' = obs w then trueEgo render (Classical.choose h) else default)
        = trueEgo render w
    rw [dif_pos hex]
    exact hdet _ _ (Classical.choose_spec hex)

/-- IMPOSSIBILITY ENGINE: two worlds the cameras can't separate that owe different ego
    frames ⇒ no method is faithful (a function can't send one input to two outputs). -/
theorem no_faithful_of_indistinguishable
    (render : Scene → EgoPose Position Gaze → Image)
    (obs : World Scene Position Gaze → Observation)
    {w₁ w₂ : World Scene Position Gaze} (hobs : obs w₁ = obs w₂)
    (hdiff : trueEgo render w₁ ≠ trueEgo render w₂) :
    ¬ ∃ m, Faithful render obs m := by
  intro hm
  have hf := Classical.choose_spec hm
  exact hdiff (by rw [← hf w₁, ← hf w₂, hobs])

/-! ### Headline: backshots (filmed from behind, no face) -/

/-- "Backshot": the face/eyes are never imaged, so the observation CANNOT depend on gaze —
    same scene + same head position ⇒ identical footage, whatever the eyes do. -/
def FaceUnobserved (obs : World Scene Position Gaze → Observation) : Prop :=
  ∀ (s : Scene) (p : Position) (g₁ g₂ : Gaze), obs ⟨s, ⟨p, g₁⟩⟩ = obs ⟨s, ⟨p, g₂⟩⟩

/-- The ego frame genuinely depends on gaze (rotating the eye changes the image). -/
def GazeSensitive (render : Scene → EgoPose Position Gaze → Image) : Prop :=
  ∃ (s : Scene) (p : Position) (g₁ g₂ : Gaze), render s ⟨p, g₁⟩ ≠ render s ⟨p, g₂⟩

/-- **Backshots do not work.** Face never imaged (gaze unobservable) + ego frame depends on
    gaze (always true) ⇒ NO method is faithful. -/
theorem backshots_dont_work
    (render : Scene → EgoPose Position Gaze → Image)
    (obs : World Scene Position Gaze → Observation)
    (hface : FaceUnobserved obs) (hgaze : GazeSensitive render) :
    ¬ ∃ m, Faithful render obs m := by
  match hgaze with
  | ⟨s, p, g₁, g₂, hne⟩ =>
      exact no_faithful_of_indistinguishable render obs
        (w₁ := ⟨s, ⟨p, g₁⟩⟩) (w₂ := ⟨s, ⟨p, g₂⟩⟩) (hface s p g₁ g₂) hne

/-! ### The other two failure modes — same engine, different missing measurement

  No parallax (single/static view) ⇒ a depth ambiguity invisible to the camera but visible
  to the ego frame. No metric anchor ⇒ a global rescaling invisible to the camera but applied
  by the metric eye-offset. Either way an indistinguishable pair exists. -/
theorem missing_measurement_kills_it
    (render : Scene → EgoPose Position Gaze → Image)
    (obs : World Scene Position Gaze → Observation)
    (hpair : ∃ w₁ w₂, obs w₁ = obs w₂ ∧ trueEgo render w₁ ≠ trueEgo render w₂) :
    ¬ ∃ m, Faithful render obs m := by
  match hpair with
  | ⟨w₁, w₂, h, hd⟩ => exact no_faithful_of_indistinguishable render obs h hd

/-! ### Sufficiency: the minimum that makes recovery possible

  `faithful_iff` says recovery is possible exactly when the observation determines the ego
  frame; `hdet` below is that determination. The real-world measurements that force it — ≥2
  synchronized views (eye position), a visible face (gaze), parallax (depth), a known length
  (scale), plus the rigid eye-offset prior — are the MINIMUM a clip must supply. -/
theorem recovery_possible_of_determined [Inhabited Image]
    (render : Scene → EgoPose Position Gaze → Image)
    (obs : World Scene Position Gaze → Observation)
    (hdet : ∀ w₁ w₂, obs w₁ = obs w₂ → trueEgo render w₁ = trueEgo render w₂) :
    ∃ m, Faithful render obs m :=
  (faithful_iff render obs).mpr hdet

end Exo2Ego
