-- Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
-- MindIE is licensed under Mulan PSL v2.
-- You can use this software according to the terms and conditions of the Mulan PSL v2.
-- You may obtain a copy of Mulan PSL v2 at:
--          http://license.coscl.org.cn/MulanPSL2
-- THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
-- EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
-- MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
-- See the Mulan PSL v2 for more details.

import FeatureDesign.Residual

namespace FeatureDesign.Calibration
open FeatureDesign.Interval FeatureDesign.Residual FeatureDesign.Tails

/-- Patches are partial. In particular a high-variance or absent distribution
    cannot accidentally turn into a zero-duration measurement. -/
structure CalibrationOverlay where
  supplement : Nat → Option Pair
  effect : Nat → Effect

def Ordered (i : Nat) (x : Triple) : Prop :=
  if 12 ≤ i ∧ i < 15 then x.opt ≤ x.mid ∧ x.mid ≤ x.cons
  else 0 < x.cons ∧ x.cons ≤ x.mid ∧ x.mid ≤ x.opt

def Legal (o : CalibrationOverlay) (base : Nat → Band)
    (kind : Nat → Nat) (work : Nat → Work) : Prop :=
  (∀ i m c, o.supplement i = some (m,c) →
    (base i).measured = false ∧ Ordered i ⟨(base i).rates.opt,m,c⟩) ∧
  (∀ j, (o.effect j).ok (kind j) (work j) = true)

theorem fill_peak (b : Band) (p : Option Pair) :
    (fill b p).rates.opt = b.rates.opt := by
  cases p <;> simp [fill] <;> split <;> rfl

theorem measured_immutable (b : Band) (p : Option Pair) (h : b.measured = true) :
    fill b p = b := by simp [fill, h]

theorem supplement_order (o : CalibrationOverlay) (base : Nat → Band)
    (kind : Nat → Nat) (work : Nat → Work) (legal : Legal o base kind work)
    (i : Nat) (orig : Ordered i (base i).rates) :
    Ordered i (fill (base i) (o.supplement i)).rates := by
  cases e : o.supplement i with
  | none => simpa [fill] using orig
  | some pair =>
    rcases pair with ⟨m,c⟩
    obtain ⟨missing,order⟩ := legal.1 i m c e
    simpa [fill, missing] using order

theorem optimistic_clock (base : List Band) (patches : Band → Option Pair) :
    clock (base.map (fun b => fill b (patches b))) 0 = clock base 0 := by
  simp [clock, Triple.get, List.map_map, Function.comp_def, fill_peak]

theorem up_le_iff (w r t : Nat) (hr : 0 < r) : up w r ≤ t ↔ w ≤ t*r := by
  unfold up
  rw [← Nat.lt_succ_iff, Nat.div_lt_iff_lt_mul hr, Nat.succ_mul]
  omega

theorem rounded_mono {w v r s : Nat} (amounts : w ≤ v) (rates : s ≤ r) (pos : 0 < s) :
    up w r ≤ up v s := by
  have h := (up_le_iff v s (up v s) pos).mp (Nat.le_refl _)
  exact (up_le_iff w r _ (Nat.lt_of_lt_of_le pos rates)).mpr
    (Nat.le_trans amounts (Nat.le_trans h (Nat.mul_le_mul_left _ rates)))

/-- The effective rate is represented exactly by its numerator over 1000.
    No rounding to a zero integer rate is necessary. -/
theorem p21_effective_rate (r t : Nat) (hr : 0 < r) (ht : 0 < t) (cap : t ≤ 1000) :
    0 < r*t ∧ r*t ≤ r*1000 := ⟨Nat.mul_pos hr ht, Nat.mul_le_mul_left r cap⟩

theorem p21_extra_mono (n a b : Nat) (pos : 0 < b) (order : b ≤ a) :
    extraBytes n a ≤ extraBytes n b :=
  rounded_mono (Nat.mul_le_mul_left _ (Nat.sub_le_sub_left order _)) order pos

theorem p21_reads_mono (xs : List (Nat × Pair))
    (ok : xs.all (fun (n,a,b) => 0 < n && 0 < b && b ≤ a && a ≤ 1000) = true) :
    (xs.map fun (n,t) => extraBytes n (endpoint 1 t)).sum ≤
    (xs.map fun (n,t) => extraBytes n (endpoint 2 t)).sum := by
  induction xs with
  | nil => exact Nat.le_refl _
  | cons x xs ih =>
    rcases x with ⟨n,a,b⟩
    rw [List.all_cons, Bool.and_eq_true] at ok
    have first := ok.1
    simp only [Bool.and_eq_true, decide_eq_true_eq] at first
    simp only [List.map_cons, List.sum_cons]
    exact Nat.add_le_add (p21_extra_mono n a b first.1.1.2 first.1.2) (ih ok.2)

structure SlowerRates (m c : Rates) : Prop where
  hbm : 0 < c.getD 0 0 ∧ c.getD 0 0 ≤ m.getD 0 0
  link : 0 < c.getD 1 0 ∧ c.getD 1 0 ≤ m.getD 1 0
  startup : m.getD 12 0 ≤ c.getD 12 0
  barrier : m.getD 13 0 ≤ c.getD 13 0
  sync : m.getD 14 0 ≤ c.getD 14 0

theorem p21_gather_mono {m c : Rates} (rates : SlowerRates m c) (w : Work)
    (xs : List (Nat × Pair))
    (ok : xs.all (fun (n,a,b) => 0 < n && 0 < b && b ≤ a && a ≤ 1000) = true) :
    gatherFloor m w xs 1 ≤ gatherFloor c w xs 2 := by
  unfold gatherFloor
  split
  · exact Nat.le_refl _
  · exact Nat.add_le_add
      (charge_mono (Nat.add_le_add_left (p21_reads_mono xs ok) _) rates.hbm.2 rates.hbm.1)
      (Nat.add_le_add (Nat.mul_le_mul_left _ rates.barrier) (Nat.mul_le_mul_left _ rates.sync))

theorem p22_arbitration (a b s t : Nat) (h : a ≤ b) (l : 1000 ≤ s) (u : s ≤ t) :
    a ≤ up (a*s) 1000 ∧ up (a*s) 1000 ≤ up (b*t) 1000 := by
  constructor
  · have hx := (up_le_iff (a*s) 1000 _ (by decide)).mp (Nat.le_refl _)
    have hy := Nat.le_trans (Nat.mul_le_mul_left a l) hx
    omega
  · exact rounded_mono (Nat.mul_le_mul h u) (Nat.le_refl _) (by decide)

theorem p23_segment_mono {m c : Rates} (rates : SlowerRates m c) (w : Work)
    (a b x y u v : Nat) (p : 0 < b) (h : b ≤ a) (delay : x ≤ y) (wall : u ≤ v) :
    linkFloor m w a x u ≤ linkFloor c w b y v := by
  have pa : a ≠ 0 := by omega
  have pb : b ≠ 0 := by omega
  simp only [linkFloor, beq_iff_eq, pa, pb, if_false]
  have hc := rates.link
  have hh : ns (amount w 1) (min (m.getD 1 0) a) ≤ ns (amount w 1) (min (c.getD 1 0) b) :=
    charge_mono (Nat.le_refl _) (by omega) (by omega)
  exact Nat.max_le.mpr ⟨Nat.le_trans (Nat.add_le_add hh delay) (Nat.le_max_left ..),
    Nat.le_trans wall (Nat.le_max_right ..)⟩

theorem p24_dispatch_mono {a b x y : Nat} (h : a ≤ b) (delay : x ≤ y) :
    a ≤ a+x ∧ a+x ≤ b+y := ⟨by omega, Nat.add_le_add h delay⟩

theorem stack_extends (a g b s n d : Nat) : a ≤ stack a g b s n d := by
  unfold stack
  omega

theorem calibrated_interval (e : Effect) (w : Work) (kind : Nat) (opt m c : Rates)
    (valid : e.ok kind w = true) (rates : SlowerRates m c)
    (a b z x y v : Nat) (lo : a ≤ b) (hi : b ≤ z) (branches : y ≤ v) :
    applyEffect 0 opt w a x e = a ∧
    a ≤ applyEffect 1 m w b y e ∧ applyEffect 1 m w b y e ≤ applyEffect 2 c w z v e ∧
    b ≤ applyEffect 1 m w b y e ∧ z ≤ applyEffect 2 c w z v e := by
  simp only [Effect.ok, Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq, beq_iff_eq] at valid
  obtain ⟨⟨⟨⟨⟨⟨reads,_⟩,s⟩,t⟩,_⟩,net⟩,extra⟩ := valid
  have gather := p21_gather_mono rates w e.reads reads
  have arb := (p22_arbitration y v _ _ branches s t).2
  have link : linkFloor m w e.network.1 e.startup.1 e.inclusive.1 ≤
      linkFloor c w e.network.2 e.startup.2 e.inclusive.2 := by
    rcases net with off | ⟨⟨⟨⟨_,p⟩,h⟩,d⟩,e⟩
    · simp [off.1.1, linkFloor]
    · exact p23_segment_mono rates w _ _ _ _ _ _ p h d e
  refine ⟨rfl, Nat.le_trans lo (stack_extends _ _ _ _ _ _), ?_,
    stack_extends _ _ _ _ _ _, stack_extends _ _ _ _ _ _⟩
  apply (p24_dispatch_mono _ extra).2
  have join : ∀ {a b c d : Nat}, a ≤ b → c ≤ d → max a c ≤ max b d := by
    intros; omega
  exact join (join (join hi gather) arb) link

/-- Port order for a supplemented rate or delay channel. -/
def unitPort (i n : Nat) (v : Nat) : Port :=
  if 12 ≤ i ∧ i < 15 then ⟨0,1,n,v⟩ else ⟨n,v,0,0⟩

theorem channel_slower {i : Nat} {x : Triple} (h : Ordered i x) (n : Nat) :
    Slower (unitPort i n x.opt) (unitPort i n x.mid) ∧
    Slower (unitPort i n x.mid) (unitPort i n x.cons) := by
  unfold Ordered at h
  unfold unitPort
  split
  · split at h
    · exact ⟨⟨by simp, by simp, by simp, by simp, h.1⟩,⟨by simp, by simp, by simp, by simp, h.2⟩⟩
    · contradiction
  · split at h
    · contradiction
    · exact ⟨⟨by simp, Nat.lt_of_lt_of_le h.1 h.2.1, h.2.2, by simp, by simp⟩,
             ⟨by simp, h.1, h.2.1, by simp, by simp⟩⟩

def supplied (o : CalibrationOverlay) (b : Nat → Band) (i : Nat) :=
  (fill (b i) (o.supplement i)).rates

theorem supplemented_schedule (o : CalibrationOverlay) (base : Nat → Band)
    (kind : Nat → Nat) (work : Nat → Work) (legal : Legal o base kind work)
    (orig : ∀ i, Ordered i (base i).rates) (n : Nat → Nat) (s : Schedule) :
    let time := fun (f : Triple → Nat) => s.time (fun i => unitPort i (n i) (f (supplied o base i)))
    time Triple.opt = s.time (fun i => unitPort i (n i) (base i).rates.opt) ∧
    time Triple.opt ≤ time Triple.mid ∧ time Triple.mid ≤ time Triple.cons := by
  have h := fun i => channel_slower (supplement_order o base kind work legal i (orig i)) (n i)
  exact ⟨by simp [supplied, fill_peak],
         schedule_mono s (fun i => (h i).1), schedule_mono s (fun i => (h i).2)⟩

/-- Propagate the hard equality through arbitrary nested serial and parallel jobs. -/
inductive Tree where
  | leaf (i : Nat)
  | serial (a b : Tree)
  | parallel (i : Nat) (a b : Tree)

def Tree.run (f : Nat → Nat → Nat → Nat) (cost : Nat → Nat) : Tree → Nat
  | .leaf i => f i (cost i) 0
  | .serial a b => a.run f cost + b.run f cost
  | .parallel i a b =>
    let branch := max (a.run f cost) (b.run f cost)
    f i (max (cost i) branch) branch

def empirical (o : CalibrationOverlay) (work : Nat → Work) (r : Rates) (tier : Nat)
    (i base branch : Nat) := applyEffect tier r (work i) base branch (o.effect i)

theorem hard_tree (o : CalibrationOverlay) (work : Nat → Work) (r : Rates)
    (cost : Nat → Nat) (s : Tree) :
    s.run (empirical o work r 0) cost = s.run (fun _ x _ => x) cost := by
  induction s <;> simp_all [Tree.run, empirical, applyEffect]

theorem coupled_tree_order (o : CalibrationOverlay) (kind : Nat → Nat) (work : Nat → Work)
    (base : Nat → Band) (legal : Legal o base kind work)
    (r m c : Rates) (rates : SlowerRates m c) (l u v : Nat → Nat)
    (lo : ∀ i, l i ≤ u i) (hi : ∀ i, u i ≤ v i) (s : Tree) :
    s.run (empirical o work r 0) l ≤ s.run (empirical o work m 1) u ∧
    s.run (empirical o work m 1) u ≤ s.run (empirical o work c 2) v := by
  induction s with
  | leaf i =>
    have h := calibrated_interval _ _ _ r m c (legal.2 i) rates _ _ _ 0 0 0 (lo i) (hi i) (Nat.le_refl _)
    exact ⟨h.2.1,h.2.2.1⟩
  | serial a b ha hb => exact ⟨Nat.add_le_add ha.1 hb.1, Nat.add_le_add ha.2 hb.2⟩
  | parallel i a b ha hb =>
    have join : ∀ {a b c d : Nat}, a ≤ b → c ≤ d → max a c ≤ max b d := by
      intros; omega
    have ab := join ha.1 hb.1
    have bc := join ha.2 hb.2
    have h := calibrated_interval _ _ _ r m c (legal.2 i) rates _ _ _ 0 _ _
      (join (lo i) ab) (join (hi i) bc) bc
    exact ⟨h.2.1,h.2.2.1⟩

theorem cross_regime_hull (hard mid sameShapeTail outerTail : Nat)
    (h : hard ≤ mid) (e : mid ≤ sameShapeTail) :
    hard ≤ mid ∧ mid ≤ max outerTail sameShapeTail ∧
    outerTail ≤ max outerTail sameShapeTail ∧
    (∀ n, outerTail ≤ n → sameShapeTail ≤ n → max outerTail sameShapeTail ≤ n) := by
  refine ⟨h, Nat.le_trans e (Nat.le_max_right _ _), Nat.le_max_left _ _, ?_⟩
  intro n left right
  omega

theorem no_false_pruning (q : Demand) (split capacity oldTail newTail oldGap newGap : Bool)
    (tokens : Tails.Rat) (o : CalibrationOverlay) (work : Nat → Work) (r : Rates)
    (cost : Nat → Nat) (p d : Tree) :
    let passes := fun f => capacity && fits q split tokens (p.run f cost) (d.run f cost)
    verdict (passes (empirical o work r 0)) newTail newGap = 0 ↔
    verdict (passes (fun _ x _ => x)) oldTail oldGap = 0 := by
  simp only [excluded_iff, hard_tree]

theorem pending_iff (todo done : List Nat) (k : Nat) :
    k ∈ pending todo done ↔ k ∈ todo ∧ k ∉ done := by
  simp [pending]

theorem completed_workorder_removed {todo done : List Nat} {k : Nat} (h : k ∈ done) :
    k ∉ pending todo done := by simp [pending_iff, h]

theorem workorders_shrink {todo done : List Nat} {k : Nat} (ht : k ∈ todo) (hd : k ∈ done) :
    (pending todo done).length < todo.length := by
  induction todo with
  | nil => simp at ht
  | cons x xs ih =>
    rw [pending, List.filter_cons]
    split
    · rename_i h
      have neq : k ≠ x := by intro he; subst x; simp [hd] at h
      have sub := ih ((List.mem_cons.mp ht).resolve_left neq)
      exact Nat.succ_lt_succ sub
    · exact Nat.lt_succ_of_le (List.length_filter_le _ _)

structure Candidate where
  physical : Bool
  external : Bool
  missing : List Nat
  tail : Bool
  calibratedTail : Bool

def previous (p : Candidate) :=
  verdict p.physical p.tail (p.external || !p.missing.isEmpty)

def current (done : List Nat) (p : Candidate) :=
  verdict p.physical p.calibratedTail (p.external || !(pending p.missing done).isEmpty)

theorem closes_last_gap (done : List Nat) (p : Candidate) (k : Nat)
    (old : previous p = 1) (noOther : p.external = false) (only : p.missing = [k])
    (complete : k ∈ done) :
    current done p = 3 ∨ current done p = 2 := by
  cases hp : p.physical <;> cases ht : p.calibratedTail <;>
    simp [previous, current, hp, ht, noOther, only, pending, complete, verdict] at old ⊢

theorem no_new_open (done : List Nat) (p : Candidate) (h : current done p = 1) :
    previous p = 1 := by
  cases hp : p.physical <;> cases hx : p.external <;> cases hg : p.missing <;>
    simp [previous, current, hp, hx, hg, pending, verdict] at h ⊢
  all_goals split at h <;> contradiction

theorem open_cons (v : Nat) (xs : List Nat) :
    openCount (v::xs) = openCount xs + (if v = 1 then 1 else 0) := by
  by_cases h : v = 1 <;> simp [openCount, h]

theorem open_nonincrease (done : List Nat) (ps : List Candidate) :
    openCount (ps.map (current done)) ≤ openCount (ps.map previous) := by
  induction ps with
  | nil => exact Nat.le_refl _
  | cons p ps ih =>
    simp only [List.map_cons, open_cons]
    by_cases h : current done p = 1
    · simp [h, no_new_open done p h, ih]
    · simp only [if_neg h]; omega

theorem open_strict (done : List Nat) (ps : List Candidate) (p : Candidate) (k : Nat)
    (mem : p ∈ ps) (old : previous p = 1) (noOther : p.external = false)
    (only : p.missing = [k]) (complete : k ∈ done) :
    openCount (ps.map (current done)) < openCount (ps.map previous) := by
  induction ps with
  | nil => simp at mem
  | cons a ps ih =>
    simp only [List.map_cons, open_cons]
    by_cases eq : p = a
    · subst a
      have closed := closes_last_gap done p k old noOther only complete
      have fewer := open_nonincrease done ps
      simp only [if_neg (show current done p ≠ 1 by omega), if_pos old]; omega
    · have fewer := ih ((List.mem_cons.mp mem).resolve_left eq)
      have next := no_new_open done a
      split <;> split <;> omega

/-- Reclassify on the same inclusive events and exposed ownership. Filling
    an absent lane may turn it into a measured slow event, but can never
    increase the pool of unexplained time or hide a physical contradiction. -/
theorem residual_contraction (xs : List Event) (a b : Price) (mode : Nat) (frag : Bool)
    (floor : a.ns.opt = b.ns.opt) (order : a.ns.opt ≤ a.ns.cons)
    (tail : a.ns.cons ≤ b.ns.cons) (missing : b.missing = true → a.missing = true) :
    unexplained xs b (reason xs b mode frag) ≤ unexplained xs a (reason xs a mode frag) := by
  by_cases clip : xs.any Event.clipped = true
  · simp [reason,clip,unexplained]
  by_cases u : mode = 3
  · simp [reason,clip,u,unexplained]
  by_cases v : mode = 4
  · simp [reason,clip,u,v,unexplained]
  by_cases below : inclusive xs < a.ns.opt
  · simp [reason,clip,u,v,← floor,below,unexplained]
  simp only [reason, clip, if_false, beq_iff_eq, u, v, ← floor, below]
  cases ma : a.missing <;> cases mb : b.missing <;> simp [ma,mb] at missing ⊢
  all_goals
    by_cases s : inclusive xs ≤ a.ns.cons
    · have t := Nat.le_trans s tail
      simp [s,t,unexplained,← floor]
    · by_cases t : inclusive xs ≤ b.ns.cons
      · simp [s,t,unexplained,← floor]
      · cases frag <;> by_cases occ : mode = 0 ∧ xs.length = 1 <;>
          simp [s,t,unexplained,occ,← floor] <;> omega

theorem alert_invariant (xs : List Event) (a b : Price) (mode : Nat) (frag : Bool)
    (floor : a.ns.opt = b.ns.opt) :
    reason xs a mode frag = 3 ↔ reason xs b mode frag = 3 := by
  simp only [reason, floor]
  split <;> try simp
  all_goals repeat' first | split | decide | contradiction | rfl

theorem delta_conserves (xs : List Delta)
    (ok : ∀ d ∈ xs, d.before = d.after + d.resolved)
    (acc : Delta) (h : acc.before = acc.after + acc.resolved) :
    let z := xs.foldl (fun a b => ⟨a.before+b.before,a.after+b.after,a.resolved+b.resolved⟩) acc
    z.before = z.after + z.resolved := by
  induction xs generalizing acc with
  | nil => exact h
  | cons x xs ih =>
    have hx := ok x (by simp)
    apply ih (fun d hd => ok d (by simp [hd]))
    simp only
    omega

theorem window_contraction (xs : List Delta)
    (ok : ∀ d ∈ xs, d.before = d.after + d.resolved) :
    (totalDelta xs).after ≤ (totalDelta xs).before := by
  have h : (totalDelta xs).before = (totalDelta xs).after + (totalDelta xs).resolved :=
    delta_conserves xs ok ⟨0,0,0⟩ rfl
  omega

#print axioms fill_peak
#print axioms measured_immutable
#print axioms supplement_order
#print axioms optimistic_clock
#print axioms up_le_iff
#print axioms rounded_mono
#print axioms p21_effective_rate
#print axioms p21_extra_mono
#print axioms p21_reads_mono
#print axioms p21_gather_mono
#print axioms p22_arbitration
#print axioms p23_segment_mono
#print axioms p24_dispatch_mono
#print axioms stack_extends
#print axioms calibrated_interval
#print axioms channel_slower
#print axioms supplemented_schedule
#print axioms hard_tree
#print axioms coupled_tree_order
#print axioms cross_regime_hull
#print axioms no_false_pruning
#print axioms pending_iff
#print axioms completed_workorder_removed
#print axioms workorders_shrink
#print axioms closes_last_gap
#print axioms no_new_open
#print axioms open_cons
#print axioms open_nonincrease
#print axioms open_strict
#print axioms residual_contraction
#print axioms alert_invariant
#print axioms delta_conserves
#print axioms window_contraction

end FeatureDesign.Calibration
