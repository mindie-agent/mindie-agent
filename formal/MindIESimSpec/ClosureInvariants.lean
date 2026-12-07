-- Copyright (c) 2026 MindIE Agent Contributors
-- SPDX-License-Identifier: MulanPSL-2.0
import MindIESimSpec.ShardingAndLayout

namespace MindIESimSpec.ClosureInvariants

open MindIESimSpec.ShardingAndLayout (alignUp ceilDiv ceilDiv_bounds)

/-! INV-SCALE-SPAN. Quotient image of global half-open element coordinates. -/

def touchedGroup (lo hi width group : Nat) : Prop :=
  0 < width ∧ ∃ i, lo ≤ i ∧ i < hi ∧ i / width = group

def scaleGroupIDs (lo hi width : Nat) : List Nat :=
  if lo < hi ∧ 0 < width then List.range' (lo / width) ((hi - 1) / width - lo / width + 1)
  else []

def globalScaleGroups (lo hi width : Nat) : Nat := (scaleGroupIDs lo hi width).length

theorem quotient_image_interval {lo hi w q : Nat} (hne : lo < hi) (hw : 0 < w) :
    touchedGroup lo hi w q ↔ lo / w ≤ q ∧ q ≤ (hi - 1) / w := by
  constructor
  · rintro ⟨_, i, hlo, hhi, rfl⟩
    constructor
    · apply (Nat.le_div_iff_mul_le hw).2
      exact Nat.le_trans (Nat.div_mul_le_self lo w) hlo
    · apply (Nat.le_div_iff_mul_le hw).2
      have := Nat.div_mul_le_self i w
      omega
  · rintro ⟨hqlo, hqhi⟩
    by_cases first : q = lo / w
    · exact ⟨hw, lo, Nat.le_refl _, hne, first.symm⟩
    · have left : lo < q * w := (Nat.div_lt_iff_lt_mul hw).1 (by omega)
      have right := (Nat.le_div_iff_mul_le hw).1 hqhi
      exact ⟨hw, q*w, Nat.le_of_lt left, by omega, Nat.mul_div_cancel q hw⟩

theorem scale_group_enumeration (lo hi w q : Nat) :
    q ∈ scaleGroupIDs lo hi w ↔ touchedGroup lo hi w q := by
  unfold scaleGroupIDs
  split
  · next h =>
    rw [List.mem_range'_1, quotient_image_interval h.1 h.2]
    have ordered : lo / w ≤ (hi - 1) / w := (Nat.le_div_iff_mul_le h.2).2
      (Nat.le_trans (Nat.div_mul_le_self lo w) (by omega))
    omega
  · next h =>
    simp only [List.not_mem_nil, false_iff]
    rintro ⟨hw, i, hlo, hhi, _⟩
    exact h ⟨Nat.lt_of_le_of_lt hlo hhi, hw⟩

theorem scale_group_cardinality {lo hi w : Nat} (hne : lo < hi) (hw : 0 < w) :
    (scaleGroupIDs lo hi w).Nodup ∧
    globalScaleGroups lo hi w = (hi - 1) / w - lo / w + 1 := by
  simp [globalScaleGroups, scaleGroupIDs, hne, hw, List.nodup_range']

theorem globalScaleGroups_empty {lo hi w : Nat} (h : hi ≤ lo ∨ w = 0) :
    globalScaleGroups lo hi w = 0 := by
  have : ¬ (lo < hi ∧ 0 < w) := by omega
  simp [globalScaleGroups, scaleGroupIDs, this]

theorem scale_group_translation (lo hi w k : Nat) (hw : 0 < w) :
    globalScaleGroups (lo + k*w) (hi + k*w) w = globalScaleGroups lo hi w := by
  by_cases h : lo < hi
  · have h' : lo + k*w < hi + k*w := by omega
    rw [(scale_group_cardinality h' hw).2, (scale_group_cardinality h hw).2]
    have shift : hi + k*w - 1 = (hi - 1) + k*w := by omega
    rw [shift, Nat.add_mul_div_right _ _ hw, Nat.add_mul_div_right _ _ hw]
    omega
  · rw [globalScaleGroups_empty (Or.inl (by omega)), globalScaleGroups_empty (Or.inl (by omega))]

/-- A one-element shift can change the cardinality at every nontrivial group width. -/
theorem unaligned_translation_changes_count {w : Nat} (wide : 1 < w) :
    ∃ lo hi, hi - lo = w ∧ hi + 1 - (lo + 1) = w ∧
      globalScaleGroups lo hi w = 1 ∧ globalScaleGroups (lo+1) (hi+1) w = 2 := by
  have hw : 0 < w := by omega
  refine ⟨0, w, by omega, by omega, ?_, ?_⟩
  · rw [(scale_group_cardinality hw hw).2, Nat.div_eq_of_lt (show w-1 < w by omega)]
    simp
  · rw [(scale_group_cardinality (by omega : 0+1 < w+1) hw).2]
    simp [Nat.div_self hw, Nat.div_eq_of_lt wide]

/-! INV-POINTWISE-GATE. All errors share the same (possibly scaled integer) unit. -/
def pointwiseWithin (limit : Nat) (errors : List Nat) : Prop :=
  ∀ e ∈ errors, e ≤ limit

def sumList : List Nat → Nat
  | [] => 0
  | x :: xs => x + sumList xs

theorem pointwise_implies_sum_bound (limit : Nat) (errors : List Nat)
    (h : pointwiseWithin limit errors) : sumList errors ≤ errors.length * limit := by
  induction errors with
  | nil => simp [sumList]
  | cons x xs ih =>
    have hx := h x (by simp)
    have hxs := ih (fun y hy => h y (by simp [hy]))
    simp only [sumList, List.length_cons, Nat.succ_mul]
    omega

theorem aggregate_converse_fails {limit : Nat} (positive : 0 < limit) :
    ∃ errors, sumList errors ≤ errors.length * limit ∧ ¬ pointwiseWithin limit errors := by
  refine ⟨[0, limit + 1], ?_, ?_⟩
  · simp [sumList, Nat.succ_mul]
    omega
  · intro h
    have := h (limit + 1) (by simp)
    omega

/-! INV-WINDOW-GROUP. A lost row occurs exactly when its key occurs after a break. -/
def fullKeyCount (k : Nat) : List Nat → Nat := List.count k

def adjacentFirstRunCount (k : Nat) : List Nat → Nat
  | [] => 0
  | x :: xs => if x = k then 1 + adjacentFirstRunCount k xs else 0

def afterBreak (k : Nat) : List Nat → Prop
  | [] => False
  | x :: xs => if x = k then afterBreak k xs else k ∈ xs

theorem prefix_count_le_full (k : Nat) (keys : List Nat) :
    adjacentFirstRunCount k keys ≤ fullKeyCount k keys := by
  induction keys with
  | nil => simp [adjacentFirstRunCount, fullKeyCount]
  | cons x xs ih =>
    by_cases h : x = k
    · subst x
      simp [adjacentFirstRunCount, fullKeyCount, Nat.add_comm] at *
      omega
    · simp [adjacentFirstRunCount, h]

theorem prefix_count_strict_iff_reappearance (k : Nat) (keys : List Nat) :
    adjacentFirstRunCount k keys < fullKeyCount k keys ↔ afterBreak k keys := by
  induction keys with
  | nil => simp [adjacentFirstRunCount, fullKeyCount, afterBreak]
  | cons x xs ih =>
    by_cases h : x = k
    · subst x
      simp [adjacentFirstRunCount, fullKeyCount, afterBreak]
      rw [← ih]
      unfold fullKeyCount
      omega
    · simp [adjacentFirstRunCount, fullKeyCount, afterBreak, h, List.count_cons, List.count_pos_iff]

def windowComplete (count : Nat) (flags : Bool) := decide (0 < count) && flags

theorem window_complete_iff (count : Nat) (flags : Bool) :
    windowComplete count flags = true ↔ 0 < count ∧ flags = true := by simp [windowComplete]

/-! INV-CONSERVATION-PHANTOM. Source and graph ledgers are multisets. A consumer
port must resolve to that named port of the specified producer. -/
def portsClosed {Producer Port : Type} (outputs : Producer → List Port)
    (inputs : List (Producer × Port)) : Prop :=
  ∀ edge ∈ inputs, edge.2 ∈ outputs edge.1

theorem producer_port_closure {Producer Port : Type} {outputs : Producer → List Port}
    {inputs : List (Producer × Port)} :
    portsClosed outputs inputs ↔
      ∀ edge ∈ inputs, ∃ i : Nat, (outputs edge.1)[i]? = some edge.2 := by
  simp only [portsClosed, List.mem_iff_getElem? (l := outputs _)]

theorem phantom_port_rejected {Producer Port : Type} {outputs : Producer → List Port}
    {inputs : List (Producer × Port)} {edge : Producer × Port}
    (consumed : edge ∈ inputs) (absent : edge.2 ∉ outputs edge.1) :
    ¬ portsClosed outputs inputs := fun closed => absent (closed edge consumed)

def obligationsConserved {Key : Type} [DecidableEq Key] (source graph : List Key) : Prop :=
  ∀ key, source.count key = graph.count key

theorem conservation_iff_permutation {Key : Type} [DecidableEq Key] (source graph : List Key) :
    obligationsConserved source graph ↔ source.Perm graph := by
  exact List.perm_iff_count.symm

theorem phantom_obligation_rejected {Key : Type} [DecidableEq Key] {source graph : List Key}
    (key : Key) (closed : obligationsConserved source graph) :
    ¬ obligationsConserved source (key :: graph) := by
  intro extra
  have before := closed key
  have after := extra key
  simp at after
  omega

/-! INV-PLAN-IDENTITY. Layer and payload both participate in obligation identity. -/
def layerObligation {Feature : Type} (layer : Nat) (feature : Feature) := (layer, feature)

theorem layer_indexed_injectivity {Feature : Type} {l r : Nat} {x y : Feature} :
    layerObligation l x = layerObligation r y ↔ l = r ∧ x = y := by simp [layerObligation]

theorem moving_layer_obligation_changes_ledger {Feature : Type} [DecidableEq Feature]
    (other : List (Nat × Feature)) (feature : Feature) {old new : Nat} (moved : old ≠ new) :
    ¬ obligationsConserved (layerObligation old feature :: other)
      (layerObligation new feature :: other) := by
  intro conserved
  have perm := (conservation_iff_permutation _ _).mp conserved
  have single : [layerObligation old feature].Perm [layerObligation new feature] :=
    (List.perm_append_right_iff other).mp perm
  have member := single.subset (List.mem_singleton_self _)
  simp [layerObligation, moved] at member

/-! INV-PURE-BYTES-REPLAY. The decoder and executor have no other inputs. -/
theorem canonical_bytes_determine_receipt {Plan Bytes Receipt : Type}
    (decode : Bytes → Plan) (eval : Plan → Receipt) {a b : Bytes} (h : a = b) :
    eval (decode a) = eval (decode b) := congrArg (fun bytes => eval (decode bytes)) h

theorem distinct_receipts_require_distinct_bytes {Plan Bytes Receipt : Type}
    (decode : Bytes → Plan) (eval : Plan → Receipt) {a b : Bytes}
    (h : eval (decode a) ≠ eval (decode b)) : a ≠ b :=
  fun same => h (canonical_bytes_determine_receipt decode eval same)

/-! INV-SINGLE-RECEIPT-SURFACE. Clients can expose different representations
while recovering the same coordinate of the one constructed receipt. -/
theorem surface_projection_consistency {Receipt A B Field : Type}
    (left : Receipt → A) (right : Receipt → B) (field : Receipt → Field)
    (getA : A → Field) (getB : B → Field)
    (ha : ∀ r, getA (left r) = field r) (hb : ∀ r, getB (right r) = field r)
    (r : Receipt) : getA (left r) = getB (right r) := (ha r).trans (hb r).symm

/-! INV-OBS-INVARIANCE. Reconciliation attaches observation-dependent diagnostics
to the sealed pair. Its nominal projection always recovers that pair. -/
def reconciled {Input Plan Receipt Obs Diagnostic : Type}
    (compile : Input → Plan) (eval : Plan → Receipt) (compare : Receipt → Obs → Diagnostic)
    (input : Input) (obs : Obs) :=
  let plan := compile input
  let receipt := eval plan
  ((plan, receipt), compare receipt obs)

theorem nominal_observation_independence {Input Plan Receipt Obs Diagnostic : Type}
    (compile : Input → Plan) (eval : Plan → Receipt) (compare : Receipt → Obs → Diagnostic)
    (input : Input) (first second : Obs) :
    (reconciled compile eval compare input first).1 = (reconciled compile eval compare input second).1 :=
  rfl

/-! INV-ROOFLINE-UPPER-SUPPLY. A slower denominator inflates the proposed floor. -/
theorem effective_rate_inflates_lower_bound {work uEff uUpper : Nat}
    (hu : 0 < uEff) (hle : uEff ≤ uUpper) : work / uUpper ≤ work / uEff := by
  apply (Nat.le_div_iff_mul_le hu).2
  exact Nat.le_trans (Nat.mul_le_mul_left _ hle) (Nat.div_mul_le_self work uUpper)

/-! INV-ROOFLINE-UPPER-SUPPLY. Only compulsory work present in each legal execution
may be transferred through a shared physical rate ceiling. -/
theorem compulsory_work_division_monotone {cut work : Nat} (rate : Nat) (leWork : cut ≤ work) :
    cut / rate ≤ work / rate := by
  cases rate with
  | zero => simp
  | succ r =>
    exact (Nat.le_div_iff_mul_le (Nat.zero_lt_succ r)).2
      (Nat.le_trans (Nat.div_mul_le_self cut (r+1)) leWork)

theorem compulsory_cut_monotone {cut actual upper duration : Nat} (rate : 0 < upper)
    (compulsory : cut ≤ actual) (capacity : actual ≤ duration * upper) :
    cut / upper ≤ actual / upper ∧ actual / upper ≤ duration := by
  constructor
  · exact compulsory_work_division_monotone upper compulsory
  · apply Classical.byContradiction
    intro tooSlow
    have next : duration + 1 ≤ actual / upper := by omega
    have := (Nat.le_div_iff_mul_le rate).1 next
    rw [Nat.add_mul, Nat.one_mul] at this
    omega

/-! INV-CERT-PUBLISHED-FIELD. Equality to the certified field transports its
lower bound to every feasible schedule. -/
theorem published_field_sound {published certified : Nat} {Schedule : Type}
    (duration : Schedule → Nat) (feasible : Schedule → Prop)
    (fieldEq : published = certified) (proof : ∀ s, feasible s → certified ≤ duration s) :
    ∀ s, feasible s → published ≤ duration s := fieldEq.symm ▸ proof

/-! INV-L2-IDENTITY. Exact backing identity and serial miss burst accounting. -/
structure L2RegionKey where
  die : Nat
  alloc : Nat
  lo : Nat
  hi : Nat
  ver : Nat
  deriving DecidableEq

def l2KeyMatch (a b : L2RegionKey) : Bool := decide (a = b)

theorem exact_l2_key_iff (a b : L2RegionKey) :
    l2KeyMatch a b = true ↔ a.die = b.die ∧ a.alloc = b.alloc ∧ a.lo = b.lo ∧
      a.hi = b.hi ∧ a.ver = b.ver := by
  cases a
  cases b
  simp [l2KeyMatch]

theorem different_key_rejects_hit {a b : L2RegionKey} (different : a ≠ b) :
    l2KeyMatch a b = false := by simp [l2KeyMatch, different]

theorem alignUp_subadditive (a b w : Nat) (positive : 0 < w) :
    alignUp (a+b) w ≤ alignUp a w + alignUp b w := by
  have ha := (ceilDiv_bounds a w positive).1
  have hb := (ceilDiv_bounds b w positive).1
  have hc := (ceilDiv_bounds (a+b) w positive).2
  unfold alignUp at *
  rw [← Nat.add_mul]
  apply Nat.mul_le_mul_right
  apply Classical.byContradiction
  intro tooLarge
  have gap : ceilDiv a w + ceilDiv b w + 1 ≤ ceilDiv (a+b) w := by omega
  have := Nat.mul_le_mul_right w gap
  simp only [Nat.add_mul, Nat.one_mul] at this
  omega

theorem serial_half_bursts_double {half : Nat} (positive : 0 < half) :
    alignUp half (2*half) + alignUp half (2*half) = 2 * alignUp (2*half) (2*half) := by
  have w : 0 < 2*half := by omega
  have once : ceilDiv half (2*half) = 1 := by
    unfold ceilDiv
    apply Nat.le_antisymm
    · have := (Nat.div_lt_iff_lt_mul (y := 2) w).2 (show half + (2*half - 1) < 2*(2*half) by omega)
      omega
    · apply (Nat.le_div_iff_mul_le w).2
      omega
  have twice : ceilDiv (2*half) (2*half) = 1 := by
    unfold ceilDiv
    apply Nat.le_antisymm
    · have := (Nat.div_lt_iff_lt_mul (y := 2) w).2
        (show 2*half + (2*half - 1) < 2*(2*half) by omega)
      omega
    · apply (Nat.le_div_iff_mul_le w).2
      omega
  simp only [alignUp, once, twice, Nat.one_mul]
  omega

/-! INV-FOLD-FIXEDPOINT. One-step simulation includes duration and related
successors. Induction then transfers the elapsed time of any unrolled suffix. -/
def runBlocks {State : Type} (step : State → Nat × State) : Nat → State → Nat × State
  | 0, state => (0, state)
  | n+1, state =>
    let first := step state
    let rest := runBlocks step n first.2
    (first.1 + rest.1, rest.2)

theorem simulation_preserves_duration {A B : Type}
    (left : A → Nat × A) (right : B → Nat × B) (related : A → B → Prop)
    (witness : ∀ a b, related a b → (left a).1 = (right b).1 ∧ related (left a).2 (right b).2)
    (n : Nat) {a b} (initial : related a b) :
    (runBlocks left n a).1 = (runBlocks right n b).1 ∧
    related (runBlocks left n a).2 (runBlocks right n b).2 := by
  induction n generalizing a b with
  | zero => exact ⟨rfl, initial⟩
  | succ n ih =>
    obtain ⟨sameTime, next⟩ := witness a b initial
    obtain ⟨suffixTime, final⟩ := ih next
    exact ⟨by simp only [runBlocks, sameTime, suffixTime], final⟩

theorem runBlocks_suffix_composition {State : Type} (step : State → Nat × State)
    (k m : Nat) (state : State) :
    runBlocks step (k+m) state =
      let prefixRun := runBlocks step k state
      let suffixRun := runBlocks step m prefixRun.2
      (prefixRun.1 + suffixRun.1, suffixRun.2) := by
  induction k generalizing state with
  | zero => simp [runBlocks]
  | succ k ih =>
    rw [Nat.succ_add]
    simp only [runBlocks, ih, Nat.add_assoc]

/-- The invariant need only hold from the folding boundary; earlier blocks may have
arbitrary durations. The right-hand system has a stationary state and costs d per block. -/
theorem witnessed_affine_suffix {State : Type} (step : State → Nat × State)
    (invariant : State → Prop) (d k0 m : Nat) (initial : State)
    (atBoundary : invariant (runBlocks step k0 initial).2)
    (sustained : ∀ s, invariant s → (step s).1 = d ∧ invariant (step s).2) :
    (runBlocks step (k0+m) initial).1 = (runBlocks step k0 initial).1 + m*d := by
  let stationary : Unit → Nat × Unit := fun _ => (d, ())
  have stationaryTime : ∀ n, (runBlocks stationary n ()).1 = n*d := by
    intro n
    induction n with
    | zero => simp [runBlocks]
    | succ n ih => simp [runBlocks, stationary, Nat.succ_mul] at *; omega
  have suffix := simulation_preserves_duration step stationary (fun s _ => invariant s)
    (fun s _ h => sustained s h) m (b := ()) atBoundary
  rw [runBlocks_suffix_composition]
  exact congrArg ((runBlocks step k0 initial).1 + ·) (suffix.1.trans (stationaryTime m))

theorem three_points_do_not_identify_future (base slope start later : Nat)
    (past : start + 2 < later) :
    ∃ T U : Nat → Nat,
      (∀ k, start ≤ k → k ≤ start + 2 → T k = U k) ∧ T later < U later ∧
      (∀ k, T k = base + k*slope) := by
  refine ⟨fun k => base + k*slope, fun k => base + k*slope + (k - (start+2)), ?_, ?_, fun _ => rfl⟩
  · intro k _ h
    simp [Nat.sub_eq_zero_of_le h]
  · dsimp
    omega

/-! INV-COMM-ALGEBRA. A directed row has distinct wire and local diagonal
components. Alias elision applies only to the diagonal delivery. -/
def allReduceWork (ranks elems : Nat) : Nat := (ranks - 1)*elems

theorem allreduce_reduction_work_positive {ranks elems : Nat} (hr : 2 ≤ ranks) (he : 0 < elems) :
    0 < allReduceWork ranks elems := Nat.mul_pos (by omega) he

def diagonalBytes (rank : Nat) : List (Nat × Nat) → Nat
  | [] => 0
  | (dst, bytes) :: rest => (if dst = rank then bytes else 0) + diagonalBytes rank rest

def wireBytes (rank : Nat) : List (Nat × Nat) → Nat
  | [] => 0
  | (dst, bytes) :: rest => (if dst = rank then 0 else bytes) + wireBytes rank rest

theorem directed_payload_partition (rank : Nat) (row : List (Nat × Nat)) :
    diagonalBytes rank row + wireBytes rank row = sumList (row.map Prod.snd) := by
  induction row with
  | nil => rfl
  | cons edge rest ih =>
    rcases edge with ⟨dst, bytes⟩
    by_cases localEdge : dst = rank <;>
      simp [diagonalBytes, wireBytes, sumList, localEdge] <;> omega

def localDelivery (localBytes : Nat) (aliases : Bool) : Nat × Nat :=
  if aliases then (0, 0) else (localBytes, localBytes)

theorem nonaliased_diagonal_read_write (rank : Nat) (row : List (Nat × Nat))
    (nonempty : 0 < diagonalBytes rank row) :
    (localDelivery (diagonalBytes rank row) false).1 = diagonalBytes rank row ∧
    (localDelivery (diagonalBytes rank row) false).2 = diagonalBytes rank row ∧
    0 < (localDelivery (diagonalBytes rank row) false).1 := ⟨rfl, rfl, nonempty⟩

/-! INV-PD-RESOURCE. Die and request domains are finite lists. Missing all
demand gives zero makespan, and only work on the same exclusive die adds. -/
def maxList : List Nat → Nat
  | [] => 0
  | x::xs => max x (maxList xs)

theorem finite_max_upper_bound {xs : List Nat} {cap : Nat} :
    maxList xs ≤ cap ↔ ∀ x ∈ xs, x ≤ cap := by
  induction xs with
  | nil => simp [maxList]
  | cons x xs ih => simp [maxList, Nat.max_le, ih]

def dieLoad {Req Die : Type} (work : Req → Die → Nat) (requests : List Req) (die : Die) : Nat :=
  sumList (requests.map fun req => work req die)

def requestPeak {Req Die : Type} (work : Req → Die → Nat) (dies : List Die) (req : Req) : Nat :=
  maxList (dies.map (work req))

theorem max_of_sums_le_sum_of_max {Req Die : Type} (work : Req → Die → Nat)
    (requests : List Req) (dies : List Die) :
    maxList (dies.map (dieLoad work requests)) ≤ sumList (requests.map (requestPeak work dies)) := by
  apply finite_max_upper_bound.mpr
  intro total member
  obtain ⟨die, hd, rfl⟩ := List.mem_map.mp member
  clear member
  induction requests with
  | nil => simp [dieLoad, sumList]
  | cons req rest ih =>
    have peak : work req die ≤ requestPeak work dies req :=
      finite_max_upper_bound.mp (Nat.le_refl _) _ (List.mem_map.mpr ⟨die, hd, rfl⟩)
    simp only [dieLoad, List.map_cons, sumList] at *
    omega

theorem shared_die_contention_strict {Req Die : Type} (work : Req → Die → Nat)
    (a b : Req) (dies : List Die) {die : Die} (member : die ∈ dies)
    (ha : 0 < work a die) (hb : 0 < work b die) :
    max (work a die) (work b die) < maxList (dies.map (dieLoad work [a,b])) := by
  have load := finite_max_upper_bound.mp (Nat.le_refl (maxList (dies.map (dieLoad work [a,b]))))
    (dieLoad work [a,b] die) (List.mem_map.mpr ⟨die, member, rfl⟩)
  simp [dieLoad, sumList] at load
  omega

theorem single_die_peak_le_total (demands : List Nat) : maxList demands ≤ sumList demands := by
  induction demands with
  | nil => exact Nat.le_refl 0
  | cons x xs ih =>
    simp only [maxList, sumList, Nat.max_le]
    omega

theorem single_die_peak_strict {a b : Nat} (other : List Nat) (ha : 0 < a) (hb : 0 < b) :
    maxList (a :: b :: other) < sumList (a :: b :: other) := by
  have := single_die_peak_le_total other
  simp only [maxList, sumList]
  omega

/-! INV-PD-DECODE-SUM. A first-and-tail substitution has a signed direction
under a uniform upper bound on the interior, and is strict at any lower interior. -/
def decodeElapsed (first last : Nat) (interior : List Nat) := first + sumList interior + last

theorem endpoint_sum_strict {first last : Nat} {middle : List Nat}
    (upper : pointwiseWithin last middle) (different : ∃ x ∈ middle, x < last) :
    decodeElapsed first last middle < first + (middle.length + 1)*last := by
  have strict : sumList middle < middle.length*last := by
    induction middle with
    | nil => simp at different
    | cons v vs ih =>
      obtain ⟨x, member, lower⟩ := different
      have tailBound : pointwiseWithin last vs := fun y hy => upper y (by simp [hy])
      have headBound := upper v (by simp)
      simp only [sumList, List.length_cons, Nat.succ_mul]
      rcases List.mem_cons.mp member with rfl | tail
      · have := pointwise_implies_sum_bound last vs tailBound
        omega
      · have := ih tailBound ⟨x, tail, lower⟩
        omega
  simp only [decodeElapsed, Nat.add_mul, Nat.one_mul]
  omega

theorem equal_endpoints_different_sums (first last a b : Nat) (different : a ≠ b) :
    decodeElapsed first last [a] ≠ decodeElapsed first last [b] := by
  simp [decodeElapsed, sumList, different]

/-! INV-CAUSAL-DVFS-WATERFALL. Frequency bands specify service in integral work
units per tick. A band of width zero consumes no time. After finite bands
expire, the last declared background rate continues indefinitely. -/
structure FrequencyBand where
  ticks : Nat
  rateMinusOne : Nat

inductive Segment where
  | fixed (ticks : Nat)
  | sensitive (work : Nat)

/-- Wall ticks needed for sensitive work released at an absolute timestamp. -/
def sensitiveTicks (backgroundMinusOne : Nat) : List FrequencyBand → Nat → Nat → Nat
  | [], _, work => ceilDiv work (backgroundMinusOne + 1)
  | band :: rest, start, work =>
    if band.ticks ≤ start then sensitiveTicks backgroundMinusOne rest (start - band.ticks) work
    else
      let left := band.ticks - start
      let rate := band.rateMinusOne + 1
      if work ≤ left * rate then ceilDiv work rate
      else left + sensitiveTicks backgroundMinusOne rest 0 (work - left * rate)

def advanceSegment (background : Nat) (bands : List FrequencyBand) (start : Nat) : Segment → Nat
  | .fixed ticks => start + ticks
  | .sensitive work => start + sensitiveTicks background bands start work

def orderedFinish (background : Nat) (bands : List FrequencyBand) (start : Nat) (segments : List Segment) :=
  segments.foldl (advanceSegment background bands) start

theorem ordered_program_composition (background start : Nat) (bands : List FrequencyBand)
    (before after : List Segment) :
    orderedFinish background bands start (before ++ after) =
    orderedFinish background bands (orderedFinish background bands start before) after :=
  List.foldl_append ..

theorem crossing_frequency_breakpoint (background start work : Nat) (band : FrequencyBand)
    (rest : List FrequencyBand) (inside : start < band.ticks)
    (crosses : (band.ticks - start) * (band.rateMinusOne + 1) < work) :
    advanceSegment background (band :: rest) start (.sensitive work) =
    band.ticks + sensitiveTicks background rest 0 (work - (band.ticks-start)*(band.rateMinusOne+1)) := by
  simp [advanceSegment, sensitiveTicks, Nat.not_le_of_lt inside, Nat.not_le_of_lt crosses]
  omega

theorem fixed_sensitive_order_changes_finish {ticks : Nat} (pos : 0 < ticks) :
    orderedFinish 1 [⟨ticks, 0⟩] 0 [.fixed ticks, .sensitive (2*ticks)] = 2*ticks ∧
    orderedFinish 1 [⟨ticks, 0⟩] 0 [.sensitive (2*ticks), .fixed ticks] > 2*ticks := by
  have crosses : ¬ (2*ticks ≤ ticks) := by omega
  simp [orderedFinish, advanceSegment, sensitiveTicks, ceilDiv, pos, crosses, Nat.ne_of_gt pos]
  omega

/-- An order-blind estimator allocates a fraction of the nominal ticks to sensitive
work, integrates that work at release, then adds the remaining fixed ticks. The
reference rate is two work units per tick. -/
def uniformRatioFinish (bands : List FrequencyBand) (nominal numerator denominator : Nat) : Nat :=
  let sensitive := nominal * numerator / denominator
  sensitiveTicks 1 bands 0 (2*sensitive) + (nominal-sensitive)

/-- For nominal duration 4h and sensitive fraction 1/2, an initial half-speed
band covers exactly the fixed prefix. Ordered replay costs 4h, whereas applying the
uniform fraction from release gives 5h. Both durations are integral for every h. -/
theorem uniform_ratio_overstates_fixed_then_sensitive {h : Nat} (positive : 0 < h) :
    orderedFinish 1 [⟨2*h, 0⟩] 0 [.fixed (2*h), .sensitive (4*h)] = 4*h ∧
    uniformRatioFinish [⟨2*h, 0⟩] (4*h) 1 2 = 5*h ∧ 4*h < 5*h := by
  have portion : 4*h / 2 = 2*h := by omega
  have work : 2*(2*h) = 4*h := by omega
  have left : 4*h - 2*h = 2*h := by omega
  have cross : ¬ (4*h ≤ 2*h) := by omega
  have pos : 0 < 2*h := by omega
  simp [orderedFinish, advanceSegment, sensitiveTicks, uniformRatioFinish, ceilDiv,
    portion, work, left, cross, Nat.ne_of_gt pos]
  omega

/-- A topological predecessor expression. Joins take the latest prerequisite,
and shared predecessors can occur in both branches of the expression. -/
inductive CausalFrontier where
  | ready
  | finish (task : Nat) (predecessors : CausalFrontier)
  | join (left right : CausalFrontier)

def CausalFrontier.depends (task : Nat) : CausalFrontier → Prop
  | .ready => False
  | .finish i pred => i = task ∨ pred.depends task
  | .join a b => a.depends task ∨ b.depends task

def CausalFrontier.time (release duration : Nat → Nat) : CausalFrontier → Nat
  | .ready => 0
  | .finish i pred => max (release i) (pred.time release duration) + duration i
  | .join a b => max (a.time release duration) (b.time release duration)

def dagTimestamps (release duration : Nat → Nat) (task : Nat) (pred : CausalFrontier) :=
  let start := max (release task) (pred.time release duration)
  (start, start + duration task)

theorem independent_frontier_stable (pred : CausalFrontier) (changed : Nat)
    (release old new : Nat → Nat) (same : ∀ i, i ≠ changed → old i = new i)
    (independent : ¬ pred.depends changed) :
    pred.time release old = pred.time release new := by
  induction pred with
  | ready => rfl
  | finish i pred ih =>
    have h := not_or.mp independent
    simp [CausalFrontier.time, ih h.2, same i h.1]
  | join a b ha hb =>
    have h := not_or.mp independent
    simp [CausalFrontier.time, ha h.1, hb h.2]

theorem independent_dag_timestamps (pred : CausalFrontier) (task changed : Nat)
    (release old new : Nat → Nat) (same : ∀ i, i ≠ changed → old i = new i)
    (independent : ¬ (CausalFrontier.finish task pred).depends changed) :
    dagTimestamps release old task pred = dagTimestamps release new task pred := by
  have h := not_or.mp independent
  simp [dagTimestamps, independent_frontier_stable pred changed release old new same h.2, same task h.1]

inductive MatchState where
  | extra
  | missing
  | matched

inductive WaterfallBucket where
  | extra
  | missing
  | compute
  | communication
  deriving DecidableEq

def waterfallPrimaryBucket (state : MatchState) (comm : Bool) : WaterfallBucket :=
  match state with
  | .extra => .extra
  | .missing => .missing
  | .matched => if comm then .communication else .compute

theorem waterfall_unmatched_precedes_service_class (comm : Bool) :
    waterfallPrimaryBucket .extra comm = .extra ∧ waterfallPrimaryBucket .missing comm = .missing :=
  ⟨rfl, rfl⟩

/-! INV-SUPERKERNEL-FEASIBILITY. The options used in finite minima exclude
empty feasible sets. Strictness detects exactly when all fastest schedules were pruned. -/
theorem feasible_min_monotone {full kept : List Nat} {original pruned : Nat}
    (inclusion : ∀ x ∈ kept, x ∈ full)
    (hfull : full.min? = some original) (hkept : kept.min? = some pruned) :
    original ≤ pruned :=
  (List.min?_eq_some_iff'.mp hfull).2 pruned (inclusion pruned (List.min?_eq_some_iff'.mp hkept).1)

theorem feasible_min_strict_iff {full kept : List Nat} {original pruned : Nat}
    (inclusion : ∀ x ∈ kept, x ∈ full)
    (hfull : full.min? = some original) (hkept : kept.min? = some pruned) :
    original < pruned ↔ original ∉ kept := by
  have h := List.min?_eq_some_iff'.mp hkept
  have bound := feasible_min_monotone inclusion hfull hkept
  constructor
  · intro strict member
    have := h.2 original member
    omega
  · intro absent
    have diff : original ≠ pruned := fun eq => absent (eq ▸ h.1)
    omega

/-- The fallback is itself an always-available candidate. It also determines the
minimum when the list is empty. -/
theorem fold_min_lower_iff (xs : List Nat) (fallback lower : Nat) :
    lower ≤ xs.foldr min fallback ↔ lower ≤ fallback ∧ ∀ x ∈ xs, lower ≤ x := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    simp [Nat.le_min, ih, and_left_comm, and_assoc]

theorem fold_min_inclusion (xs ys : List Nat) (fallback : Nat) (included : ∀ x ∈ xs, x ∈ ys) :
    ys.foldr min fallback ≤ xs.foldr min fallback := by
  have bound := (fold_min_lower_iff ys fallback _).mp (Nat.le_refl _)
  exact (fold_min_lower_iff xs fallback _).mpr ⟨bound.1, fun x hx => bound.2 x (included x hx)⟩

theorem fold_min_extension_strict (xs ys : List Nat) (fallback : Nat)
    (improved : ∃ y ∈ ys, y < xs.foldr min fallback) :
    ys.foldr min fallback < xs.foldr min fallback := by
  obtain ⟨y, member, faster⟩ := improved
  have lower := ((fold_min_lower_iff ys fallback _).mp (Nat.le_refl _)).2 y member
  exact Nat.lt_of_le_of_lt lower faster

/-! INV-SEMANTIC-FACTORIZATION. Observable execution depends on operator semantics. -/
structure OpSemantics where
  transposeB : Bool
  gammaOffset : Int

structure AlgebraicOp (Provenance : Type) where
  semProj : OpSemantics
  prov : Provenance

def nonInterfering {Provenance Input Obs : Type}
    (evalOp : AlgebraicOp Provenance → Input → Obs) (admissible : Input → Prop) : Prop :=
  ∃ evalSemantics : OpSemantics → Input → Obs,
    ∀ op z, admissible z → evalOp op z = evalSemantics op.semProj z

theorem op_algebraic_semantics_factorizes_obs {Provenance Input Obs : Type}
    (evalOp : AlgebraicOp Provenance → Input → Obs) (admissible : Input → Prop)
    (factors : nonInterfering evalOp admissible) {a b : AlgebraicOp Provenance}
    (same : a.semProj = b.semProj) : ∀ z, admissible z → evalOp a z = evalOp b z := by
  cases factors with
  | intro evalSemantics agrees =>
    intro z valid
    rw [agrees a z valid, agrees b z valid, same]

theorem semantic_field_flip_changes_projection {Provenance : Type} (a b : AlgebraicOp Provenance)
    (changed : a.semProj.transposeB ≠ b.semProj.transposeB ∨
      a.semProj.gammaOffset ≠ b.semProj.gammaOffset) : a.semProj ≠ b.semProj := by
  intro same
  cases changed with
  | inl transpose => exact transpose (congrArg OpSemantics.transposeB same)
  | inr offset => exact offset (congrArg OpSemantics.gammaOffset same)

/-! INV-POSITIVE-LAG-CREDIT-CUT. A slot reuse waits for its former resident's
reader. A finite cut preserves all live versions, including negative entry seeds. -/
def pendingReaderAtCut (window lag : Nat) (version : Int) : Prop :=
  ∃ readerStep : Int, readerStep = version + (lag : Int) ∧ version < (window : Int) ∧
    (window : Int) ≤ readerStep

def creditReady (credit : Nat) (writerStep : Int) (readerFinished : Int → Prop) : Prop :=
  readerFinished (writerStep - (credit : Int))

theorem positive_lag_credit_and_window_cut_sound {ring lag : Nat} (positive : 1 ≤ lag)
    (fits : lag ≤ ring) (window : Nat) (i : Int) (readerFinished : Int → Prop) :
    (i - (ring : Int)) + (lag : Int) = i - ((ring - lag : Nat) : Int) ∧
    i - (ring : Int) < (i - (ring : Int)) + (lag : Int) ∧
    i - ((ring - lag : Nat) : Int) ≤ i ∧
    (creditReady (ring - lag) i readerFinished ↔ readerFinished ((i - (ring : Int)) + (lag : Int))) ∧
    (pendingReaderAtCut window lag i ↔ i < (window : Int) ∧ (window : Int) ≤ i + (lag : Int)) := by
  have retire : (i - (ring : Int)) + (lag : Int) = i - ((ring - lag : Nat) : Int) := by omega
  refine ⟨retire, by omega, by omega, ?_, ?_⟩
  · rw [creditReady, retire]
  · constructor
    · intro pending
      cases pending with
      | intro readerStep atCut =>
        exact ⟨atCut.2.1, atCut.1 ▸ atCut.2.2⟩
    · intro atCut
      exact ⟨i + (lag : Int), rfl, atCut⟩

/-- At the cut just before the step-zero reader, only negative reader steps have finished. -/
theorem naive_credit_lag_overwrites_seed :
    ¬ creditReady (1 - 1) 0 (fun step => step < 0) ∧
    creditReady 1 0 (fun step => step < 0) := by
  simp only [creditReady]
  decide

/-! INV-LEDGER-PORT-BIJECTION. Bindings are keyed by the consumer operator and
its input port, with source identity and bit offset preserved together. -/
abbrev PortBindings := Nat → Nat → Option (Nat × Nat)

structure TypedPortEdge where
  producerOp : Nat
  producerPort : Nat
  consumerOp : Nat
  consumerPort : Nat
  dtype : Nat

def PortsClosed (outputs : Nat → Nat → Option Nat) (edges : List TypedPortEdge) : Prop :=
  ∀ edge ∈ edges, outputs edge.producerOp edge.producerPort = some edge.dtype

theorem admitted_graph_port_obligations_bijective (outputs : Nat → Nat → Option Nat)
    (edges : List TypedPortEdge) (liveBindings ledgerBindings : PortBindings)
    (closed : PortsClosed outputs edges) (matched : liveBindings = ledgerBindings) :
    (∀ edge ∈ edges, outputs edge.producerOp edge.producerPort = some edge.dtype) ∧
    ∀ (op p1 p2 source1 source2 offset1 offset2 : Nat) (swapped : PortBindings),
      p1 ≠ p2 → source1 ≠ source2 →
      liveBindings op p1 = some (source1, offset1) →
      liveBindings op p2 = some (source2, offset2) →
      swapped op p1 = some (source2, offset2) →
      swapped op p2 = some (source1, offset1) → swapped ≠ ledgerBindings := by
  constructor
  · exact closed
  · intro op p1 p2 source1 source2 offset1 offset2 swapped _ distinct first _ moved _ same
    have unchanged : swapped op p1 = liveBindings op p1 :=
      congrArg (fun bindings : PortBindings => bindings op p1) (same.trans matched.symm)
    rw [moved, first] at unchanged
    exact distinct (congrArg Prod.fst (Option.some.inj unchanged.symm))

/-! INV-AFFINE-BIT-LEGALIZATION. Density characterizes which views may use
the contiguous ABI directly, subject to containment in authorized bits. -/
def denseBits (extent strideBits elemBits : Nat) : Prop := extent ≤ 1 ∨ strideBits = elemBits

theorem affine_bit_view_legalization_sound (extent strideBits elemBits baseBits authStart authEnd : Nat)
    (dense : denseBits extent strideBits elemBits) :
    (∀ bit, (∃ k, k < extent ∧ ∃ j, j < elemBits ∧ bit = baseBits + k * strideBits + j) ↔
      baseBits ≤ bit ∧ bit < baseBits + extent * elemBits) ∧
    (authStart ≤ baseBits → baseBits + extent * elemBits ≤ authEnd →
      ∀ k, k < extent → authStart ≤ baseBits + k * strideBits ∧
        baseBits + k * strideBits + elemBits ≤ authEnd) := by
  have strideAt : ∀ k, k < extent → k * strideBits = k * elemBits := by
    intro k valid
    cases dense with
    | inl singleton =>
      have zero : k = 0 := by omega
      simp [zero]
    | inr sameStride => rw [sameStride]
  have endAt : ∀ k, k < extent → k * elemBits + elemBits ≤ extent * elemBits := by
    intro k valid
    have bound := Nat.mul_le_mul_right elemBits (Nat.succ_le_of_lt valid)
    rw [Nat.succ_mul] at bound
    exact bound
  constructor
  · intro bit
    constructor
    · intro covered
      cases covered with
      | intro k atIndex =>
        cases atIndex.2 with
        | intro j inElement =>
          have bound := endAt k atIndex.1
          rw [inElement.2, strideAt k atIndex.1]
          have := inElement.1
          omega
    · intro inSpan
      have positive : 0 < elemBits := by
        cases elemBits with
        | zero => simp at inSpan; omega
        | succ e => omega
      let offset := bit - baseBits
      have offsetInSpan : offset < extent * elemBits := by
        have := inSpan.1
        have := inSpan.2
        omega
      have indexValid := (Nat.div_lt_iff_lt_mul positive).2 offsetInSpan
      have split := Nat.div_add_mod offset elemBits
      rw [Nat.mul_comm] at split
      apply Exists.intro (offset / elemBits)
      refine ⟨indexValid, offset % elemBits, Nat.mod_lt _ positive, ?_⟩
      rw [strideAt _ indexValid]
      have := inSpan.1
      omega
  · intro lower upper k valid
    have bound := endAt k valid
    rw [strideAt k valid]
    omega

theorem strided_bit_view_requires_materialization {extent strideBits elemBits : Nat}
    (multiple : 2 ≤ extent) (strided : strideBits ≠ elemBits) :
    ¬ denseBits extent strideBits elemBits := by
  intro dense
  cases dense with
  | inl singleton => omega
  | inr sameStride => exact strided sameStride

/-! INV-ANCHORED-ALIGNMENT-ENTAILMENT. Certification requires a nonempty
family of admissible matchings, all of which contain the queried pair. -/
def anchorCertified (matchings : List (List (Nat × Nat))) (pair : Nat × Nat) : Prop :=
  matchings ≠ [] ∧ ∀ matching ∈ matchings, pair ∈ matching

theorem anchor_certified_iff_entailed_all_histories
    (matchings : List (List (Nat × Nat))) (pair : Nat × Nat) :
    anchorCertified matchings pair ↔ (matchings ≠ [] ∧ ∀ matching ∈ matchings, pair ∈ matching) :=
  Iff.rfl

theorem empty_histories_certify_no_anchor (pair : Nat × Nat) : ¬ anchorCertified [] pair :=
  fun certified => certified.1 rfl

theorem disagreeing_histories_uncertified {matchings : List (List (Nat × Nat))}
    {first second : List (Nat × Nat)} {pair : Nat × Nat}
    (_firstAdmissible : first ∈ matchings) (secondAdmissible : second ∈ matchings)
    (_present : pair ∈ first) (absent : pair ∉ second) : ¬ anchorCertified matchings pair :=
  fun certified => absent (certified.2 second secondAdmissible)

/-! INV-CASE-FREE-REPLAY. Plan bytes supply the complete replay input. -/
def replayIgnoringCase {PlanBytes AmbientCase Receipt : Type}
    (evalPlan : PlanBytes → Receipt) (bytes : PlanBytes) (_ambient : AmbientCase) : Receipt :=
  evalPlan bytes

theorem evaluate_physical_plan_ambient_case_free {PlanBytes AmbientCase Receipt : Type}
    (evalPlan : PlanBytes → Receipt) (bytes : PlanBytes) (first second : AmbientCase) :
    replayIgnoringCase evalPlan bytes first = replayIgnoringCase evalPlan bytes second :=
  rfl

theorem ambient_receipt_difference_refutes_case_free_replay {PlanBytes AmbientCase Receipt : Type}
    (evalWithCase : PlanBytes → AmbientCase → Receipt) (bytes : PlanBytes) (first second : AmbientCase)
    (different : evalWithCase bytes first ≠ evalWithCase bytes second) :
    ¬ ∃ evalPlan : PlanBytes → Receipt, ∀ p c, evalWithCase p c = evalPlan p := by
  intro factors
  cases factors with
  | intro evalPlan agrees => exact different ((agrees bytes first).trans (agrees bytes second).symm)

/-! INV-CANONICAL-WIRE-BIJECTION. Constructor tags preserve recursive shape
and payload, including record names, field order and canonical f64 bits. -/
inductive DomainVal where
  | vNull
  | vBool (value : Bool)
  | vInt (value : Int)
  | vF64 (bits : UInt64)
  | vSlotEmpty
  | vSlotSome (value : DomainVal)
  | vTuple (values : List DomainVal)
  | vList (values : List DomainVal)
  | vRecord (name : String) (fields : List (String × DomainVal))

inductive WireVal where
  | wNull
  | wBool (value : Bool)
  | wInt (value : Int)
  | wF64 (bits : UInt64)
  | wSlotEmpty
  | wSlotSome (value : WireVal)
  | wTuple (values : List WireVal)
  | wList (values : List WireVal)
  | wRecord (name : String) (fields : List (String × WireVal))

mutual
  def encodeWireV2 : DomainVal → WireVal
    | .vNull => .wNull
    | .vBool value => .wBool value
    | .vInt value => .wInt value
    | .vF64 bits => .wF64 bits
    | .vSlotEmpty => .wSlotEmpty
    | .vSlotSome value => .wSlotSome (encodeWireV2 value)
    | .vTuple values => .wTuple (encodeWireList values)
    | .vList values => .wList (encodeWireList values)
    | .vRecord name fields => .wRecord name (encodeWireFields fields)
  termination_by structural value => value

  def encodeWireList : List DomainVal → List WireVal
    | [] => []
    | head :: tail => encodeWireV2 head :: encodeWireList tail
  termination_by structural values => values

  def encodeWireFields : List (String × DomainVal) → List (String × WireVal)
    | [] => []
    | head :: tail => encodeWireField head :: encodeWireFields tail
  termination_by structural fields => fields

  def encodeWireField : String × DomainVal → String × WireVal
    | (name, value) => (name, encodeWireV2 value)
  termination_by structural field => field
end

theorem canonical_wire_v2_injective : ∀ x y, encodeWireV2 x = encodeWireV2 y → x = y := by
  apply DomainVal.rec
    (motive_1 := fun x => ∀ y, encodeWireV2 x = encodeWireV2 y → x = y)
    (motive_2 := fun xs => ∀ ys, encodeWireList xs = encodeWireList ys → xs = ys)
    (motive_3 := fun xs => ∀ ys, encodeWireFields xs = encodeWireFields ys → xs = ys)
    (motive_4 := fun x => ∀ y, encodeWireField x = encodeWireField y → x = y)
  · intro y same
    cases y <;> simp [encodeWireV2] at same ⊢
  · intro value y same
    cases y <;> simp [encodeWireV2] at same ⊢ <;> exact same
  · intro value y same
    cases y <;> simp [encodeWireV2] at same ⊢ <;> exact same
  · intro bits y same
    cases y <;> simp [encodeWireV2] at same ⊢ <;> exact same
  · intro y same
    cases y <;> simp [encodeWireV2] at same ⊢
  · intro value ih y same
    cases y <;> simp [encodeWireV2] at same ⊢
    exact ih _ same
  · intro values ih y same
    cases y <;> simp [encodeWireV2] at same ⊢
    exact ih _ same
  · intro values ih y same
    cases y <;> simp [encodeWireV2] at same ⊢
    exact ih _ same
  · intro name fields ih y same
    cases y <;> simp [encodeWireV2] at same ⊢
    exact ⟨same.1, ih _ same.2⟩
  · intro ys same
    cases ys <;> simp [encodeWireList] at same ⊢
  · intro head tail headIH tailIH ys same
    cases ys <;> simp [encodeWireList] at same ⊢
    exact ⟨headIH _ same.1, tailIH _ same.2⟩
  · intro ys same
    cases ys <;> simp [encodeWireFields] at same ⊢
  · intro head tail headIH tailIH ys same
    cases ys <;> simp [encodeWireFields] at same ⊢
    exact ⟨headIH _ same.1, tailIH _ same.2⟩
  · intro name value ih y same
    cases y
    simp [encodeWireField] at same ⊢
    exact ⟨same.1, ih _ same.2⟩

theorem slot_empty_ne_nested_slot_wire :
    encodeWireV2 .vSlotEmpty ≠ encodeWireV2 (.vSlotSome .vSlotEmpty) := by
  simp [encodeWireV2]

/-! INV-TOTAL-STRUCTURAL-EQ. Structural equality is substitutive for any pure
observer, including an observer returning canonical bytes. -/
theorem sim_value_structural_equality_extensional {α β : Type} (f : α → β) {x y : α} :
    x = y → f x = f y := congrArg f

theorem distinct_observations_refute_structural_extensionality {α β : Type}
    (related : α → α → Prop) (observe : α → β) {x y : α}
    (equated : related x y) (different : observe x ≠ observe y) :
    ¬ (∀ a b, related a b → observe a = observe b) :=
  fun extensional => different (extensional x y equated)

/-! INV-SOUND-GLOBAL-BOUND-AND-SURFACE. Global bounds cover the whole feasible
space, and surface fields and winner decisions agree with the receipt. -/
theorem global_bound_and_surface_projection_sound {Plan Receipt Field : Type}
    (feasibleSpace : List Plan) (cost : Plan → Nat) (lGlobal : Nat)
    (coverage : ∀ p ∈ feasibleSpace, lGlobal ≤ cost p)
    (proj1 proj2 receiptField : Receipt → Field)
    (left : ∀ r, proj1 r = receiptField r) (right : ∀ r, proj2 r = receiptField r)
    (r : Receipt) (winner loser : Plan) (ordered : cost winner ≤ cost loser) :
    (∀ p ∈ feasibleSpace, lGlobal ≤ cost p) ∧ proj1 r = proj2 r ∧
    (cost winner ≠ cost loser → ¬ cost loser ≤ cost winner) := by
  refine ⟨coverage, (left r).trans (right r).symm, ?_⟩
  intro different loserWins
  exact different (Nat.le_antisymm ordered loserWins)

theorem feasible_counterexample_refutes_global_bound {Plan : Type}
    (feasibleSpace : List Plan) (cost : Plan → Nat) (lGlobal : Nat) {p : Plan}
    (feasible : p ∈ feasibleSpace) (cheaper : cost p < lGlobal) :
    ¬ (∀ q ∈ feasibleSpace, lGlobal ≤ cost q) :=
  fun coverage => (Nat.not_lt_of_ge (coverage p feasible)) cheaper

end MindIESimSpec.ClosureInvariants
