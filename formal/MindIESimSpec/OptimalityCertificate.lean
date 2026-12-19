import Std

namespace MindIESimSpec.OptimalityCertificate

structure DagEdge where
  src : Nat
  dst : Nat
  wireNs : Nat

structure EventDagSpec where
  nodeQuantumNs : List Nat
  edges : List DagEdge

structure ResourceChoiceProgram where
  numResources : Nat
  globalWork : List Nat
  siteModes : List (List (List Nat))

structure FarkasCertificate where
  scaleD : Nat
  lambdaNum : List Nat
  muNum : List Int
  lowerBoundNs : Nat

structure OptimalityCertificate where
  farkas : FarkasCertificate
  pathEdges : List Nat
  sinkNodeId : Nat
  lStarNs : Nat

private def removeSources : Nat → List Nat → List DagEdge → Bool
  | 0, nodes, _ => nodes.isEmpty
  | fuel + 1, nodes, edges =>
    match nodes.find? (fun node => !edges.any (fun edge => edge.dst == node)) with
    | none => nodes.isEmpty
    | some source => removeSources fuel (nodes.filter (· != source))
        (edges.filter (fun edge => edge.src != source))

def checkDagAcyclic (dag : EventDagSpec) : Bool :=
  let size := dag.nodeQuantumNs.length
  size != 0 && dag.edges.all (fun edge => edge.src < size && edge.dst < size) &&
    removeSources size (List.range size) dag.edges

private def evalPathReversed (dag : EventDagSpec) : List Nat → Nat → List Nat → Option Nat
  | [], head, _ => dag.nodeQuantumNs[head]?
  | index :: rest, head, seen => do
      let quantum ← dag.nodeQuantumNs[head]?
      let edge ← dag.edges[index]?
      if edge.dst == head && !seen.contains edge.src then
        let previous ← evalPathReversed dag rest edge.src (edge.src :: seen)
        return previous + edge.wireNs + quantum
      else none

def evalCheckedPath (dag : EventDagSpec) (path : List Nat) (sink : Nat) : Option Nat :=
  evalPathReversed dag path.reverse sink [sink]

private def dot : List Nat → List Nat → Nat
  | weight :: weights, demand :: work => weight * demand + dot weights work
  | _, _ => 0

private def checkModes (weights : List Nat) (width : Nat) :
    List Int → List (List (List Nat)) → Bool
  | [], [] => true
  | mu :: rest, modes :: sites => !modes.isEmpty &&
      modes.all (fun work => work.length == width && decide (mu ≤ (dot weights work : Int))) &&
      checkModes weights width rest sites
  | _, _ => false

def checkFarkasDual (prog : ResourceChoiceProgram) (cert : FarkasCertificate) : Bool :=
  cert.scaleD > 0 && prog.globalWork.length == prog.numResources &&
    cert.lambdaNum.length == prog.numResources && cert.lambdaNum.sum ≤ cert.scaleD &&
    checkModes cert.lambdaNum prog.numResources cert.muNum prog.siteModes &&
    decide ((cert.lowerBoundNs * cert.scaleD : Nat) ≤
      (dot cert.lambdaNum prog.globalWork : Int) + cert.muNum.sum)

def checkOptimalityCertificate (prog : ResourceChoiceProgram) (dag : EventDagSpec)
    (cert : OptimalityCertificate) : Bool :=
  checkDagAcyclic dag && checkFarkasDual prog cert.farkas &&
    match evalCheckedPath dag cert.pathEdges cert.sinkNodeId with
    | none => false
    | some pathNs => cert.lStarNs == max cert.farkas.lowerBoundNs pathNs

private def addWork : List Nat → List Nat → List Nat
  | [], work | work, [] => work
  | left :: ls, right :: rs => (left + right) :: addWork ls rs

private def scaleWork (units : Nat) (work : List Nat) : List Nat := work.map (units * ·)

private theorem dot_add (weights left right : List Nat) :
    dot weights (addWork left right) = dot weights left + dot weights right := by
  induction weights generalizing left right with
  | nil => rfl
  | cons weight rest ih =>
      cases left <;> cases right <;>
        simp [addWork, dot, Nat.mul_add, ih, Nat.add_assoc, Nat.add_comm, Nat.add_left_comm]

private theorem dot_scale (weights work : List Nat) (units : Nat) :
    dot weights (scaleWork units work) = units * dot weights work := by
  induction weights generalizing work with
  | nil => simp [dot]
  | cons weight rest ih =>
      simp only [scaleWork] at ih
      cases work <;> simp [scaleWork, dot, ih, Nat.mul_add, Nat.mul_assoc,
        Nat.mul_comm, Nat.mul_left_comm]

private theorem dot_le_capacity (weights work : List Nat) (capacity : Nat)
    (fits : ∀ demand ∈ work, demand ≤ capacity) : dot weights work ≤ weights.sum * capacity := by
  induction weights generalizing work with
  | nil => exact Nat.zero_le _
  | cons weight rest ih =>
      cases work with
      | nil => exact Nat.zero_le _
      | cons demand demands =>
          simpa [dot, Nat.add_mul] using Nat.add_le_add
            (Nat.mul_le_mul_left weight (fits demand (List.mem_cons_self ..)))
            (ih demands (fun other member => fits other (List.mem_cons_of_mem _ member)))

abbrev SiteMix := List (Nat × List Nat)

def mixWork (mix : SiteMix) : List Nat :=
  mix.foldr (fun (units, work) remaining => addWork (scaleWork units work) remaining) []

def scheduleWork (prog : ResourceChoiceProgram) (units : Nat) (mixes : List SiteMix) : List Nat :=
  mixes.foldr (fun mix remaining => addWork (mixWork mix) remaining) (scaleWork units prog.globalWork)

inductive FeasibleMixes (units : Nat) : List SiteMix → List (List (List Nat)) → Prop where
  | nil : FeasibleMixes units [] []
  | cons {mix rest modes sites} :
      (mix.map Prod.fst).sum = units → (∀ term ∈ mix, term.2 ∈ modes) →
      FeasibleMixes units rest sites → FeasibleMixes units (mix :: rest) (modes :: sites)

def FeasibleSchedule (prog : ResourceChoiceProgram) (units wallNs : Nat) (mixes : List SiteMix) : Prop :=
  0 < units ∧ FeasibleMixes units mixes prog.siteModes ∧
    ∀ demand ∈ scheduleWork prog units mixes, demand ≤ units * wallNs

private theorem mix_lower_bound (weights : List Nat) (mu : Int) (mix : SiteMix)
    (modeBound : ∀ term ∈ mix, mu ≤ (dot weights term.2 : Int)) :
    ((mix.map Prod.fst).sum : Int) * mu ≤ (dot weights (mixWork mix) : Int) := by
  induction mix with
  | nil => simp [mixWork, dot]
  | cons term rest ih =>
      have first := Int.mul_le_mul_of_nonneg_left (modeBound term (List.mem_cons_self ..))
        (Int.natCast_nonneg term.1)
      have others := ih (fun other member => modeBound other (List.mem_cons_of_mem _ member))
      simpa only [mixWork, List.foldr_cons, dot_add, dot_scale, List.map_cons, List.sum_cons,
        Int.natCast_add, Int.natCast_mul, Int.add_mul] using Int.add_le_add first others

private theorem schedule_lower_bound (prog : ResourceChoiceProgram) (weights : List Nat)
    {units : Nat} {mixes : List SiteMix} {sites : List (List (List Nat))}
    (feasible : FeasibleMixes units mixes sites) (mu : List Int)
    (checked : checkModes weights prog.numResources mu sites = true) :
    (units : Int) * ((dot weights prog.globalWork : Int) + mu.sum) ≤
      (dot weights (scheduleWork prog units mixes) : Int) := by
  induction feasible generalizing mu with
  | nil =>
      cases mu with
      | nil => simp [scheduleWork, dot_scale]
      | cons => simp [checkModes] at checked
  | @cons mix rest modes sites mass members tail ih =>
      cases mu with
      | nil => simp [checkModes] at checked
      | cons mu mus =>
          simp only [checkModes, Bool.and_eq_true] at checked
          have first := mix_lower_bound weights mu mix (fun term member => by
            have valid := List.all_eq_true.mp checked.1.2 term.2 (members term member)
            exact of_decide_eq_true (Bool.and_eq_true_iff.mp valid).2)
          rw [mass] at first
          have others := ih mus checked.2
          simp only [scheduleWork, List.foldr_cons, dot_add, List.sum_cons, Int.natCast_add]
          rw [← Int.add_left_comm mu, Int.mul_add]
          exact Int.add_le_add first others

theorem farkas_dual_le_any_feasible_schedule {prog : ResourceChoiceProgram} {cert : FarkasCertificate}
    {units wallNs : Nat} {mixes : List SiteMix} (checked : checkFarkasDual prog cert = true)
    (feasible : FeasibleSchedule prog units wallNs mixes) : cert.lowerBoundNs ≤ wallNs := by
  rcases feasible with ⟨positive, choices, fits⟩
  simp only [checkFarkasDual, Bool.and_eq_true, decide_eq_true_eq] at checked
  have dual := Int.mul_le_mul_of_nonneg_left checked.2 (Int.natCast_nonneg units)
  have schedule := schedule_lower_bound prog cert.lambdaNum choices cert.muNum checked.1.2
  have capacity := dot_le_capacity cert.lambdaNum (scheduleWork prog units mixes) _ fits
  have weights := Nat.mul_le_mul_right (units * wallNs) checked.1.1.2
  have bound := Int.le_trans dual (Int.le_trans schedule (Int.ofNat_le.mpr (Nat.le_trans capacity weights)))
  have scaled : units * cert.scaleD * cert.lowerBoundNs ≤ units * cert.scaleD * wallNs := by
    exact Int.ofNat_le.mp (by simpa only [Int.natCast_mul, Int.mul_assoc, Int.mul_left_comm, Int.mul_comm] using bound)
  exact Nat.le_of_mul_le_mul_left scaled (Nat.mul_pos positive checked.1.1.1.1.1)

theorem epoch_bilinear_pair_cap {bitsA bitsB countA countB capacityBits : Nat}
    (fits : bitsA * countA + bitsB * countB ≤ capacityBits) :
    4 * bitsA * bitsB * countA * countB ≤ capacityBits ^ 2 := by
  let left := bitsA * countA
  let right := bitsB * countB
  have squareBound : (left + right) ^ 2 ≤ capacityBits ^ 2 :=
    Nat.pow_le_pow_left fits 2
  have nonnegative : (0 : Int) ≤ ((left : Int) - (right : Int)) * ((left : Int) - (right : Int)) := by
    rw [← Int.natAbs_mul_self']
    exact Int.natCast_nonneg _
  have products : 4 * (left : Int) * (right : Int) ≤ ((left : Int) + (right : Int)) ^ 2 := by
    simp only [Int.pow_succ, Int.pow_zero, Int.one_mul, Int.sub_mul, Int.mul_sub,
      Int.add_mul, Int.mul_add] at nonnegative ⊢
    rw [Int.mul_comm (right : Int) (left : Int)] at nonnegative ⊢
    rw [Int.mul_assoc]
    omega
  apply Nat.le_trans _ squareBound
  have productsNat : 4 * left * right ≤ (left + right) ^ 2 := by
    exact Int.ofNat_le.mp (by simpa using products)
  simpa [left, right, Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm] using productsNat

structure EpochAccount where
  completePairs : Nat
  splitOutPairs : Nat
  epochPairCap : Nat

def accountedPairs (epoch : EpochAccount) : Nat := epoch.completePairs + epoch.splitOutPairs

private theorem sum_epoch_caps (trace : List EpochAccount)
    (valid : ∀ epoch ∈ trace, accountedPairs epoch ≤ epoch.epochPairCap) :
    (trace.map accountedPairs).sum ≤ (trace.map EpochAccount.epochPairCap).sum := by
  induction trace with
  | nil => exact Nat.le_refl _
  | cons epoch rest ih =>
      exact Nat.add_le_add (valid epoch (List.mem_cons_self ..))
        (ih (fun other member => valid other (List.mem_cons_of_mem _ member)))

theorem capacity_reload_trace_bound (trace : List EpochAccount) (totalPairs : Nat)
    (accounted : totalPairs ≤ (trace.map accountedPairs).sum)
    (valid : ∀ epoch ∈ trace, accountedPairs epoch ≤ epoch.epochPairCap) :
    totalPairs ≤ (trace.map EpochAccount.epochPairCap).sum :=
  Nat.le_trans accounted (sum_epoch_caps trace valid)

def CausalSchedule (dag : EventDagSpec) (finish : Nat → Nat) (wallNs : Nat) : Prop :=
  (∀ (node quantum : Nat), dag.nodeQuantumNs[node]? = some quantum → quantum ≤ finish node) ∧
  (∀ (index : Nat) (edge : DagEdge) (quantum : Nat), dag.edges[index]? = some edge → dag.nodeQuantumNs[edge.dst]? = some quantum →
    finish edge.src + edge.wireNs + quantum ≤ finish edge.dst) ∧
  ∀ (node quantum : Nat), dag.nodeQuantumNs[node]? = some quantum → finish node ≤ wallNs

private theorem reversed_path_bound {dag : EventDagSpec} {finish : Nat → Nat} {wallNs : Nat}
    (feasible : CausalSchedule dag finish wallNs) (path : List Nat) {head : Nat} {seen : List Nat}
    {total : Nat} (checked : evalPathReversed dag path head seen = some total) :
    total ≤ finish head ∧ ∃ quantum, dag.nodeQuantumNs[head]? = some quantum := by
  induction path generalizing head seen total with
  | nil =>
      exact ⟨feasible.1 head total checked, total, checked⟩
  | cons index rest ih =>
      cases hq : dag.nodeQuantumNs[head]? with
      | none => simp [evalPathReversed, hq] at checked
      | some quantum =>
          cases he : dag.edges[index]? with
          | none => simp [evalPathReversed, hq, he] at checked
          | some edge =>
              by_cases follows : edge.dst = head ∧ edge.src ∉ seen
              · cases hp : evalPathReversed dag rest edge.src (edge.src :: seen) with
                | none => simp [evalPathReversed, hq, he, follows.1, follows.2, hp] at checked
                | some previous =>
                    simp [evalPathReversed, hq, he, follows.1, follows.2, hp] at checked
                    have prior := (ih hp).1
                    have precedes := feasible.2.1 index edge quantum he (by simpa [follows.1] using hq)
                    rw [follows.1] at precedes
                    exact ⟨by omega, quantum, rfl⟩
              · simp [evalPathReversed, hq, he, follows] at checked

theorem max_plus_critical_path_bound {dag : EventDagSpec} {finish : Nat → Nat} {wallNs : Nat}
    (feasible : CausalSchedule dag finish wallNs) {path : List Nat} {sink pathNs : Nat}
    (checked : evalCheckedPath dag path sink = some pathNs) : pathNs ≤ wallNs := by
  obtain ⟨bound, quantum, existsQuantum⟩ := reversed_path_bound feasible path.reverse checked
  exact Nat.le_trans bound (feasible.2.2 sink quantum existsQuantum)

theorem certified_ladder_chain {prog : ResourceChoiceProgram} {dag : EventDagSpec}
    {cert : OptimalityCertificate} {units optimized baseline : Nat} {mixes : List SiteMix}
    {finish : Nat → Nat} (checked : checkOptimalityCertificate prog dag cert = true)
    (resources : FeasibleSchedule prog units optimized mixes)
    (events : CausalSchedule dag finish optimized) (improved : optimized ≤ baseline) :
    cert.lStarNs ≤ optimized ∧ optimized ≤ baseline := by
  simp only [checkOptimalityCertificate, Bool.and_eq_true] at checked
  cases path : evalCheckedPath dag cert.pathEdges cert.sinkNodeId with
  | none => simp [path] at checked
  | some pathNs =>
      have bound : cert.lStarNs = max cert.farkas.lowerBoundNs pathNs := by
        simpa [path] using checked.2
      rw [bound]
      exact ⟨Nat.max_le.mpr ⟨farkas_dual_le_any_feasible_schedule checked.1.2 resources,
        max_plus_critical_path_bound events path⟩, improved⟩

end MindIESimSpec.OptimalityCertificate
