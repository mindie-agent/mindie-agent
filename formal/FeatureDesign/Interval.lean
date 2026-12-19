-- Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
-- MindIE is licensed under Mulan PSL v2.
-- You can use this software according to the terms and conditions of the Mulan PSL v2.
-- You may obtain a copy of Mulan PSL v2 at:
--          http://license.coscl.org.cn/MulanPSL2
-- THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
-- EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
-- MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
-- See the Mulan PSL v2 for more details.

import FeatureDesign.Tails

namespace FeatureDesign.Interval
open FeatureDesign.Tails

def ns (work rate : Nat) : Nat := up (work*1000000000) rate

theorem ns_le {n r t : Nat} (hr : 0 < r) :
    ns n r ≤ t ↔ n*1000000000 ≤ t*r := by
  unfold ns up
  rw [← Nat.lt_succ_iff, Nat.div_lt_iff_lt_mul hr, Nat.succ_mul]
  omega

theorem charge_mono {w v r s : Nat} (work : w ≤ v) (rate : s ≤ r) (pos : 0 < s) :
    ns w r ≤ ns v s := by
  have upper := (ns_le (n:=v) (t:=ns v s) pos).mp (Nat.le_refl _)
  exact (ns_le (Nat.lt_of_lt_of_le pos rate)).mpr
    (Nat.le_trans (Nat.mul_le_mul_right _ work) (Nat.le_trans upper (Nat.mul_le_mul_left _ rate)))

structure Port where
  work : Nat
  rate : Nat
  rounds : Nat
  latency : Nat

def Port.time (p : Port) := ns p.work p.rate + p.rounds * p.latency

structure Slower (a b : Port) : Prop where
  work : a.work ≤ b.work
  pos : 0 < b.rate
  rate : b.rate ≤ a.rate
  rounds : a.rounds ≤ b.rounds
  latency : a.latency ≤ b.latency

theorem port_mono {a b : Port} (h : Slower a b) : a.time ≤ b.time :=
  Nat.add_le_add (charge_mono h.work h.rate h.pos) (Nat.mul_le_mul h.rounds h.latency)

/-- A shared-port lower bound on a parallel join is itself a cost expression.
    It may be a maximum over several charges, including a shared Cube. -/
inductive Schedule where
  | leaf (key : Nat)
  | serial (a b : Schedule)
  | branch (a b shared : Schedule)

def Schedule.time (p : Nat → Port) : Schedule → Nat
  | .leaf k => (p k).time
  | .serial a b => a.time p + b.time p
  | .branch a b shared => max (max (a.time p) (b.time p)) (shared.time p)

theorem schedule_mono (s : Schedule) {p q : Nat → Port} (h : ∀ i, Slower (p i) (q i)) :
    s.time p ≤ s.time q := by
  induction s with
  | leaf i => exact port_mono (h i)
  | serial a b ha hb => exact Nat.add_le_add ha hb
  | branch a b c ha hb hc => simp only [Schedule.time]; omega

theorem interval_envelope (s : Schedule) (opt p50 cons : Nat → Port)
    (lo : ∀ i, Slower (opt i) (p50 i)) (hi : ∀ i, Slower (p50 i) (cons i)) :
    s.time opt ≤ s.time p50 ∧ s.time p50 ≤ s.time cons :=
  ⟨schedule_mono s lo, schedule_mono s hi⟩

structure Triple where
  opt : Nat
  mid : Nat
  cons : Nat
  deriving BEq

def Triple.ok (x : Triple) : Bool := x.opt ≤ x.mid && x.mid ≤ x.cons

def Triple.get (x : Triple) (i : Nat) := if i == 0 then x.opt else if i == 1 then x.mid else x.cons

structure Band where
  rates : Triple
  measured : Bool
  deriving BEq

def Band.check (b : Band) (i : Nat) : Bool :=
  let x := b.rates
  let delay := 12 ≤ i && i < 15
  (if delay then x.ok else 0 < x.cons && x.cons ≤ x.mid && x.mid ≤ x.opt) &&
    (b.measured || (x.opt == x.mid && x.mid == x.cons))

def quantized (x : Tails.Rat) (scale : Nat) (latency : Bool) : Nat :=
  if latency then up x.num x.den else x.num*scale/x.den

def calibrated (band : Band) (index scale hard : Nat) (mid tail : Tails.Rat) (sealed : Bool) : Bool :=
  let latency := 12 ≤ index && index < 15
  band.check index && band.measured == sealed && band.rates.opt == hard &&
    (if sealed then 0 < mid.den && 0 < tail.den &&
      band.rates.mid == quantized mid scale latency &&
      band.rates.cons == quantized tail scale latency
     else true)

abbrev Work := List (Nat × Nat)
abbrev Rates := List Nat

def clock (table : List Band) (level : Nat) : Rates := table.map (fun x => x.rates.get level)

structure Ports where
  bandwidth : Nat
  network : Nat
  extra : Nat
  cube : Tails.Rat

def accumulate (rates : Rates) (join : Bool) (x : Ports) (unit : Nat × Nat) : Ports :=
  let k := unit.1
  let w := unit.2
  let r := rates.getD k 0
  if k == 1 then {x with network := x.network + ns w r}
  else if k == 12 then {x with network := x.network + w*r}
  else if k == 13 || k == 14 then
    if join then x else {x with extra := x.extra + w*r}
  else if 15 ≤ k && k+3 < rates.length then
    {x with cube := ⟨x.cube.num*r+w*x.cube.den, x.cube.den*r⟩}
  else {x with bandwidth := max x.bandwidth (ns w r)}

def charge (r : Rates) (work : Work) (fixed : Nat) (join : Bool) : Nat :=
  let a := work.foldl (accumulate r join) ⟨fixed,0,0,⟨0,1⟩⟩
  max (max a.bandwidth a.network) (ns a.cube.num a.cube.den) + a.extra

structure Job where
  work : Work
  time : Triple

def orderedWork (limit : Nat) : Nat → Work → Bool
  | _, [] => true
  | lo, (k,n)::xs => lo ≤ k && k < limit && 0 < n && orderedWork limit (k+1) xs

/-- Encode a sparse vector in a radix strictly larger than the sum on both sides.
    No digit can carry into another port. Naturals have no overflow. -/
def encode (base : Nat) (work : Work) : Nat :=
  work.foldl (fun acc (k,w) => acc + base^k*w) 0

def total (work : Work) := work.foldl (fun acc p => acc+p.2) 0

def conserved (work : Work) (children : List (Job × Nat)) : Bool :=
  let base := 1 + total work +
    children.foldl (fun v (child,n) => v + n * total child.work) 0
  encode base work == children.foldl (fun v (child,n) => v + n * encode base child.work) 0

def serialTime (children : List (Nat × Nat)) : Nat :=
  children.foldl (fun t (x,n) => t + x*n) 0

def branchTime (cost : Nat) (children : List (Nat × Nat)) : Nat :=
  children.foldl (fun t c => max t c.1) cost

def eval (r : Rates) (kind fixed : Nat) (work : Work) (children : List (Nat × Nat)) : Nat :=
  if kind == 1 then serialTime children else
  branchTime (charge r work fixed (kind == 2)) children

def checkJob (prices : List Rates) (kind fixed : Nat) (job : Job)
    (children : List (Job × Nat)) : Bool :=
  let n := (prices.headD []).length
  orderedWork n 0 job.work && job.time.ok && kind ≤ 2 &&
  (if kind == 0 then children.isEmpty else
    fixed == 0 && children.all (fun c => 0 < c.2) && conserved job.work children) &&
  [0,1,2].all fun i =>
    let args := children.map (fun (c,k) => (c.time.get i,k))
    eval (prices.getD i []) kind fixed job.work args == job.time.get i

structure Demand where
  batch : Nat
  prompt : Nat
  generate : Bool
  ttft : Nat
  tpot : Nat
  ptps : Nat
  dtps : Nat
  simultaneous : Bool
  hbm : Nat
  host : Option Nat

def capacity (q : Demand) (hbm host : Nat) : Bool :=
  hbm ≤ q.hbm && (match q.host with | some m => decide (host ≤ m) | none => true)

def fits (q : Demand) (split : Bool) (tokens : Tails.Rat) (p d : Nat) : Bool :=
  let pt := q.prompt*q.batch
  let dt := tokens.num*q.batch
  0 < tokens.den && 0 < tokens.num && p ≤ q.ttft && p*q.ptps ≤ pt*1000000000 &&
    (if !q.generate then d == 0 else
      d*tokens.den ≤ q.tpot*tokens.num && d*q.dtps*tokens.den ≤ dt*1000000000 &&
      (split || !q.simultaneous ||
       p*q.ptps*dt+d*q.dtps*pt*tokens.den ≤ pt*dt*1000000000))

structure Point where
  pre : Job
  dec : Job
  tokens : Tails.Rat
  hbm : Nat
  host : Nat
  capacityOK : Bool
  p : Nat
  d : Nat
  tpot : Tails.Rat
  pass : Bool
  partialService : Bool

def Point.missing (x : Point) (bands : List Band) : List Nat :=
  ((x.pre.work ++ x.dec.work).map Prod.fst).filter fun i =>
    !((bands.getD i ⟨⟨0,0,0⟩,false⟩).measured)

def Point.check (q : Demand) (bands : List Band) (split : Bool) (x : Point) (i : Nat)
    (earlier : Point) : Bool :=
  max (x.pre.time.get i) (earlier.pre.time.get i) == x.p &&
  max (x.dec.time.get i) (earlier.dec.time.get i) == x.d &&
    x.tpot.same ⟨x.d*x.tokens.den,x.tokens.num⟩ &&
    capacity q x.hbm x.host == x.capacityOK &&
    x.pass == (x.capacityOK && fits q split x.tokens x.p x.d) &&
    x.partialService == (i != 0 && !(x.missing bands ++ earlier.missing bands).isEmpty)

def verdict (lo hi pending : Bool) : Nat :=
  if !lo then 0 else if pending then 1 else if !hi then 2 else 3

theorem robust_iff (a b pending : Bool) :
    verdict a b pending = 3 ↔ a = true ∧ b = true ∧ pending = false := by
  cases a <;> cases b <;> cases pending <;> decide

theorem sensitive_iff (a b pending : Bool) :
    verdict a b pending = 2 ↔ a = true ∧ b = false ∧ pending = false := by
  cases a <;> cases b <;> cases pending <;> decide

theorem excluded_iff (a b pending : Bool) :
    verdict a b pending = 0 ↔ a = false := by
  cases a <;> cases b <;> cases pending <;> decide

def checkPlan (q : Demand) (bands : List Band) (split external hull : Bool)
    (missing : List Nat) (c : Commits) (a b z : Point) (status : Nat) : Bool :=
  let active := a.missing bands ++ b.missing bands ++ z.missing bands
  let gaps := (List.range bands.length).filter active.contains
  a.check q bands split 0 a && b.check q bands split 1 b &&
  z.check q bands split 2 (if hull then b else z) &&
  a.tokens.same c.opt && b.tokens.same c.mid && z.tokens.same c.cons &&
  a.p ≤ b.p && b.p ≤ z.p && a.d ≤ b.d && b.d ≤ z.d &&
  a.tpot.num*b.tpot.den ≤ b.tpot.num*a.tpot.den &&
  b.tpot.num*z.tpot.den ≤ z.tpot.num*b.tpot.den &&
  missing == gaps && status == verdict a.pass z.pass (external || !gaps.isEmpty)

def rateTest (q : Demand) (split : Bool) (x : Point) (lane value : Nat)
    (rates : Rates) (run : Rates → Nat × Nat) : Bool :=
  let latency := 12 ≤ lane && lane < 15
  let yes := run (rates.set lane value)
  let no := run (rates.set lane (if latency then value+1 else value-1))
  x.capacityOK && fits q split x.tokens yes.1 yes.2 &&
    (if latency then !(fits q split x.tokens no.1 no.2)
     else 0 < value && (value == 1 || !(fits q split x.tokens no.1 no.2)))

def interp (a b : Rates) (p : Nat) : Rates :=
  a.zipWith (fun peak tail => (tail*(1000-p)+peak*p)/1000) b

def boundary (p : Nat) (check : Nat → Bool) : Bool :=
  p ≤ 1001 && (p == 1001 || check p) && (p == 0 || !(check (p-1)))

def recovery (q : Demand) (split : Bool) (x : Point) (p : Nat)
    (peak tail : Rates) (run : Rates → Nat × Nat) : Bool :=
  boundary p fun i =>
    let time := run (interp peak tail i)
    x.capacityOK && fits q split x.tokens time.1 time.2

def cohort (q : Demand) (split : Bool) (x : Point) (p : Nat)
    (peak tail : Rates) (run : Rates → Nat × Nat) (targets : Work) : Bool :=
  let expected := interp peak tail p
  let repaired := targets.foldl (fun rates (i,r) => rates.set i r) tail
  let test := fun rates =>
    let (a,b) := run rates
    fits q split x.tokens a b
  let ids := targets.map Prod.fst
  x.capacityOK && 0 < p && p ≤ 1000 && 1 < ids.length && ids.eraseDups == ids &&
    test repaired && targets.all (fun (i,r) =>
      expected[i]? == some r && r != tail.getD i 0 && !test (repaired.set i (tail.getD i 0)))

def acceptanceTest (q : Demand) (split : Bool) (x : Point) (base : Nat)
    (a : Acceptance) (c : Commits) (tail gain : Bool) (p : Nat) (fs : List Bound)
    (want : Bool) : Bool :=
  let tokens := if !a.random then Tails.Rat.mk (c.base*1000+c.drafts*p) 1000
      else if tail then guaranteed c.base c.batch fs else expected c.base c.drafts p 1000
  let ok := if gain then decide (x.d*tokens.den < base*tokens.num)
            else x.capacityOK && fits q split tokens x.p x.d
  (if tail && a.random then failed c.batch c.drafts p a.risk fs else fs.isEmpty) &&
    ok == want

def mtpBoundary (q : Demand) (split : Bool) (x : Point) (base : Nat)
    (a : Acceptance) (c : Commits) (tail gain : Bool) (p : Nat) (yes no : List Bound) : Bool :=
  let test := acceptanceTest q split x base a c tail gain
  0 < base && p ≤ 1001 && (p == 1001 || test p yes true) && (p == 0 || test (p-1) no false)

def checkStatus (xs : List (Nat × Nat)) (status : Nat) (sets : List (List Nat)) : Bool :=
  xs.foldl (fun r e => max r e.2) 0 == status &&
    sets == ([0,1,2,3].map fun s => (xs.filter (fun e => e.2 == s)).map Prod.fst)

#print axioms ns_le
#print axioms charge_mono
#print axioms port_mono
#print axioms schedule_mono
#print axioms interval_envelope
#print axioms robust_iff
#print axioms sensitive_iff
#print axioms excluded_iff

end FeatureDesign.Interval

/- The executable calibration vocabulary travels with the standalone interval
   certificate. Calibration.lean proves its general preservation properties. -/
namespace FeatureDesign.Calibration
open FeatureDesign.Interval FeatureDesign.Tails

def fill (b : Band) (patch : Option (Nat × Nat)) : Band :=
  if b.measured then b else match patch with
  | none => b
  | some (m,c) => ⟨⟨b.rates.opt,m,c⟩,true⟩

def filled (before now : Band) (i : Nat) (patch : Option (Nat × Nat)) : Bool :=
  before.check i && now.check i && fill before patch == now &&
  (!before.measured || patch.isNone)

abbrev Pair := Nat × Nat

structure Effect where
  reads : List (Nat × Pair)
  slowdown : Pair
  network : Pair
  startup : Pair
  inclusive : Pair
  dispatch : Pair
  deriving BEq

def amount (w : Work) (i : Nat) : Nat :=
  w.foldl (fun a (k,n) => if k == i then a+n else a) 0

def Effect.ok (e : Effect) (kind : Nat) (w : Work) : Bool :=
  e.reads.all (fun (n,a,b) => 0 < n && 0 < b && b ≤ a && a ≤ 1000) &&
  (e.reads.map Prod.fst).sum ≤ amount w 0 &&
  1000 ≤ e.slowdown.1 && e.slowdown.1 ≤ e.slowdown.2 &&
  (kind == 2 || e.slowdown == (1000,1000)) &&
  (e.network == (0,0) && e.startup == (0,0) && e.inclusive == (0,0) ||
   (0 < amount w 1 && 0 < e.network.2 && e.network.2 ≤ e.network.1 &&
    e.startup.1 ≤ e.startup.2 && e.inclusive.1 ≤ e.inclusive.2)) && e.dispatch.1 ≤ e.dispatch.2

def extraBytes (n retention : Nat) := up (n*(1000-retention)) retention

def stack (base gather branch slowdown link dispatch : Nat) : Nat :=
  max (max (max base gather) (up (branch*slowdown) 1000)) link + dispatch

def endpoint (i : Nat) (p : Pair) := if i == 1 then p.1 else p.2

def gatherFloor (r : Rates) (w : Work) (reads : List (Nat × Pair)) (i : Nat) : Nat :=
  if reads.isEmpty then 0 else
  let extra := (reads.map fun (n,t) => extraBytes n (endpoint i t)).sum
  ns (amount w 0 + extra) (r.getD 0 0) +
    (amount w 13 * r.getD 13 0 + amount w 14 * r.getD 14 0)

def linkFloor (r : Rates) (w : Work) (rate latency inclusive : Nat) : Nat :=
  if rate == 0 then 0 else
  max (ns (amount w 1) (min (r.getD 1 0) rate) + latency) inclusive

def applyEffect (i : Nat) (r : Rates) (w : Work) (base branch : Nat) (e : Effect) : Nat :=
  if i == 0 then base else
  stack base (gatherFloor r w e.reads i) branch (endpoint i e.slowdown)
    (linkFloor r w (endpoint i e.network) (endpoint i e.startup) (endpoint i e.inclusive)) (endpoint i e.dispatch)

def evalCal (r : Rates) (kind fixed : Nat) (work : Work)
    (children : List (Nat × Nat)) (e : Effect) (level : Nat) : Nat :=
  applyEffect level r work (eval r kind fixed work children) (branchTime 0 children) e

def dominates (a b : Triple) : Bool :=
  a.opt == b.opt && a.mid ≤ b.mid && a.cons ≤ b.cons && b.ok

def checkCalJob (prices : List Rates) (kind fixed : Nat) (job : Job)
    (children : List (Job × Nat)) (e expected : Effect) : Bool :=
  e == expected && e.ok kind job.work && job.time.ok &&
  [0,1,2].all fun i =>
    let args := children.map (fun (c,k) => (c.time.get i,k))
    evalCal (prices.getD i []) kind fixed job.work args e i == job.time.get i

def transition (q : Demand) (original : List Band) (split external : Bool)
    (a b z : Point) (pre dec : Job) (old now : Nat) : Bool :=
  let missing := a.missing original ++ b.missing original ++ z.missing original
  let pass := z.capacityOK && fits q split z.tokens pre.time.cons dec.time.cons
  old == verdict a.pass pass (external || !missing.isEmpty) &&
  (old == 0) == (now == 0) && (now != 1 || old == 1)

def openCount (xs : List Nat) := (xs.filter (· == 1)).length

def closure (old now : List Nat) (before after : Nat) (resolved excluded : List Nat) : Bool :=
  let ids := List.range old.length
  old.length == now.length && before == openCount old && after == openCount now &&
    resolved == ids.filter (fun i => old[i]? == some 1 && now[i]? != some 1) &&
    excluded == ids.filter (fun i => old[i]? == some 0) &&
    excluded == ids.filter (fun i => now[i]? == some 0) &&
    before == after + resolved.length

def pending (todo done : List Nat) := todo.filter (fun k => !(done.contains k))

end FeatureDesign.Calibration
