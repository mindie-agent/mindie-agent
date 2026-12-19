-- Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
-- MindIE is licensed under Mulan PSL v2.
-- You can use this software according to the terms and conditions of the Mulan PSL v2.
-- You may obtain a copy of Mulan PSL v2 at:
--          http://license.coscl.org.cn/MulanPSL2
-- THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
-- EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
-- MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
-- See the Mulan PSL v2 for more details.


import FeatureDesign.Interval

namespace FeatureDesign.Routing
open FeatureDesign.Tails FeatureDesign.Interval

/-- One rank may receive all the jobs. The smaller checked cap still covers the
    average and the hottest component's mean. -/
theorem rank_cap (r : Rank) (w h : Nat) (risk : Tails.Rat) (ok : r.check w h risk = true) :
    r.cap.upper ≤ r.jobs ∧
    mass r.cap.p.num r.cap.p.den r.jobs (hit (r.cap.upper+1)) * r.cap.risk.den ≤
      r.cap.p.den^r.jobs * r.cap.risk.num := by
  simp only [Rank.check, Bool.and_eq_true, beq_iff_eq] at ok
  have nt := ok.1.1.2
  have check := ok.1.2
  simp only [Bound.exact, Bool.and_eq_true] at check
  have valid := check.1.1
  rw [← nt]
  refine ⟨?_,checked_tail r.cap valid⟩
  simp only [Bound.check, Bool.and_eq_true, decide_eq_true_eq] at valid
  exact valid.1.1.2

structure Flow where
  hits : Nat
  reads : Nat
  dispatch : Nat
  combine : Nat
  deriving BEq

def combineFlows (xs : List (Flow × Nat)) : Flow :=
  xs.foldl (fun v (f,n) =>
    ⟨v.hits+n*f.hits,v.reads+n*f.reads,v.dispatch+n*f.dispatch,v.combine+n*f.combine⟩)
      ⟨0,0,0,0⟩

structure Route where
  experts : Nat
  fanout : Nat
  ep : Nat
  copies : Nat
  eplb : Bool
  width : Nat
  batch : Nat
  length : Nat
  chunk : Nat
  banks : Nat
  ranks : List (Nat × Rank)

def Route.parts (r : Route) : List (Nat × Nat) :=
  [(r.length/r.chunk,r.chunk),(1,r.length%r.chunk)].filter fun (n,x) => 0 < n && 0 < x

def Route.valid (r : Route) : Bool :=
  0 < r.batch && 0 < r.width && 0 < r.fanout && r.fanout ≤ r.experts &&
    0 < r.chunk && r.chunk ≤ r.length && 0 < r.banks &&
    r.parts.length == r.ranks.length &&
    (r.parts.zip r.ranks).all fun ((count,len),(n,t)) =>
      n == count && t.banks == r.banks && t.chunks == up r.length r.chunk &&
      t.ep == r.ep && t.replicas == r.copies && t.eplb == r.eplb &&
      t.jobs == up (r.batch*len) r.banks * r.fanout

def Route.flow (r : Route) (level : Nat) : Flow :=
  let slots := up (r.experts+r.copies-1) r.ep
  combineFlows (r.ranks.map fun (n,t) =>
    let hits := t.peaks.getD level 0
    let reads := if level == 0 then 1 else min hits slots
    let source := up (t.jobs/r.fanout) r.ep * r.fanout
    let peak := max source hits
    let transfer := if level == 0 || r.ep == 1 then 0 else if level == 1 then
        up (peak*(r.ep-1)) r.ep else peak
    (⟨hits,reads,transfer*r.width,transfer*r.width⟩,n))

structure Matrix where
  m : Nat
  n : Nat
  k : Nat
  copies : Nat
  reads : Nat
  tailM : Nat
  tailReads : Nat
  lane : Nat
  width : Nat

def padded (m count : Nat) (ragged : Bool) : Nat :=
  let groups := max 1 count
  let q := m/groups
  let x := m%groups
  if ragged then 16*((m+15*groups)/16) else
    16*((groups-x)*up q 16+x*up (q+1) 16)

theorem ragged_padding (rows tiles : Nat) : padded rows tiles true ≤ rows + 15*max 1 tiles := by
  simp only [padded, if_true]
  exact Nat.mul_div_le ..

theorem ragged_covers (groups : List Nat) :
    16 * (groups.map (fun x => up x 16)).sum ≤ padded groups.sum groups.length true := by
  have aux : 16 * (groups.map (fun x => up x 16)).sum ≤ groups.sum + 15*groups.length := by
    induction groups with
    | nil => simp
    | cons x xs ih =>
      simp only [List.map_cons, List.sum_cons, List.length_cons, up] at *
      omega
  simp only [padded, if_true]
  omega

def Matrix.ops (a : Matrix) (ragged : Bool) : Nat :=
  let m := padded (a.m-a.tailM) (a.reads-a.tailReads) ragged +
           (if a.tailReads == 0 then 0 else padded a.tailM a.tailReads ragged)
  2*m*(up a.n 16*16)*(up a.k a.width*a.width)*a.copies

def issued (job : Job) (ts : List Matrix) (flow : Flow) (ragged : Bool) (endCube : Nat) :
    Bool :=
  !ts.isEmpty && ts.all (fun t =>
    t.m == flow.hits && t.reads == flow.reads && t.tailM ≤ t.m && t.tailReads ≤ t.reads &&
    0 < t.width && 0 < t.copies && 15 ≤ t.lane && t.lane < endCube) &&
    ((ts.map Matrix.lane) ++ (job.work.map Prod.fst)).eraseDups.all fun k =>
      k < 15 || endCube ≤ k ||
      (job.work.lookup k).getD 0 ==
        ts.foldl (fun v t => v + if t.lane == k then t.ops ragged else 0) 0

def exchanged (job : Job) : Nat := (job.work.lookup 1).getD 0

def consistent (rs : List Route) (level : Nat) (declared : Flow) : Bool :=
  rs.all Route.valid && combineFlows (rs.map fun r => (r.flow level,1)) == declared

#print axioms rank_cap
#print axioms ragged_padding
#print axioms ragged_covers

end FeatureDesign.Routing
