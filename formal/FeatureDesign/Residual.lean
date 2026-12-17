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

namespace FeatureDesign.Residual
open FeatureDesign.Interval

structure Event where
  start : Nat
  stop : Nat
  left : Nat
  right : Nat
  duration : Nat
  exposed : Nat
  gap : Nat
  clipped : Bool
  category : Nat

def eventOK (lo hi cursor previous : Nat) (e : Event) : Bool :=
  previous ≤ e.start && e.start == max lo e.left && e.stop == min hi e.right &&
    e.start < e.stop && e.duration == e.stop-e.start &&
    e.exposed == e.stop-max e.start cursor && e.gap == e.start-cursor &&
    e.clipped == (e.start != e.left || e.stop != e.right)

def timeline (lo hi : Nat) : Nat → Nat → List Event → Bool
  | _, _, [] => true
  | cursor, previous, e::xs => eventOK lo hi cursor previous e &&
    timeline lo hi (max cursor e.stop) e.start xs

theorem advance_cursor (a b cursor : Nat) (ok : a ≤ b) :
    max cursor b = cursor + (a-cursor) + (b-max a cursor) := by omega

structure Price where
  ns : Triple
  missing : Bool
  deriving BEq

abbrev Slice := List (Job × Nat)

def sliceCost (xs : Slice) (i : Nat) :=
  serialTime (xs.map (fun (job,n) => (job.time.get i,n)))

def absent (bands : List Band) (xs : Slice) : Bool :=
  xs.any fun (job,_) => job.work.any fun (i,_) => !((bands.getD i ⟨⟨0,0,0⟩,false⟩).measured)

def missingLanes (bands : List Band) (a b c : Slice) : List Nat :=
  let active := (a ++ b ++ c).flatMap fun (j,_) => j.work.map Prod.fst
  (List.range bands.length).filter fun k =>
    active.contains k && !((bands.getD k ⟨⟨0,0,0⟩,false⟩).measured)

def quote (bands : List Band) (a b c : Slice) (hull : Bool) : Price :=
  let tail := if hull then max (sliceCost b 2) (sliceCost c 2) else sliceCost c 2
  ⟨⟨sliceCost a 0,sliceCost b 1,tail⟩,absent bands a || absent bands b || absent bands c⟩

def priceOK (q : Price) (obs : Nat) (lo : Nat) (mid hi : Option Nat)
    (delta : List (Option Int)) : Bool :=
  let y := if q.missing then none else some q.ns.mid
  let z := if q.missing then none else some q.ns.cons
  q.ns.ok && lo == q.ns.opt && mid == y && hi == z &&
    delta == [some lo,y,z].map (fun x => x.map (fun t => Int.ofNat obs - Int.ofNat t))

structure Amount where
  activity : Nat
  busy : Nat
  fusion : Nat
  slow : Nat
  deficit : Nat
  remaining : Nat
  alert : Bool
  deriving BEq

def plus (a b : Amount) : Amount :=
  ⟨a.activity+b.activity,a.busy+b.busy,a.fusion+b.fusion,a.slow+b.slow,
    a.deficit+b.deficit,a.remaining+b.remaining,a.alert || b.alert⟩

def sum (xs : List Amount) : Amount := xs.foldl plus ⟨0,0,0,0,0,0,false⟩

def addPrice (a b : Price) : Price :=
  ⟨⟨a.ns.opt+b.ns.opt,a.ns.mid+b.ns.mid,a.ns.cons+b.ns.cons⟩,a.missing || b.missing⟩

def pricesOf (xs : List Price) : Price := xs.foldl addPrice ⟨⟨0,0,0⟩,false⟩

def inclusive (xs : List Event) : Nat := (xs.map Event.duration).sum
def exclusive (xs : List Event) : Nat := (xs.map Event.exposed).sum

/-- 0 clipped, 1 unmapped, 2 partial, 3 below floor, 4 uncalibrated, 5 inside,
    6 fusion, 7 single-kernel excess, 8 unresolved grouping. -/
def reason (xs : List Event) (price : Price) (alignment : Nat) (fragment : Bool) : Nat :=
  let obs := inclusive xs
  if xs.any Event.clipped then 0 else
  if alignment == 3 then 1 else
  if alignment == 4 then 2 else
  if obs < price.ns.opt then 3 else
  if price.missing then 4 else
  if obs ≤ price.ns.cons then 5 else
  if fragment then 6 else
  if alignment == 0 && xs.length == 1 then 7 else 8

def attribution (xs : List Event) (p : Price) (tag : Nat) : Amount :=
  let obs := inclusive xs
  let exposed := exclusive xs
  let excess := min exposed (obs-p.ns.cons)
  let tax := if tag == 6 then excess else 0
  let slow := if tag == 7 then excess else 0
  let deficit := if tag == 3 then p.ns.opt-obs else 0
  ⟨obs,exposed,tax,slow,deficit,exposed-tax-slow,decide (0 < deficit)⟩

theorem attribution_conserves (xs : List Event) (p : Price) (tag : Nat) :
    let a := attribution xs p tag
    a.busy = a.remaining + a.fusion + a.slow := by
  by_cases a : tag = 6 <;> by_cases b : tag = 7 <;> simp [attribution, a, b] <;> omega

theorem alert_below (xs : List Event) (p : Price) (k : Nat) (frag : Bool)
    (h : reason xs p k frag = 3) : inclusive xs < p.ns.opt := by
  simp only [reason] at h
  split at h <;> try contradiction
  split at h <;> try contradiction
  split at h <;> try contradiction
  split at h
  · assumption
  · split at h <;> try contradiction
    split at h <;> try contradiction
    split at h <;> try contradiction
    split at h <;> contradiction

def chargeOK (xs : List Event) (p : Price) (category alignment tag : Nat)
    (fragment : Bool) (a : Amount) : Bool :=
  !xs.isEmpty && xs.all (fun e => e.category == category) && alignment < 5 &&
    reason xs p alignment fragment == tag && attribution xs p tag == a

def partitionOK (n : Nat) (ids : List Nat) : Bool :=
  ids.length == n && (List.range n).all ids.contains

structure Window where
  lo : Nat
  hi : Nat
  wall : Nat
  overlap : Nat
  gapTotal : Nat
  bubble : Nat
  unknown : Nat
  comparison : Nat
  excerpt : Bool
  below : Bool

def gaps (xs : List Event) : List (Nat × Nat) :=
  ((xs.tail.filter (fun x => 0 < x.gap)).map (fun x => (x.start-x.gap,x.start)))

def bubbles (w : Window) (xs : List Event) (intervals : List (Nat × Nat)) (n : Nat) : Bool :=
  intervals == (if w.excerpt then [] else gaps xs) && n == w.bubble &&
    (intervals.map fun (a,b) => b-a).sum == n

def windowOK (w : Window) (xs : List Event) (p : Price) (a : Amount) : Bool :=
  !xs.isEmpty && w.lo < w.hi && timeline w.lo w.hi w.lo w.lo xs &&
    w.wall == w.hi-w.lo && a.activity == inclusive xs && a.busy == exclusive xs &&
    w.overlap + a.busy == a.activity && w.gapTotal == (xs.tail.map Event.gap).sum &&
    w.bubble == (if w.excerpt then 0 else w.gapTotal) &&
    w.unknown+w.bubble+a.busy == w.wall &&
    w.comparison == (if w.excerpt then a.busy else w.wall) &&
    w.below == (!w.excerpt && w.comparison < p.ns.opt) &&
    a.remaining + a.fusion + a.slow + w.unknown + w.bubble == w.wall

#print axioms advance_cursor
#print axioms attribution_conserves
#print axioms alert_below

end FeatureDesign.Residual

namespace FeatureDesign.Calibration
open FeatureDesign.Interval FeatureDesign.Residual

/-- Only a fully matched observation can carry either kind of unidentified excess.
    A missing service has no empirical ceiling yet, so reserve its exposed excess
    above the physical floor. This quantity is outside the wall-time partition. -/
def unexplained (xs : List Event) (price : Price) (tag : Nat) : Nat :=
  if tag == 4 then min (exclusive xs) (inclusive xs - price.ns.opt)
  else if tag == 7 then min (exclusive xs) (inclusive xs - price.ns.cons)
  else 0

structure Delta where
  before : Nat
  after : Nat
  resolved : Nat
  deriving BEq

def contraction (xs : List Event) (a b : Price) (alignment : Nat) (fragment : Bool)
    (old now : Nat) (d : Delta) : Bool :=
  dominates a.ns b.ns && (!b.missing || a.missing) &&
    reason xs a alignment fragment == old && reason xs b alignment fragment == now &&
    unexplained xs a old == d.before && unexplained xs b now == d.after &&
    d.before == d.after + d.resolved

def totalDelta (xs : List Delta) : Delta :=
  xs.foldl (fun a b => ⟨a.before+b.before,a.after+b.after,a.resolved+b.resolved⟩) ⟨0,0,0⟩

end FeatureDesign.Calibration
