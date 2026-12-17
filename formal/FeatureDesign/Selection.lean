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

namespace FeatureDesign.Selection
open FeatureDesign.Interval

/-- A compressed rejection fixes a prefix of the feature axes. All suffixes count. -/
structure Block where
  settings : List Nat
  depth : Nat
  count : Nat
  status : Nat

def size (axes : List (List Nat)) := axes.foldl (fun n a => n*a.length) 1

def covers (axes : List (List Nat)) (rows : List Block) : Bool :=
  let finish := rows.foldl (fun (acc : Nat × Bool) row =>
    let place := (axes.zip row.settings).foldr (fun (xs,v) (j,ok) =>
      (j/xs.length,ok && xs[j%xs.length]? == some v)) (acc.1,true)
    (acc.1+row.count,acc.2 && row.settings.length == axes.length && place.2 &&
      row.depth ≤ axes.length && row.count == size (axes.drop row.depth) &&
      acc.1 % row.count == 0 && (row.count == 1 || row.status == 0))) (0,true)
  axes.all (fun a => !a.isEmpty && a.eraseDups == a) && finish.1 == size axes && finish.2

/-- Three projections of the surviving assignments on one feature axis. -/
structure Restriction where
  forced : Option Nat
  minimum : Option Nat
  alternatives : List Nat

def least : List Nat → Nat
  | [] => 0
  | a::xs => xs.foldl min a

def restriction (all live : List Nat) (numeric : Bool) (r : Restriction) : Bool :=
  let full := all.eraseDups
  let xs := live.eraseDups
  let forced := if 1 < full.length && xs.length == 1 then xs.head? else none
  let lower := if numeric && !xs.isEmpty && least full < least xs then some (least xs) else none
  let choices := if 1 < xs.length && xs.length < full.length then xs else []
  r.forced == forced && r.minimum == lower && choices.length == r.alternatives.length &&
    choices.all r.alternatives.contains

def checkAxis (values statuses : List Nat) (numeric : Bool)
    (possible robust : Restriction) : Bool :=
  let subset := fun (k : Nat) =>
    ((values.zip statuses).filter (fun (_,s) => decide (k ≤ s))).map Prod.fst
  values.length == statuses.length && restriction values (subset 1) numeric possible &&
    restriction values (subset 3) numeric robust

def cheaper (x y : Point) : Bool :=
  let a := x.tpot.num*y.tpot.den
  let b := y.tpot.num*x.tpot.den
  x.hbm ≤ y.hbm && x.host ≤ y.host && x.p ≤ y.p && a ≤ b &&
    (x.hbm < y.hbm || x.host < y.host || x.p < y.p || a < b)

abbrev Entry := Nat × Nat × Point

def frontier (xs : List Entry) (level : Nat) : List Nat :=
  let active := xs.filter (fun (_,s,_) => decide (level ≤ s))
  (active.filter (fun (_,_,x) => !active.any (fun (_,_,y) => cheaper y x))).map Prod.fst

theorem selected_is_feasible {i level : Nat} {xs : List Entry} (h : i ∈ frontier xs level) :
    ∃ x ∈ xs, x.1 = i ∧ level ≤ x.2.1 := by
  simp only [frontier, List.mem_map, List.mem_filter, decide_eq_true_eq] at h
  obtain ⟨x,⟨⟨h1,h2⟩,_⟩,h3⟩ := h
  exact ⟨x,h1,h3,h2⟩

def screen (q : Demand) (peak : Rates) (pp reason weights state reads rounds deadline : Nat) : Bool :=
  if weights+state > pp*q.hbm then reason == 1
  else if reads*1000000000 > deadline*peak.getD 0 0 then reason == 2
  else rounds*(peak.getD 12 0) > deadline && reason == 3

#print axioms selected_is_feasible

end FeatureDesign.Selection
