-- Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
-- MindIE is licensed under Mulan PSL v2.
-- You can use this software according to the terms and conditions of the Mulan PSL v2.
-- You may obtain a copy of Mulan PSL v2 at:
--          http://license.coscl.org.cn/MulanPSL2
-- THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
-- EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
-- MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
-- See the Mulan PSL v2 for more details.

import Std

/-! Integer masses, normalized by b^n only after comparison. -/
namespace FeatureDesign.Tails

def fall (n : Nat) : Nat → Nat
  | 0 => 1
  | m+1 => (n-m) * fall n m

theorem fall_mono {n k : Nat} (h : k ≤ n) (m : Nat) : fall k m ≤ fall n m := by
  induction m with
  | zero => exact Nat.le_refl _
  | succ m ih => exact Nat.mul_le_mul (Nat.sub_le_sub_right h m) ih

theorem fall_pos {m k : Nat} (h : m ≤ k) : 0 < fall k m := by
  induction m with
  | zero => exact Nat.zero_lt_one
  | succ m ih => exact Nat.mul_pos (Nat.sub_pos_of_lt h) (ih (by omega))

theorem fall_zero {m n : Nat} (h : n < m) : fall n m = 0 := by
  cases m with
  | zero => omega
  | succ m => rw [fall, Nat.sub_eq_zero_of_le (by omega), Nat.zero_mul]

theorem fall_shift (n m : Nat) : fall (n+1) (m+1) = (n+1)*fall n m := by
  induction m with
  | zero => simp [fall]
  | succ m ih =>
    rw [fall, Nat.succ_sub_succ_eq_sub, ih, fall]
    ac_rfl

theorem fall_step (n m : Nat) :
    fall (n+1) (m+1) = fall n (m+1) + (m+1)*fall n m := by
  rw [fall_shift, fall, ← Nat.add_mul]
  by_cases h : m ≤ n
  · rw [show n - m + (m+1) = n+1 by omega]
  · simp [fall_zero (show n < m by omega)]

def mass (a b : Nat) : Nat → (Nat → Nat) → Nat
  | 0, f => f 0
  | n+1, f => (b-a)*mass a b n f + a*mass a b n (fun k => f (k+1))

theorem mass_mono (a b n : Nat) {f g : Nat → Nat} (h : ∀ k, k ≤ n → f k ≤ g k) :
    mass a b n f ≤ mass a b n g := by
  induction n generalizing f g with
  | zero => exact h 0 (Nat.le_refl _)
  | succ n ih =>
    rw [mass, mass]
    exact Nat.add_le_add (Nat.mul_le_mul_left _ (ih fun k hk => h k (by omega)))
      (Nat.mul_le_mul_left _ (ih fun k hk => h (k+1) (by omega)))

theorem mass_add (a b n : Nat) (f g : Nat → Nat) :
    mass a b n (fun k => f k + g k) = mass a b n f + mass a b n g := by
  induction n generalizing f g with
  | zero => rfl
  | succ n ih =>
    simp only [mass, ih, Nat.mul_add]
    ac_rfl

theorem mass_scale (a b n c : Nat) (f : Nat → Nat) :
    mass a b n (fun k => c*f k) = c*mass a b n f := by
  induction n generalizing f with
  | zero => rfl
  | succ n ih =>
    simp only [mass, ih, Nat.mul_add]
    congr 1 <;> ac_rfl

theorem mass_one {a b : Nat} (h : a ≤ b) (n : Nat) :
    mass a b n (fun _ => 1) = b^n := by
  induction n with
  | zero => rfl
  | succ n ih => rw [mass, ih, ← Nat.add_mul, Nat.sub_add_cancel h, Nat.pow_succ, Nat.mul_comm]

def moment (a b n m : Nat) := mass a b n (fun k => fall k m)

theorem moment_step {a b : Nat} (h : a ≤ b) (n m : Nat) :
    moment a b (n+1) (m+1) = b*moment a b n (m+1) + a*((m+1)*moment a b n m) := by
  unfold moment
  rw [mass]
  simp only [fall_step, mass_add, mass_scale]
  rw [Nat.mul_add a, ← Nat.add_assoc, ← Nat.add_mul, Nat.sub_add_cancel h]

theorem binomial_moment {a b : Nat} (h : a ≤ b) (n m : Nat) :
    moment a b n m * b^m = b^n * fall n m * a^m := by
  induction n generalizing m with
  | zero =>
    cases m with
    | zero => simp [moment, mass, fall]
    | succ m => simp [moment, mass, fall]
  | succ n ih =>
    cases m with
    | zero => simp [moment, fall, mass_one h]
    | succ m =>
      rw [moment_step h, Nat.add_mul, Nat.mul_assoc b, ih,
          show a*((m+1)*moment a b n m)*b^(m+1) =
            (m+1)*a*b*(moment a b n m*b^m) from by rw [Nat.pow_succ]; ac_rfl,
          ih, fall_step, Nat.mul_add (b^(n+1)), Nat.add_mul _ _ (a^(m+1)),
          Nat.pow_succ b, Nat.pow_succ a]
      congr 1 <;> ac_rfl

def hit (k n : Nat) := if k ≤ n then 1 else 0

theorem tail_moment (a b n k m : Nat) :
    fall k m * mass a b n (hit k) ≤ moment a b n m := by
  rw [← mass_scale]
  apply mass_mono
  intro v _
  by_cases hk : k ≤ v
  · simp [hit, hk, fall_mono hk]
  · simp [hit, hk]

theorem binomial_tail {a b n k m x y : Nat} (p : a ≤ b) (pos : 0 < b) (order : m ≤ k)
    (test : fall n m * a^m * y ≤ fall k m * b^m * x) :
    mass a b n (hit k) * y ≤ b^n * x := by
  refine Nat.le_of_mul_le_mul_left ?_ (Nat.mul_pos (fall_pos order) (Nat.pow_pos (n:=m) pos))
  calc
    _ = (fall k m * mass a b n (hit k))*b^m*y := by ac_rfl
    _ ≤ moment a b n m*b^m*y := Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ (tail_moment ..))
    _ = b^n * (fall n m * a^m * y) := by rw [binomial_moment p]; ac_rfl
    _ ≤ b^n * (fall k m * b^m * x) := Nat.mul_le_mul_left _ test
    _ = _ := by ac_rfl

theorem tail_cap (a b n : Nat) : mass a b n (hit (n+1)) = 0 := by
  have h := mass_mono a b n (f := hit (n+1)) (g := fun _ => 0*1)
    (by intro k hk; simp [hit, show ¬ n+1 ≤ k by omega])
  rw [mass_scale, Nat.zero_mul] at h
  exact Nat.eq_zero_of_le_zero h

structure Rat where
  num : Nat
  den : Nat
  deriving BEq

def Rat.same (p q : Rat) : Bool :=
  0 < p.den && 0 < q.den && p.num*q.den == q.num*p.den

structure Bound where
  n : Nat
  p : Rat
  risk : Rat
  upper : Nat
  order : Nat

def Bound.check (t : Bound) : Bool :=
  0 < t.p.den && t.p.num ≤ t.p.den && 0 < t.risk.num && t.risk.num < t.risk.den &&
  t.upper ≤ t.n && t.n*t.p.num ≤ t.upper*t.p.den &&
  (if t.upper == t.n then t.order == 0 else
    0 < t.order && t.order ≤ t.upper+1 &&
    fall t.n t.order * t.p.num^t.order * t.risk.den ≤
      fall (t.upper+1) t.order * t.p.den^t.order * t.risk.num)

theorem checked_tail (t : Bound) (ok : t.check = true) :
    mass t.p.num t.p.den t.n (hit (t.upper+1)) * t.risk.den ≤ t.p.den^t.n * t.risk.num := by
  by_cases eq : t.upper = t.n
  · rw [eq, tail_cap, Nat.zero_mul]; exact Nat.zero_le _
  · simp [Bound.check, eq] at ok
    exact binomial_tail ok.1.1.1.1.1.2 ok.1.1.1.1.1.1 ok.2.1.2 ok.2.2

/-- Independent Bernoulli trials need not have the same chance of hitting a given
    rank. Each numerator is bounded by the hottest component on a common scale. -/
def draws (b : Nat) : List Nat → (Nat → Nat) → Nat
  | [], f => f 0
  | x::xs, f => (b-x)*draws b xs f + x*draws b xs (fun k => f (k+1))

theorem shift_weight {x a b u v : Nat} (small : x ≤ a) (ok : a ≤ b) (step : u ≤ v) :
    (b-x)*u + x*v ≤ (b-a)*u + a*v := by
  rw [show b-x = b-a+(a-x) by omega, Nat.add_mul, Nat.add_assoc]
  have h := Nat.mul_le_mul_left (a-x) step
  exact Nat.add_le_add_left
    (calc
      (a-x)*u+x*v ≤ (a-x)*v+x*v := Nat.add_le_add_right h _
      _ = a*v := by rw [← Nat.add_mul,Nat.sub_add_cancel small]) _

theorem draws_le {a b : Nat} (ok : a ≤ b) (xs : List Nat)
    (cap : ∀ x ∈ xs, x ≤ a) (f : Nat → Nat) (step : ∀ k, f k ≤ f (k+1)) :
    draws b xs f ≤ mass a b xs.length f := by
  induction xs generalizing f with
  | nil => exact Nat.le_refl _
  | cons x xs ih =>
    have hx : x ≤ a := cap x (List.mem_cons_self ..)
    have bound := fun u hu => cap u (List.mem_cons_of_mem x hu)
    rw [draws,List.length_cons,mass]
    exact Nat.le_trans
      (Nat.add_le_add (Nat.mul_le_mul_left _ (ih bound f step))
        (Nat.mul_le_mul_left _ (ih bound (fun k => f (k+1)) (fun k => step (k+1)))))
      (shift_weight hx ok (mass_mono a b xs.length fun k _ => step k))

theorem independent_tail (t : Bound) (ok : t.check = true) (xs : List Nat)
    (n : xs.length = t.n) (cap : ∀ x ∈ xs, x ≤ t.p.num) :
    draws t.p.den xs (hit (t.upper+1)) * t.risk.den ≤ t.p.den^t.n * t.risk.num := by
  have h := ok
  simp only [Bound.check,Bool.and_eq_true,decide_eq_true_eq] at h
  have valid : t.p.num ≤ t.p.den := h.1.1.1.1.1.2
  have order : ∀ k, hit (t.upper+1) k ≤ hit (t.upper+1) (k+1) := by
    intro k
    unfold hit
    split <;> split <;> omega
  have smaller := draws_le valid xs cap (hit (t.upper+1)) order
  rw [n] at smaller
  exact Nat.le_trans (Nat.mul_le_mul_right _ smaller) (checked_tail t ok)

def up (a b : Nat) := (a+(b-1))/b

def orderFor (n k : Nat) (p : Rat) : Nat :=
  if n < k || p.num == p.den || k*p.den ≤ n*p.num then 0 else
  min 256 (min k (up (k*p.den-n*p.num) (p.den-p.num)))

def Bound.exact (t : Bound) : Bool :=
  t.check && t.order == orderFor t.n (t.upper+1) t.p &&
  (t.upper == 0 || !({ t with upper := t.upper-1, order := orderFor t.n t.upper t.p }).check)

def Rat.share (p r : Rat) (events : Nat) : Bool :=
  0 < events && p.same ⟨r.num,r.den*events⟩

structure Rank where
  jobs : Nat
  ep : Nat
  replicas : Nat
  eplb : Bool
  hot : Nat
  banks : Nat
  chunks : Nat
  events : Nat
  peaks : List Nat
  cap : Bound

def Rank.check (t : Rank) (waves hot : Nat) (risk : Rat) : Bool :=
  let p := t.cap.p
  let share := if t.eplb then max (1000*t.replicas) (t.hot*t.ep) else
    t.hot*t.ep + (1000-t.hot)*t.replicas
  t.hot == hot && hot ≤ 1000 && 0 < t.replicas && t.replicas ≤ t.ep &&
    t.events == waves*t.banks*t.chunks*t.ep && t.cap.risk.share risk t.events &&
    p.same ⟨share,1000*t.ep*t.replicas⟩ && t.cap.n == t.jobs && t.cap.exact &&
    t.peaks == [up t.jobs t.ep, up (t.jobs*p.num) p.den, t.cap.upper]

/-- Union of a finite collection of indicator events on the same sample space. -/
def unionWeight : List Nat → Nat
  | [] => 0
  | x::xs => max x (unionWeight xs)

theorem indicator_union (xs : List Nat) : unionWeight xs ≤ xs.sum := by
  induction xs with
  | nil => exact Nat.le_refl 0
  | cons x xs ih =>
    rw [unionWeight, List.sum_cons, Nat.max_le]
    omega

theorem union_budget (weights : List Nat) (x y total : Nat)
    (each : ∀ w ∈ weights, w * (y * weights.length) ≤ total * x) (nonzero : 0 < weights.length) :
    weights.sum * y ≤ total*x := by
  have aux : ∀ zs : List Nat, (∀ w ∈ zs, w * (y * weights.length) ≤ total*x) →
      zs.sum * (y * weights.length) ≤ zs.length * (total*x) := by
    intro zs
    induction zs with
    | nil => simp
    | cons z zs ih =>
      intro hz
      rw [List.sum_cons, Nat.add_mul, List.length_cons, Nat.succ_mul, Nat.add_comm _ (total*x)]
      exact Nat.add_le_add (hz _ (List.mem_cons_self ..))
        (ih fun w hw => hz _ (List.mem_cons_of_mem _ hw))
  refine Nat.le_of_mul_le_mul_left ?_ nonzero
  calc
    _ = weights.sum * (y * weights.length) := by ac_rfl
    _ ≤ _ := aux weights each

def geometric (a b : Nat) : Nat → Nat
  | 0 => 0
  | n+1 => a*(b^n + geometric a b n)

def expected (base drafts a b : Nat) : Rat :=
  ⟨base*b^drafts + geometric a b drafts, b^drafts⟩

structure Acceptance where
  random : Bool
  low : Nat
  high : Nat
  risk : Rat

def failed (batch count a : Nat) (risk : Rat) (xs : List Bound) : Bool :=
  xs.length == count && ((List.range count).zip xs).all (fun (i,t) =>
    let den := 1000^(i+1)
    t.n == batch && t.p.same ⟨den-a^(i+1),den⟩ && t.risk.share risk count && t.exact)

def guaranteed (base batch : Nat) (xs : List Bound) : Rat :=
  ⟨base*batch + (xs.map (fun t => batch-t.upper)).sum,batch⟩

/-- Positions are nested, so one failure count per prefix is enough.
    This implication is pointwise and does not assume independent positions. -/
theorem accepted_lower (base batch : Nat) (xs : List (Bound × Nat))
    (valid : ∀ x ∈ xs, x.2 ≤ x.1.upper) :
    (guaranteed base batch (xs.map Prod.fst)).num ≤
      base*batch + (xs.map (fun x => batch-x.2)).sum := by
  simp only [guaranteed,List.map_map]
  apply Nat.add_le_add_left
  induction xs with
  | nil => exact Nat.le_refl _
  | cons x xs ih =>
    simp only [List.map_cons,List.sum_cons,Function.comp_apply]
    exact Nat.add_le_add (Nat.sub_le_sub_left (valid x (List.mem_cons_self ..)) _)
      (ih fun v hv => valid v (List.mem_cons_of_mem _ hv))

structure Commits where
  base : Nat
  drafts : Nat
  batch : Nat
  low : Rat
  high : Rat
  opt : Rat
  mid : Rat
  cons : Rat
  failures : List Bound

def Commits.check (c : Commits) (p : Acceptance) : Bool :=
  0 < c.batch && 0 < c.base && p.low ≤ p.high && p.high ≤ 1000 &&
  (if !p.random || c.drafts == 0 then
     let point := Rat.mk (1000*c.base+c.drafts*p.low) 1000
     c.failures.isEmpty && [c.low,c.high,c.opt,c.mid,c.cons].all (fun x => x.same point)
   else
     c.low.same (expected c.base c.drafts p.low 1000) &&
     c.high.same (expected c.base c.drafts p.high 1000) &&
     c.opt.same ⟨c.base+(if p.high == 0 then 0 else c.drafts),1⟩ &&
     c.mid.same (expected c.base c.drafts (p.low+p.high) 2000) &&
     failed c.batch c.drafts p.low p.risk c.failures &&
     c.cons.same (guaranteed c.base c.batch c.failures)) &&
   c.cons.num*c.mid.den ≤ c.mid.num*c.cons.den && c.mid.num*c.opt.den ≤ c.opt.num*c.mid.den

#print axioms fall_mono
#print axioms fall_pos
#print axioms fall_zero
#print axioms fall_shift
#print axioms fall_step
#print axioms mass_mono
#print axioms mass_add
#print axioms mass_scale
#print axioms mass_one
#print axioms moment_step
#print axioms binomial_moment
#print axioms tail_moment
#print axioms binomial_tail
#print axioms tail_cap
#print axioms checked_tail
#print axioms shift_weight
#print axioms draws_le
#print axioms independent_tail
#print axioms accepted_lower
#print axioms indicator_union
#print axioms union_budget

end FeatureDesign.Tails
