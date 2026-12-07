import Std

namespace MindIESimSpec.FourClock

structure Clocks where
  cube : Nat
  compute : Nat
  withoutComm : Nat
  all : Nat

def roofline (cube vector memory comm : Nat) : Clocks :=
  let compute := max cube vector
  let withoutComm := max compute memory
  ⟨cube, compute, withoutComm, max withoutComm comm⟩

def join (left right : Clocks) : Clocks :=
  ⟨max left.cube right.cube, max left.compute right.compute,
    max left.withoutComm right.withoutComm, max left.all right.all⟩

def advance (ready duration : Clocks) : Clocks :=
  ⟨ready.cube + duration.cube, ready.compute + duration.compute,
    ready.withoutComm + duration.withoutComm, ready.all + duration.all⟩

def Ordered (clocks : Clocks) : Prop :=
  clocks.cube ≤ clocks.compute ∧ clocks.compute ≤ clocks.withoutComm ∧
    clocks.withoutComm ≤ clocks.all

theorem roofline_ordered (cube vector memory comm : Nat) :
    Ordered (roofline cube vector memory comm) :=
  ⟨Nat.le_max_left .., Nat.le_max_left .., Nat.le_max_left ..⟩

theorem advance_ordered {ready duration : Clocks} (hr : Ordered ready)
    (hd : Ordered duration) : Ordered (advance ready duration) :=
  ⟨Nat.add_le_add hr.1 hd.1, Nat.add_le_add hr.2.1 hd.2.1, Nat.add_le_add hr.2.2 hd.2.2⟩

theorem join_ordered {left right : Clocks} (hl : Ordered left) (hr : Ordered right) :
    Ordered (join left right) := by
  have monotone {a b c d : Nat} (hac : a ≤ c) (hbd : b ≤ d) : max a b ≤ max c d :=
    Nat.max_le.mpr ⟨Nat.le_trans hac (Nat.le_max_left ..), Nat.le_trans hbd (Nat.le_max_right ..)⟩
  exact ⟨monotone hl.1 hr.1, monotone hl.2.1 hr.2.1, monotone hl.2.2 hr.2.2⟩

theorem exposed_conservation {clocks : Clocks} (ordered : Ordered clocks) :
    clocks.cube + (clocks.compute - clocks.cube) + (clocks.withoutComm - clocks.compute) +
      (clocks.all - clocks.withoutComm) = clocks.all := by
  rcases ordered with ⟨hc, hm, hn⟩
  omega

theorem hidden_clocks_absorbed {cube vector memory comm : Nat}
    (hv : vector ≤ cube) (hm : memory ≤ cube) (hn : comm ≤ cube) :
    roofline cube vector memory comm = ⟨cube, cube, cube, cube⟩ := by
  simp [roofline, Nat.max_eq_left hv, Nat.max_eq_left hm, Nat.max_eq_left hn]

theorem join_comm (left right : Clocks) : join left right = join right left := by
  simp only [join, Nat.max_comm]

theorem join_assoc (left middle right : Clocks) :
    join (join left middle) right = join left (join middle right) := by
  simp only [join, Nat.max_assoc]

end MindIESimSpec.FourClock
