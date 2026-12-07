import Std

namespace MindIESimSpec.ShardingAndLayout

def ceilDiv (size width : Nat) : Nat := (size + (width - 1)) / width

def alignUp (size tile : Nat) : Nat := ceilDiv size tile * tile

def fractalNzBytes (rows cols c0 elementBytes : Nat) : Nat :=
  alignUp rows c0 * alignUp cols 16 * elementBytes

theorem ceilDiv_monotone {small large width : Nat} (ordered : small ≤ large) :
    ceilDiv small width ≤ ceilDiv large width := by
  by_cases zero : width = 0
  · simp [ceilDiv, zero]
  · apply (Nat.le_div_iff_mul_le (Nat.pos_of_ne_zero zero)).2
    exact Nat.le_trans (by simpa [ceilDiv, Nat.mul_comm] using Nat.mul_div_le (small + (width - 1)) width)
      (Nat.add_le_add_right ordered _)

theorem ceilDiv_bounds (size width : Nat) (positive : 0 < width) :
    size ≤ alignUp size width ∧ alignUp size width < size + width := by
  have split := Nat.div_add_mod (size + (width - 1)) width
  have remainder := Nat.mod_lt (size + (width - 1)) positive
  simp only [alignUp, ceilDiv]
  rw [Nat.mul_comm]
  omega

theorem alignUp_divisible (size tile : Nat) : tile ∣ alignUp size tile :=
  ⟨ceilDiv size tile, Nat.mul_comm ..⟩

theorem fractalNz_covers_dense (rows cols c0 elementBytes : Nat) (positive : 0 < c0) :
    rows * cols * elementBytes ≤ fractalNzBytes rows cols c0 elementBytes :=
  Nat.mul_le_mul_right _ (Nat.mul_le_mul (ceilDiv_bounds rows c0 positive).1
    (ceilDiv_bounds cols 16 (by decide)).1)

theorem fractalNz_upper_bound (rows cols c0 elementBytes : Nat) (positive : 0 < c0) :
    fractalNzBytes rows cols c0 elementBytes ≤ (rows + c0 - 1) * (cols + 15) * elementBytes := by
  have rowBound := (ceilDiv_bounds rows c0 positive).2
  have colBound := (ceilDiv_bounds cols 16 (by decide)).2
  exact Nat.mul_le_mul_right _ (Nat.mul_le_mul (by omega) (by omega))

def expertSlotBytes (experts width redundant bytesPerSlot : Nat) : Nat :=
  (ceilDiv experts width + redundant) * bytesPerSlot

theorem redundant_expert_slot_growth (experts width redundant bytesPerSlot : Nat) :
    expertSlotBytes experts width redundant bytesPerSlot =
      expertSlotBytes experts width 0 bytesPerSlot + redundant * bytesPerSlot := by
  simp [expertSlotBytes, Nat.add_mul]

end MindIESimSpec.ShardingAndLayout
