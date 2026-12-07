import Std

namespace MindIESimSpec.RecoverSSM

def commitPrefix (accepted : Nat) (records : List α) : List α := records.take accepted

theorem commit_prefix_safe (accepted : Nat) (records : List α) :
    commitPrefix accepted records ++ records.drop accepted = records :=
  List.take_append_drop _ _

theorem commit_prefix_length (accepted : Nat) (records : List α) :
    (commitPrefix accepted records).length = min accepted records.length :=
  List.length_take accepted records

def checkpointBoundary (token stride : Nat) : Nat := token / stride * stride

theorem checkpoint_boundary_monotone {before after stride : Nat} (ordered : before ≤ after) :
    checkpointBoundary before stride ≤ checkpointBoundary after stride := by
  by_cases zero : stride = 0
  · simp [checkpointBoundary, zero]
  · apply Nat.mul_le_mul_right
    exact (Nat.le_div_iff_mul_le (Nat.pos_of_ne_zero zero)).2
      (Nat.le_trans (by simpa [Nat.mul_comm] using Nat.mul_div_le before stride) ordered)

theorem checkpoint_replay_savings (token stride : Nat) (positive : 0 < stride) :
    token - checkpointBoundary token stride = token % stride ∧
      token - checkpointBoundary token stride < stride := by
  have split := Nat.mod_add_div token stride
  have remainder := Nat.mod_lt token positive
  simp only [checkpointBoundary, Nat.mul_comm (token / stride) stride]
  omega

theorem replay_storage_savings {tokens stateBytes recordBytes : Nat}
    (saving : tokens * recordBytes < (tokens - 1) * stateBytes) :
    stateBytes + tokens * recordBytes < tokens * stateBytes := by
  have positive : tokens ≠ 0 := by
    intro zero
    simp [zero] at saving
  have split : tokens - 1 + 1 = tokens := by omega
  have expanded := congrArg (fun slots => slots * stateBytes) split
  simp only [Nat.add_mul, Nat.one_mul] at expanded
  omega

end MindIESimSpec.RecoverSSM
