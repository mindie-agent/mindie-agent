import Std

namespace MindIESimSpec.AllToAllRounds

def ringRounds (group : Nat) : Nat := group - 1

def logRounds (group : Nat) : Nat := if group ≤ 1 then 0 else (group - 1).log2 + 1

def startup (latency rounds : Nat) : Nat := latency * rounds

theorem log_rounds_cover_group (group : Nat) : group ≤ 2 ^ logRounds group := by
  unfold logRounds
  split
  · simpa
  · have covered := Nat.lt_log2_self (n := group - 1)
    omega

theorem log_rounds_minimal {group rounds : Nat} (covers : group ≤ 2 ^ rounds) :
    logRounds group ≤ rounds := by
  unfold logRounds
  split
  · exact Nat.zero_le _
  · have positive : group - 1 ≠ 0 := by omega
    exact (Nat.log2_lt positive).2 (by omega)

private theorem linear_le_pow_two (rounds : Nat) : rounds + 1 ≤ 2 ^ rounds := by
  induction rounds with
  | zero => decide
  | succ rounds ih =>
      rw [Nat.pow_succ]
      omega

theorem log_rounds_le_ring (group : Nat) : logRounds group ≤ ringRounds group := by
  apply log_rounds_minimal
  have covered := linear_le_pow_two (group - 1)
  unfold ringRounds
  omega

theorem collective_startup_lower_bound {latency group rounds : Nat}
    (covers : group ≤ 2 ^ rounds) : startup latency (logRounds group) ≤ startup latency rounds :=
  Nat.mul_le_mul_left _ (log_rounds_minimal covers)

theorem hierarchical_step_bounds (localSize peerGroups : Nat) (hl : 0 < localSize)
    (hp : 0 < peerGroups) :
    ringRounds localSize + ringRounds peerGroups ≤ ringRounds (localSize * peerGroups) := by
  cases localSize with
  | zero => omega
  | succ localSize =>
      cases peerGroups with
      | zero => omega
      | succ peerGroups =>
          simp only [ringRounds, Nat.succ_mul, Nat.mul_succ]
          omega

end MindIESimSpec.AllToAllRounds
