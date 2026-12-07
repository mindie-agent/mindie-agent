import Std

namespace MindIESimSpec.PrefetchAndLedger

def prefetchedBytes (weight free : Nat) : Nat := min weight free

def hbmReadBytes (weight free : Nat) : Nat := weight - prefetchedBytes weight free

theorem prefetch_byte_conservation (weight free : Nat) :
    prefetchedBytes weight free + hbmReadBytes weight free = weight :=
  Nat.add_sub_of_le (Nat.min_le_left weight free)

theorem prefetch_monotone {weight before after : Nat} (increase : before ≤ after) :
    prefetchedBytes weight before ≤ prefetchedBytes weight after :=
  Nat.le_min.mpr ⟨Nat.min_le_left .., Nat.le_trans (Nat.min_le_right ..) increase⟩

structure Interval where
  start : Nat
  stop : Nat
  bytes : Nat

def liveBytes (span : Interval) (tick : Nat) : Nat :=
  if span.start ≤ tick ∧ tick < span.stop then span.bytes else 0

def ledgerBytes (ledger : List Interval) (tick : Nat) : Nat :=
  (ledger.map (fun span => liveBytes span tick)).sum

theorem half_open_non_overlap {first next : Interval} (ordered : first.stop ≤ next.start)
    (tick : Nat) : liveBytes first tick = 0 ∨ liveBytes next tick = 0 := by
  by_cases before : tick < next.start
  · right
    simp [liveBytes, Nat.not_le.mpr before]
  · left
    have ended : ¬ tick < first.stop := by omega
    simp [liveBytes, ended]

theorem ledger_monotone (first next : List Interval) (tick : Nat) :
    ledgerBytes first tick ≤ ledgerBytes (first ++ next) tick := by
  unfold ledgerBytes
  induction first with
  | nil => exact Nat.zero_le _
  | cons span rest ih => exact Nat.add_le_add_left ih (liveBytes span tick)

def storageBytes (storageShape : List Nat) (elementBytes : Nat) : Nat :=
  storageShape.foldr (· * ·) 1 * elementBytes

theorem storage_shape_bytes (rows cols rowTile colTile elementBytes : Nat) :
    storageBytes [rows, cols, rowTile, colTile] elementBytes =
      (rows * rowTile) * (cols * colTile) * elementBytes := by
  simp [storageBytes, Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm]

end MindIESimSpec.PrefetchAndLedger
