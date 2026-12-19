import Std

namespace MindIESimSpec.RooflineAndMesh

structure Work where
  cube : Nat
  vector : Nat
  memory : Nat
  link : Nat

def roofline (work : Work) : Nat := max (max work.cube work.vector) (max work.memory work.link)

def criticalPath (paths : List (List Nat)) : Nat :=
  (paths.map List.sum).foldr max 0

private theorem sublist_sum_le {path nodes : List Nat} (sub : path.Sublist nodes) :
    path.sum ≤ nodes.sum := by
  induction sub with
  | slnil => exact Nat.le_refl _
  | cons value _ ih => simpa using Nat.le_trans ih (Nat.le_add_left _ value)
  | cons_cons value _ ih => simpa using Nat.add_le_add_left ih value

theorem physical_ideal_le_predicted {paths : List (List Nat)} {nodes : List Nat}
    (valid : ∀ path ∈ paths, path.Sublist nodes) (predicted : Nat)
    (serial : nodes.sum ≤ predicted) : criticalPath paths ≤ predicted := by
  induction paths with
  | nil => exact Nat.zero_le _
  | cons path rest ih =>
      exact Nat.max_le.mpr
        ⟨Nat.le_trans (sublist_sum_le (valid path (List.mem_cons_self ..))) serial,
          ih (fun other member => valid other (List.mem_cons_of_mem _ member))⟩

theorem roofline_monotone {small large : Work} (hc : small.cube ≤ large.cube)
    (hv : small.vector ≤ large.vector) (hm : small.memory ≤ large.memory)
    (hn : small.link ≤ large.link) : roofline small ≤ roofline large := by
  simp only [roofline, Nat.max_le]
  exact ⟨⟨Nat.le_trans hc (Nat.le_trans (Nat.le_max_left ..) (Nat.le_max_left ..)),
      Nat.le_trans hv (Nat.le_trans (Nat.le_max_right ..) (Nat.le_max_left ..))⟩,
    ⟨Nat.le_trans hm (Nat.le_trans (Nat.le_max_left ..) (Nat.le_max_right ..)),
      Nat.le_trans hn (Nat.le_trans (Nat.le_max_right ..) (Nat.le_max_right ..))⟩⟩

def kMeshCapacity (width perPeer : Nat) : Nat := (width - 1) * perPeer

theorem kMesh_capacity_partition {width localPeers remotePeers : Nat} (perPeer : Nat)
    (partition : width = 1 + localPeers + remotePeers) :
    kMeshCapacity width perPeer = localPeers * perPeer + remotePeers * perPeer := by
  have peers : width - 1 = localPeers + remotePeers := by omega
  simp [kMeshCapacity, peers, Nat.add_mul]

theorem kMesh_capacity_monotone {small large : Nat} (perPeer : Nat) (ordered : small ≤ large) :
    kMeshCapacity small perPeer ≤ kMeshCapacity large perPeer :=
  Nat.mul_le_mul_right _ (by omega)

end MindIESimSpec.RooflineAndMesh
