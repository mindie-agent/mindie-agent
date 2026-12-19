-- Copyright (c) 2026 MindIE Agent Contributors
-- SPDX-License-Identifier: MulanPSL-2.0
import MindIESimSpec.ClosureInvariants
import MindIESimSpec.RecoverSSM
namespace MindIESimSpec.Wave5C2
open MindIESimSpec.ClosureInvariants
open MindIESimSpec.ShardingAndLayout (ceilDiv)
set_option maxRecDepth 8192

/-! INV-STRUCT-FEATURE-COMP. Delivery, causal structure, and feature composition. -/

abbrev Delivery := Nat × Nat × Nat × Nat
def inventory {α : Type} [DecidableEq α] (x : α) (xs : List α) :=
  xs.count x
theorem delivery_bijection {a b : List Delivery} (unique : a.Nodup)
    (h : ∀ x, inventory x a = inventory x b) : a.Perm b ∧ b.Nodup := by
  have p := List.perm_iff_count.mpr h
  exact ⟨p, p.nodup_iff.mp unique⟩

abbrev Stage := Nat × Nat
def bound (x : Nat) : List Stage → Nat
  | [] => x
  | (g,e)::ss => bound (g*x+e) ss
inductive Cert : Nat → List Stage → Nat → Prop where
  | nil {x z} : z ≤ x → Cert x [] z
  | step {x y z g e ss} : y ≤ g*x+e → Cert y ss z → Cert x ((g,e)::ss) z
theorem recurrence {x ss z} (h : Cert x ss z) (u : Nat) (hu : x ≤ u) :
    z ≤ bound u ss := by
  induction h generalizing u with
  | nil hz => exact Nat.le_trans hz hu
  | step h _ ih =>
    exact ih _ (Nat.le_trans h (Nat.add_le_add_right (Nat.mul_le_mul_left _ hu) _))

inductive Path {α : Type} (R : α → α → Prop) : α → α → Prop where
  | one {u v} : R u v → Path R u v
  | snoc {u v z} : Path R u v → R v z → Path R u z
theorem path_increases {α : Type} {R : α → α → Prop} (rank : α → Nat)
    (ordered : ∀ u v, R u v → rank u < rank v) {u v} (h : Path R u v) :
    rank u < rank v := by
  induction h with
  | one h => exact ordered _ _ h
  | snoc _ e ih => exact Nat.lt_trans ih (ordered _ _ e)

abbrev LagEdge := Nat × Nat × Nat
def unroll (es : List LagEdge) (a b : Nat × Nat) :=
  ∃ l, (a.2,b.2,l) ∈ es ∧ b.1 = a.1+l
theorem unrolled_dag (es : List LagEdge) (r : Nat → Nat) (n : Nat)
    (ok : ∀ u v l, (u,v,l) ∈ es → r u < n ∧ (l=0 → r u < r v))
    (x : Nat × Nat) : ¬ Path (unroll es) x x := by
  apply fun h => Nat.lt_irrefl _ (path_increases (fun a => a.1*n+r a.2) ?_ h)
  rintro ⟨i,u⟩ ⟨j,v⟩ ⟨l,he,hj⟩
  change j=i+l at hj
  obtain ⟨hn,hz⟩ := ok u v l he
  change i*n+r u < j*n+r v
  cases l with
  | zero => simp at hj; subst j; exact Nat.add_lt_add_left (hz rfl) _
  | succ l =>
    have h := Nat.mul_le_mul_right n (show i+1 ≤ j by omega)
    rw [Nat.succ_mul] at h
    omega

structure EdgeSources where
  (dataEdges effects fifo arbitration credits : List LagEdge)

def EdgeSources.all (g : EdgeSources) :=
  [g.dataEdges, g.effects, g.fifo, g.arbitration, g.credits].flatten

theorem unroll_complete (g : EdgeSources) (a b : Nat × Nat) :
    unroll g.all a b ↔ ∃ l, b.1 = a.1+l ∧
      ∃ part ∈ [g.dataEdges,g.effects,g.fifo,g.arbitration,g.credits],
        (a.2,b.2,l) ∈ part := by simp [unroll,EdgeSources.all,List.mem_flatten,and_comm]

abbrev Byte := Fin 16 × Fin 16
def lowWrite (x : Fin 16) (b : Byte) : Byte := (x,b.2)
def highWrite (x : Fin 16) (b : Byte) : Byte := (b.1,x)
def encodeByte (b : Byte) := b.1.val + 16*b.2.val

theorem packed_serial (b : Byte) (l h : Fin 16) :
    highWrite h (lowWrite l b) = lowWrite l (highWrite h b) ∧
    encodeByte (highWrite h (lowWrite l b)) % 16 = l.val ∧
    encodeByte (highWrite h (lowWrite l b)) / 16 = h.val := by
  have := l.isLt
  simp only [highWrite,lowWrite,encodeByte]
  exact ⟨trivial,by omega,by omega⟩

theorem stale_byte_rejected :
    encodeByte (highWrite 2 (0,0)) ≠ encodeByte (highWrite 2 (lowWrite 1 (0,0))) := by decide

structure EventSpec where
  id : Nat
  predecessors : List (Nat × Nat × Nat)
def eventEdges (events : List EventSpec) : List LagEdge :=
  events.flatMap (fun e => e.predecessors.map (fun (src,_,lag) => (src,e.id,lag)))

theorem event_predecessor_iff (events : List EventSpec) (a b : Nat × Nat) :
    unroll (eventEdges events) a b ↔
    ∃ lag, ∃ e ∈ events, ∃ kind, (a.2,kind,lag) ∈ e.predecessors ∧
      e.id=b.2 ∧ b.1=a.1+lag := by
  constructor
  · rintro ⟨lag,h,time⟩
    obtain ⟨e,he,part⟩ := List.mem_flatMap.mp h
    obtain ⟨⟨src,k,l⟩,hp,eq⟩ := List.mem_map.mp part
    simp only [Prod.mk.injEq] at eq
    exact ⟨lag,e,he,k,by simpa [eq.1,eq.2.2] using hp,eq.2.1,time⟩
  · rintro ⟨l,e,he,k,hp,id,time⟩
    exact ⟨l,List.mem_flatMap.mpr ⟨e,he,List.mem_map.mpr ⟨(a.2,k,l),hp,by simp [id]⟩⟩,time⟩

theorem attainable_tick (n d t : Nat) (hd : 0<d) : ceilDiv n d ≤ t ↔ n ≤ t*d := by
  have b := MindIESimSpec.ShardingAndLayout.ceilDiv_bounds n d hd
  change n ≤ ceilDiv n d*d ∧ ceilDiv n d*d < n+d at b
  constructor
  · intro h; exact Nat.le_trans b.1 (Nat.mul_le_mul_right d h)
  · intro h
    by_cases good : ceilDiv n d ≤ t
    · exact good
    · have q := Nat.mul_le_mul_right d (show t+1 ≤ ceilDiv n d by omega)
      rw [Nat.succ_mul] at q
      omega

structure Gain where
  mulNum : Int
  (addNum denMinusOne : Nat)
def Gain.den (g : Gain) := g.denMinusOne+1
def scaled (unit : Nat) : List Gain → List Stage
  | [] => []
  | g::gs => (g.mulNum.toNat,g.addNum*unit)::scaled (unit*g.den) gs
def finalDen (u : Nat) : List Gain → Nat
  | [] => u
  | g::gs => finalDen (u*g.den) gs

structure Fraction where
  (num den : Nat)
  positive : 0 < den

inductive RationalSteps : Fraction → List Gain → Fraction → Prop where
  | nil (a) : RationalSteps a [] a
  | cons {a b c : Fraction} {g : Gain} {gs}
      (nonnegative : 0 ≤ g.mulNum)
      (localBound : b.num * g.den * a.den ≤ (g.mulNum.toNat*a.num + g.addNum*a.den)*b.den)
      (tail : RationalSteps b gs c) : RationalSteps a (g::gs) c

theorem rational_to_scaled {a c gs} (steps : RationalSteps a gs c) (u x : Nat)
    (hu : 0 < u) (hx : a.num*u ≤ x*a.den) :
    Cert x (scaled u gs) (ceilDiv (c.num*finalDen u gs) c.den) := by
  induction steps generalizing u x with
  | nil a =>
    exact .nil ((attainable_tick _ _ _ a.positive).2 hx)
  | @cons a b c g gs _ h tail ih =>
    let u' := u*g.den
    let y := ceilDiv (b.num*u') b.den
    have h1 := Nat.mul_le_mul_right u h
    have h2 := Nat.mul_le_mul_right b.den (Nat.mul_le_mul_left g.mulNum.toNat hx)
    have mid : (b.num*u')*a.den ≤ ((g.mulNum.toNat*x+g.addNum*u)*b.den)*a.den := by
      calc
        _ ≤ ((g.mulNum.toNat*a.num+g.addNum*a.den)*b.den)*u := by
          simpa [u',Nat.mul_assoc,Nat.mul_comm,Nat.mul_left_comm] using h1
        _ ≤ _ := by
          simpa [Nat.add_mul,Nat.mul_add,Nat.mul_assoc,Nat.mul_comm,Nat.mul_left_comm] using
            Nat.add_le_add_right h2 ((g.addNum*a.den)*b.den*u)
    have hy : y ≤ g.mulNum.toNat*x+g.addNum*u :=
      (attainable_tick _ _ _ b.positive).2 (Nat.le_of_mul_le_mul_left (by simpa only [Nat.mul_comm a.den] using mid) a.positive)
    exact .step hy (ih u' y (Nat.mul_pos hu (Nat.zero_lt_succ _))
      ((attainable_tick _ _ _ b.positive).1 (Nat.le_refl y)))

theorem rational_chain (u : Nat) (hu : 0 < u) {a c gs} (h : RationalSteps a gs c) :
    (∀ g ∈ gs, 0 ≤ g.mulNum) ∧ 0 < finalDen u gs ∧
    c.num*finalDen u gs ≤ bound (ceilDiv (a.num*u) a.den) (scaled u gs)*c.den := by
  refine ⟨?_,?_,?_⟩
  · induction h with
    | nil => simp
    | cons sign _ _ ih => exact List.forall_mem_cons.mpr ⟨sign,ih⟩
  · clear h
    induction gs generalizing u with
    | nil => exact hu
    | cons g gs ih => exact ih _ (Nat.mul_pos hu (Nat.zero_lt_succ _))
  · let x := ceilDiv (a.num*u) a.den
    have hc := rational_to_scaled h u x hu ((attainable_tick _ _ _ a.positive).1 (Nat.le_refl x))
    exact (attainable_tick _ _ _ c.positive).1 (recurrence hc x (Nat.le_refl _))

theorem negative_gain_rejected (a c : Fraction) :
    ¬ RationalSteps a [⟨-1,2,0⟩] c := by
  intro h
  have bad := (rational_chain 1 (by decide) h).1 ⟨-1,2,0⟩ (by simp)
  contradiction

theorem admitted_gain_conversion {a c : Fraction} {g gs} (h : RationalSteps a (g::gs) c) :
    (g.mulNum.toNat:Int)=g.mulNum := by
  exact Int.toNat_of_nonneg ((rational_chain 1 (by decide) h).1 g (by simp))

theorem negative_gain_counterexample :
    (0:Int) ≤ 1 ∧ (-1)*1+2 < (-1)*0+2 := by decide

theorem unscaled_fraction_control :
    RationalSteps ⟨1,3,by decide⟩ [⟨1,0,1⟩] ⟨1,6,by decide⟩ :=
  .cons (by decide) (by decide) (.nil _)

theorem zero_unit_rejected : ¬ (0 < (0:Nat)) := by decide

inductive Journal : (Delivery → Nat) → List ((Delivery → Nat) × (Delivery → Nat)) →
    (Delivery → Nat) → Prop where
  | nil (a) : Journal a [] a
  | next {a b c m u js} : (∀ k, a k+m k=b k+u k) →
      Journal b js c → Journal a ((m,u)::js) c
theorem journal_comp {a b js} (h : Journal a js b) (k : Delivery) :
    a k+sumList (js.map (fun j => j.1 k)) = b k+sumList (js.map (fun j => j.2 k)) := by
  induction h with
  | nil => rfl
  | next eq _ ih => have := eq k; simp only [List.map_cons,sumList]; omega

inductive Diag where
  | MutualExclusion (rule operand candidate : Nat)
  | CapabilityGap (rule operand candidate : Nat)
  deriving DecidableEq

def Diag.key : Diag → Nat × Nat × Nat × Nat
  | .MutualExclusion r o c => (0,r,o,c)
  | .CapabilityGap r o c => (1,r,o,c)

def diagLE (a b : Diag) : Bool :=
  let (s,r,o,c) := a.key
  let (t,q,p,d) := b.key
  decide (s<t ∨ s=t ∧ (r<q ∨ r=q ∧ (o<p ∨ o=p ∧ c≤d)))

structure Ctx where
  (hiSparse cp missingKernel : Bool)
structure RegEntry where
  guard : Ctx → Bool
  diag : Diag
def exclEntry : RegEntry := ⟨fun c => c.hiSparse && c.cp,.MutualExclusion 1 0 0⟩
def gapEntry : RegEntry := ⟨Ctx.missingKernel,.CapabilityGap 2 0 0⟩
def emitted (c : Ctx) (r : RegEntry) := if r.guard c then some r.diag else none
def evalRegistry (reg : List RegEntry) (ctx : Ctx) : List Diag :=
  (reg.filterMap (emitted ctx)).mergeSort diagLE

theorem diagnostic_order {a b : List RegEntry} (p : a.Perm b) (ctx : Ctx) :
    evalRegistry a ctx = evalRegistry b ctx := by
  have trans : ∀ x y z, diagLE x y → diagLE y z → diagLE x z := by
    intro x y z
    simp [diagLE]
    omega
  have total : ∀ x y, diagLE x y || diagLE y x := by
    intro x y
    simp [diagLE]
    omega
  apply List.Perm.eq_of_pairwise (le := fun x y => diagLE x y = true)
  · intro x y _ _ h k
    cases x <;> cases y <;> simp [diagLE,Diag.key] at * <;> omega
  · exact List.pairwise_mergeSort trans total _
  · exact List.pairwise_mergeSort trans total _
  · exact (List.mergeSort_perm _ _).trans ((p.filterMap _).trans (List.mergeSort_perm _ _).symm)

theorem combined_failure :
    evalRegistry [gapEntry,exclEntry] ⟨true,true,true⟩ =
      [.MutualExclusion 1 0 0,.CapabilityGap 2 0 0] ∧
    evalRegistry [exclEntry,gapEntry] ⟨true,true,true⟩ =
      [.MutualExclusion 1 0 0,.CapabilityGap 2 0 0] := by
  have pos : evalRegistry [exclEntry,gapEntry] ⟨true,true,true⟩ =
      [.MutualExclusion 1 0 0,.CapabilityGap 2 0 0] := by
    apply List.mergeSort_of_pairwise
    change List.Pairwise _ [Diag.MutualExclusion 1 0 0,Diag.CapabilityGap 2 0 0]
    simp [diagLE,Diag.key]
  exact ⟨(diagnostic_order (List.Perm.swap exclEntry gapEntry []) _).trans pos,pos⟩

/-! INV-REDUCED-HOMOMORPHISM. Reduced words, seams, and physical tile refinement. -/

structure Shape where
  (layers experts groups groupK topK pp ep : Nat)
  equalLayerPP : Bool
def shapeOK (s : Shape) :=
  0 < s.layers ∧ 0 < s.pp ∧ s.pp ≤ s.layers ∧ 0 < s.ep ∧ s.ep ≤ s.experts ∧
  s.experts % s.ep = 0 ∧ 0 < s.groups ∧ s.experts % s.groups = 0 ∧
  0 < s.groupK ∧ s.groupK ≤ s.groups ∧ 0 < s.topK ∧
  s.topK ≤ s.groupK * (s.experts / s.groups) ∧
  (s.equalLayerPP = true → s.layers % s.pp = 0)

abbrev Vertex := Nat × Nat × Nat × Nat
abbrev Seam := Vertex × Vertex
def StrictlyIncreasing (xs : List Nat) : Prop := xs.Pairwise (· < ·)
def edgesInVerts (verts : List Vertex) (es : List Seam) : Prop :=
  ∀ e ∈ es, e.1 ∈ verts ∧ e.2 ∈ verts

structure Motif where
  vertices : List Vertex
  edges : List Seam
  (input output : Vertex)
  inputLive : input ∈ vertices
  outputLive : output ∈ vertices
  localEdges : edgesInVerts vertices edges
  deriving DecidableEq

def seams : List Motif → List Seam
  | a::b::xs => (a.output,b.input)::seams (b::xs)
  | _ => []
def verts (w : List Motif) := w.flatMap Motif.vertices
def emit (w : List Motif) := (w.map Motif.vertices, w.map Motif.edges, seams w)
def selectWord {α : Type} (w : List α) (ix : List Nat) := ix.map (fun i => w[i]?)
def pairs {α : Type} : List α → List (α × α)
  | a::b::xs => (a,b)::pairs (b::xs)
  | _ => []

theorem seam_endpoints (w : List Motif) : edgesInVerts (verts w) (seams w) := by
  induction w with
  | nil => simp [edgesInVerts,seams]
  | cons a tail ih =>
    cases tail with
    | nil => simp [edgesInVerts,seams]
    | cons b bs =>
      intro e he
      rcases List.mem_cons.mp he with rfl | h
      · exact ⟨List.mem_append_left _ a.outputLive,
          List.mem_append_right _ (List.mem_append_left _ b.inputLive)⟩
      · exact ⟨List.mem_append_right _ (ih e h).1,List.mem_append_right _ (ih e h).2⟩

theorem seam_embedding (full small : List Motif) (ix : List Nat)
    (strict : StrictlyIncreasing ix) (h : selectWord full ix = small.map some) :
    StrictlyIncreasing ix ∧ edgesInVerts (verts small) (seams small) ∧
    emit ((selectWord full ix).filterMap id) = emit small := by
  refine ⟨strict,seam_endpoints small,?_⟩
  rw [h]
  clear h strict ix full
  congr 1
  induction small with
  | nil => rfl
  | cons a s ih => change a :: (List.filterMap id (s.map some)) = a :: s
                   rw [ih]

theorem duplicate_index_rejected : ¬ StrictlyIncreasing [0,0] := by simp [StrictlyIncreasing]
theorem phantom_seam_rejected :
    ¬ edgesInVerts [(0,0,0,0)] [((0,0,0,0),(0,1,0,0))] := by simp [edgesInVerts]

theorem emitted_pairs {α} (c : α → Motif) (w : List α) :
    seams (w.map c) = (pairs w).map (fun (a,b) => ((c a).output,(c b).input)) := by
  induction w with
  | nil => rfl
  | cons a xs ih =>
    cases xs with
    | nil => rfl
    | cons b bs =>
      change ((c a).output,(c b).input) :: seams ((b::bs).map c) = _ :: _
      rw [ih]

theorem compiled_seams {α} (c : α → Motif) (full w : List α) (ix : List Nat)
    (strict : StrictlyIncreasing ix) (sel : selectWord full ix = w.map some) :
    StrictlyIncreasing ix ∧ selectWord full ix = w.map some ∧
    edgesInVerts (verts (w.map c)) (seams (w.map c)) ∧
    seams (w.map c) = (pairs w).map (fun (a,b) => ((c a).output,(c b).input)) :=
  ⟨strict,sel,seam_endpoints _,emitted_pairs c w⟩

theorem seam_refinement {α} (c : α → Motif) (f s : List α) (ix : List Nat)
    (strict : StrictlyIncreasing ix) (sel : selectWord f ix = s.map some)
    (cover : ∀ e ∈ pairs s, e ∈ pairs f) :
    StrictlyIncreasing ix ∧ edgesInVerts (verts (s.map c)) (seams (s.map c)) ∧
    ∀ e ∈ seams (s.map c), e ∈ seams (f.map c) := by
  obtain ⟨hi,_,hv,hs⟩ := compiled_seams c f s ix strict sel
  refine ⟨hi,hv,?_⟩
  rw [hs,emitted_pairs]
  intro e he
  obtain ⟨p,hp,rfl⟩ := List.mem_map.mp he
  exact List.mem_map.mpr ⟨p,cover p hp,rfl⟩

structure TileBinding where
  id : Nat
  vertex : Vertex
def tileCover (vs : List Vertex) (ts : List TileBinding) :=
  (ts.map TileBinding.id).Nodup ∧ (∀ v, v ∈ vs ↔ v ∈ ts.map TileBinding.vertex) ∧
    ∀ v, vs.count v ≤ (ts.map TileBinding.vertex).count v

theorem physical_refinement (vs : List Vertex) (ts : List TileBinding) (h : tileCover vs ts) :
    ∀ v ∈ vs, ∃ t ∈ ts, t.vertex = v := fun v hv => List.mem_map.mp ((h.2.1 v).1 hv)

theorem repeated_vertex_rejected (v : Vertex) : ¬ tileCover [v,v] [⟨0,v⟩] := by
  intro h
  simpa using h.2.2 v

theorem seam_source (f s : List Motif) (ix : List Nat)
    (strict : StrictlyIncreasing ix) (selected : selectWord f ix=s.map some)
    (covered : (seams ((selectWord f ix).filterMap id)).all (seams f).contains = true) :
    ∀ edge ∈ seams s, edge ∈ seams f := by
  have h := congrArg (fun x => x.2.2) (seam_embedding f s ix strict selected).2.2
  change seams ((selectWord f ix).filterMap id) = seams s at h
  simpa [h,List.all_eq_true] using covered

def repeatWord (w : List Nat) (n : Nat) := (List.replicate n w).flatten
def atom (code : Nat) : Motif :=
  let v : Vertex := (code,0,0,0)
  ⟨[v],[],v,v,by simp,by simp,by simp [edgesInVerts]⟩
abbrev Layer := Nat × Motif
abbrev WordCase := List Layer × List Nat × List Layer
def tagged (stage : Nat) (codes : List Nat) : List Layer := codes.map (fun c => (stage,atom c))
def qPeriod := [2,2,2,3]
def qPP2 (n : Nat) := tagged 0 (repeatWord qPeriod n) ++ tagged 1 (repeatWord qPeriod n)
def ix8 := [0,1,2,3,36,37,38,39]
def ix16 := [0,1,2,3,4,5,6,7,32,33,34,35,36,37,38,39]
def wordOK : WordCase → Bool
  | (f,i,s) => decide (i.Pairwise (· < ·)) && selectWord f i == s.map some &&
    f.all s.contains && s.all f.contains &&
    (pairs f).all (pairs s).contains && (pairs s).all (pairs f).contains
def words : List WordCase :=
  [(tagged 0 ([0,0,0]++List.replicate 58 1),[0,1,2,3,4,60],tagged 0 [0,0,0,1,1,1]),
   (tagged 0 (repeatWord qPeriod 10),ix8,tagged 0 (repeatWord qPeriod 2)),
   (qPP2 5,ix16,qPP2 2),
   (tagged 0 ([4,4,4,5]++repeatWord [6,6,6,5] 10++[6]),[0,1,2,3,40,41,42,43,44],
    tagged 0 [4,4,4,5,6,6,6,5,6]),
   (tagged 0 (List.replicate 48 7),[0,1,46,47],tagged 0 [7,7,7,7])]
theorem model_words : words.all wordOK = true := by decide

def qSeam (a b : Nat) : Layer × Layer := ((a,atom 3),(b,atom 2))
theorem qwen_pp2_edge_coverage : ∀ e ∈ pairs (qPP2 5), e ∈ pairs (qPP2 2) := by decide
theorem qwen_pp2_seam_counts :
    [qSeam 0 0,qSeam 1 1,qSeam 0 1].map (pairs (qPP2 5)).count = [4,4,1] ∧
    [qSeam 0 0,qSeam 1 1,qSeam 0 1].map (pairs (qPP2 2)).count = [1,1,1] := by decide
theorem qwen_pp2_eight_rejected :
    selectWord (qPP2 5) ix8 = (qPP2 1).map some ∧
    [qSeam 0 0,qSeam 1 1,qSeam 0 1].map (pairs (qPP2 1)).count = [0,0,1] ∧
    wordOK (qPP2 5,ix8,qPP2 1) = false := by decide

theorem shape_controls :
    shapeOK ⟨6,256,8,4,8,1,1,true⟩ ∧ shapeOK ⟨8,256,1,1,8,1,1,true⟩ ∧
    shapeOK ⟨16,256,1,1,8,2,1,true⟩ ∧
    shapeOK ⟨9,288,1,1,8,1,1,true⟩ ∧ shapeOK ⟨4,128,1,1,8,1,1,true⟩ ∧
    ¬ shapeOK ⟨4,8,4,1,3,1,1,true⟩ ∧ ¬ shapeOK ⟨4,8,4,0,1,1,1,true⟩ := by
  simp [shapeOK]

/-! INV-FUSION-EQUIV. Convex fusion, checkpoint equivalence, and witnessed elimination. -/

structure TileGraph where
  n : Nat
  edges : List (Nat × Nat)
  inside : Nat → Bool
def arc (t : TileGraph) (u v : Nat) := (u,v) ∈ t.edges
def convex (t : TileGraph) :=
  ∀ a b c, t.inside a = true → t.inside c = true →
    Path (arc t) a b → Path (arc t) b c → t.inside b = true
def rep (t : TileGraph) (x : Nat) := if t.inside x then t.n else x
def quotient (t : TileGraph) (a b : Nat) :=
  a ≠ b ∧ ∃ u v, arc t u v ∧ a = rep t u ∧ b = rep t v
theorem convex_dag (t : TileGraph)
    (topo : ∀ u v, arc t u v → u < v ∧ v < t.n) (hc : convex t) (x : Nat) :
    ¬ Path (quotient t) x x := by
  classical
  let after := fun v => ∃ a, t.inside a = true ∧ Path (arc t) a v
  let rank := fun v => if v=t.n then t.n else if after v then t.n+1+v else v
  apply fun h => Nat.lt_irrefl _ (path_increases rank ?_ h)
  rintro _ _ ⟨ne,u,v,e,rfl,rfl⟩
  obtain ⟨uv,vn⟩ := topo u v e
  have un : u ≠ t.n := by omega
  have vn' : v ≠ t.n := by omega
  have step := Path.one e
  by_cases iu : t.inside u = true
  · have av : after v := ⟨u,iu,step⟩
    cases iv : t.inside v <;> simp [rep,iu,iv,rank,vn',av] at * <;> omega
  · by_cases au : after u
    · obtain ⟨a,ia,p⟩ := au
      have au' : after u := ⟨a,ia,p⟩
      have av : after v := ⟨a,ia,.snoc p e⟩
      have iv : t.inside v ≠ true := fun hv => iu (hc a u v ia hv p step)
      simp [rank,rep,iu,iv,un,vn',au',av,uv]
    · cases iv : t.inside v <;> simp [rank,rep,iu,iv,un,vn',au]
      all_goals first | omega | split <;> omega
def triangle : TileGraph := ⟨3,[(0,1),(1,2),(0,2)],fun i => i != 1⟩
theorem nonconvex_rejected : ¬ convex triangle := by
  intro h
  have := h 0 1 2 rfl rfl (.one (by unfold arc triangle; decide)) (.one (by unfold arc triangle; decide))
  contradiction

abbrev State := Nat → Int
abbrev Tx := Nat × Delivery
structure PortEdge where
  (src dst port version observer : Nat)
  deriving DecidableEq
structure ObsPoint where
  (op port : Nat)
  deriving DecidableEq, BEq
structure Kernel where
  run : State → State
  accesses : List Tx
  effects : List Nat
structure Checkpoint where
  origin : Nat
  run : State → State
  effects : List Nat
structure Need where
  tx : Tx
  (bytes firstUse lastUse : Nat)
structure Residence where
  id : Nat
  key : Delivery
  (lo hi cap : Nat)
structure ElimWitness where
  (txId replacementResidence lifeLo lifeHi bytes cap : Nat)
  lifetime : lifeLo ≤ lifeHi
  fits : bytes ≤ cap
structure Graph where
  ops : List Kernel
  edges : List PortEdge
  exports : List Nat
  observers : List ObsPoint
  needs : List Need
inductive OperandWitness where
  | alias (site outPort realPort origPort origProd origVer realProd : Nat) (realVer : Option Nat)
  | fold (site outPort origPort origProd origVer : Nat) (constVal : Int)
  deriving DecidableEq, Repr
structure FusedKernel extends Kernel where
  ports : List PortEdge
  body : List Checkpoint
  storage : List Residence
  witnesses : List ElimWitness
  operandWitnesses : List OperandWitness

def ordinary (g : Graph) (i : Nat) : List Checkpoint :=
  (g.ops[i]?.map (fun op => Checkpoint.mk i op.run op.effects)).toList
def oldBody (g : Graph) := (List.range g.ops.length).flatMap (ordinary g)
@[local simp] private theorem range_one_eq : List.range 1 = [0] := rfl
@[local simp] private theorem range_two_eq : List.range 2 = [0, 1] := rfl
@[local simp] private theorem range_three_eq : List.range 3 = [0, 1, 2] := rfl
@[local simp] private theorem range_four_eq : List.range 4 = [0, 1, 2, 3] := rfl
def newBody (g : Graph) (k : FusedKernel) (order : List Nat) :=
  order.flatMap (fun i => if i=g.ops.length then k.body else ordinary g i)
def effectTrace (body : List Checkpoint) :=
  body.flatMap (fun p => p.effects.map (fun id => (p.origin,id)))
def obsTrace (points : List ObsPoint) (s : State) : List Checkpoint → List (ObsPoint × Int)
  | [] => []
  | p::ps =>
    let after := p.run s
    ((points.filter (fun pt => pt.op == p.origin)).map (fun pt => (pt,after pt.port))) ++
      obsTrace points after ps
def observationEffectOrder (points : List ObsPoint) (body : List Checkpoint) :
    List (Sum (Nat × Nat) ObsPoint) :=
  body.flatMap (fun p =>
    (p.effects.map (fun id => Sum.inl (p.origin,id))) ++
    (points.filter (fun pt => pt.op == p.origin)).map Sum.inr)
def traceWithin (budget : Nat) : List (ObsPoint × Int) → List (ObsPoint × Int) → Prop
  | [],[] => True
  | (p,a)::xs,(q,b)::ys => p=q ∧ (a-b).natAbs ≤ budget ∧ traceWithin budget xs ys
  | _,_ => False
def bindsElim (g : Graph) (k : FusedKernel) (t : Tx) (w : ElimWitness) :=
  w.txId=t.1 ∧ (∃ n ∈ g.needs, n.tx=t ∧ n.bytes=w.bytes ∧
    w.lifeLo≤n.firstUse ∧ n.firstUse≤n.lastUse ∧ n.lastUse≤w.lifeHi) ∧
  ∃ r ∈ k.storage, r.id=w.replacementResidence ∧ r.key=t.2 ∧ r.cap=w.cap ∧
    r.lo≤w.lifeLo ∧ w.lifeHi≤r.hi

def view (g : Graph) (f : List Nat) : TileGraph :=
  ⟨g.ops.length,g.edges.map (fun e => (e.src,e.dst)),f.contains⟩
def boundary (g : Graph) (f : List Nat) :=
  g.edges.filter (fun e => f.contains e.src != f.contains e.dst)
def obsPoints (g : Graph) (f : List Nat) :=
  g.observers ++ (boundary g f).map (fun e => ObsPoint.mk e.src e.observer)
def rewriteOps (g : Graph) (k : FusedKernel) (order : List Nat) :=
  order.filterMap (fun i => if i=g.ops.length then some k.toKernel else g.ops[i]?)
def runOps (ops : List Kernel) (s : State) := ops.foldl (fun x op => op.run x) s
def accessIDs (ops : List Kernel) := ops.flatMap Kernel.accesses

def originalAt (g : Graph) (e : PortEdge) (s : State) :=
  runOps (g.ops.take (e.src+1)) s e.port
def replacementAt (g : Graph) (f : List Nat) (k : FusedKernel)
    (order : List Nat) (e : PortEdge) (s : State) :=
  let position := order.idxOf (rep (view g f) e.src)
  runOps (rewriteOps g k (order.take (position+1))) s e.port

def independentOf (run : State → State) (port : Nat) : Prop :=
  (∀ (s : State) (val : Int) (p : Nat), p ≠ port → run (fun q => if q = port then val else s q) p = run s p) ∧
  ((∀ (s : State) (val : Int), run (fun q => if q = port then val else s q) port = val) ∨
   (∀ (s : State) (v1 v2 : Int), run (fun q => if q = port then v1 else s q) port =
      run (fun q => if q = port then v2 else s q) port))

def EdgeDischarged (g : Graph) (k : FusedKernel) (e : PortEdge) : Prop :=
  ∃ opU opV, g.ops[e.src]? = some opU ∧ g.ops[e.dst]? = some opV ∧
    independentOf opV.run e.port ∧
    (∀ s, opV.run (opU.run s) = opU.run (opV.run s)) ∧
    ∃ cu ∈ k.body, cu.origin = e.src ∧ ∃ cv ∈ k.body, cv.origin = e.dst ∧
      independentOf cv.run e.port ∧
      (∀ s, cv.run (cu.run s) = cu.run (cv.run s))

def writesPort (fn : State → State) (p : Nat) : Prop :=
  ∃ s, fn s p ≠ s p

def readsPort (fn : State → State) (q : Nat) : Prop :=
  ∃ (s : State) (v1 v2 : Int),
    (∃ p, p ≠ q ∧ fn (fun i => if i = q then v1 else s i) p ≠
                  fn (fun i => if i = q then v2 else s i) p) ∨
    (writesPort fn q ∧
     fn (fun i => if i = q then v1 else s i) q ≠
       fn (fun i => if i = q then v2 else s i) q)

def readDetermined (fn : State → State) : Prop :=
  ∀ s1 s2 : State,
    (∀ q, readsPort fn q → s1 q = s2 q) →
    ∀ p, writesPort fn p → fn s1 p = fn s2 p

def finiteReadSupport (fn : State → State) : Prop :=
  ∃ support : List Nat,
    (∀ q, q ∈ support ↔ readsPort fn q) ∧
    ∀ s1 s2 : State,
      (∀ q ∈ support, s1 q = s2 q) →
      ∀ p, writesPort fn p → fn s1 p = fn s2 p

theorem finiteReadSupport_imp_readDetermined {fn : State → State}
    (h : finiteReadSupport fn) : readDetermined fn := by
  obtain ⟨sup,hiff,hdet⟩ := h
  exact fun s1 s2 hagree p hp => hdet s1 s2 (fun q hq => hagree q ((hiff q).mp hq)) p hp

def independentOps (f g : State → State) : Prop :=
  (∀ s, g (f s) = f (g s)) ∧
  (∀ p, ¬ (writesPort f p ∧ writesPort g p)) ∧
  (∀ p, ¬ (writesPort f p ∧ readsPort g p)) ∧
  (∀ p, ¬ (readsPort f p ∧ writesPort g p))

def stateAfterOrigin (body : List Checkpoint) (orig : Nat) (s : State) : State :=
  match body with
  | [] => s
  | p :: ps =>
    let after := p.run s
    if p.origin = orig then after else stateAfterOrigin ps orig after

def stateBeforeOrigin (body : List Checkpoint) (orig : Nat) (s : State) : State :=
  match body with
  | [] => s
  | p :: ps =>
    if p.origin = orig then s else stateBeforeOrigin ps orig (p.run s)

def readsPortFor (fn : State → State) (p q : Nat) : Prop :=
  writesPort fn p ∧
  ∃ (s : State) (v1 v2 : Int),
    fn (fun i => if i = q then v1 else s i) p ≠
    fn (fun i => if i = q then v2 else s i) p

theorem readsPortFor_iff_readsPort {fn : State → State} {q : Nat} :
    (∃ p, readsPortFor fn p q) ↔ readsPort fn q := by
  constructor
  · rintro ⟨p,hw,s,v1,v2,hdiff⟩
    by_cases hpq : p = q
    · subst hpq; exact ⟨s,v1,v2,Or.inr ⟨hw,hdiff⟩⟩
    · exact ⟨s,v1,v2,Or.inl ⟨p,hpq,hdiff⟩⟩
  · rintro ⟨s,v1,v2,⟨p,hpq,hdiff⟩ | ⟨hw,hdiff⟩⟩
    · refine ⟨p,?_,s,v1,v2,hdiff⟩
      by_cases h1 : fn (fun i => if i = q then v1 else s i) p = s p
      · refine ⟨fun i => if i = q then v2 else s i,?_⟩
        simp only [hpq,↓reduceIte]
        intro h2
        exact hdiff (h1.trans h2.symm)
      · refine ⟨fun i => if i = q then v1 else s i,?_⟩
        simpa [hpq] using h1
    · exact ⟨q,hw,s,v1,v2,hdiff⟩

def NoWriterBetween (body : List Checkpoint) (src dst port : Nat) : Prop :=
  ∀ m ∈ body,
    (body.map Checkpoint.origin).idxOf src < (body.map Checkpoint.origin).idxOf m.origin →
    (body.map Checkpoint.origin).idxOf m.origin < (body.map Checkpoint.origin).idxOf dst →
    ¬ writesPort m.run port

def ValidAliasWitness (g : Graph) (k : FusedKernel) (order : List Nat)
    (c : Checkpoint) (op : Kernel) (outPort realPort origPort origProd origVer realProd : Nat)
    (realVer : Option Nat) : Prop :=
  OperandWitness.alias c.origin outPort realPort origPort origProd origVer realProd realVer ∈ k.operandWitnesses ∧
  readsPortFor op.run outPort origPort ∧
  origProd < g.ops.length ∧
  ((newBody g k order).map Checkpoint.origin).idxOf origProd <
    ((newBody g k order).map Checkpoint.origin).idxOf c.origin ∧
  ((oldBody g).map Checkpoint.origin).idxOf origProd <
    ((oldBody g).map Checkpoint.origin).idxOf c.origin ∧
  (∃ opO, g.ops[origProd]? = some opO ∧ writesPort opO.run origPort) ∧
  (∃ cO ∈ newBody g k order, cO.origin = origProd ∧ writesPort cO.run origPort) ∧
  (∃ e ∈ g.edges, e.dst = c.origin ∧ e.port = origPort ∧ e.src = origProd ∧ e.version = origVer ∧ ¬ EdgeDischarged g k e) ∧
  (∀ e ∈ g.edges, e.dst = c.origin → e.port = origPort → ¬ EdgeDischarged g k e →
    e.src = origProd ∧ e.version = origVer) ∧
  NoWriterBetween (newBody g k order) origProd c.origin origPort ∧
  NoWriterBetween (oldBody g) origProd c.origin origPort ∧
  realProd < g.ops.length ∧
  ((newBody g k order).map Checkpoint.origin).idxOf realProd <
    ((newBody g k order).map Checkpoint.origin).idxOf c.origin ∧
  ((oldBody g).map Checkpoint.origin).idxOf realProd <
    ((oldBody g).map Checkpoint.origin).idxOf c.origin ∧
  (∃ opR, g.ops[realProd]? = some opR ∧ writesPort opR.run realPort) ∧
  (∃ cR ∈ newBody g k order, cR.origin = realProd ∧ writesPort cR.run realPort) ∧
  (match realVer with
   | some rv =>
       (∃ eR ∈ g.edges, eR.dst = c.origin ∧ eR.port = realPort ∧ eR.src = realProd ∧ eR.version = rv ∧ ¬ EdgeDischarged g k eR) ∧
       (∀ eR ∈ g.edges, eR.dst = c.origin → eR.port = realPort → ¬ EdgeDischarged g k eR →
         eR.src = realProd ∧ eR.version = rv)
   | none =>
       ∀ eR ∈ g.edges, eR.dst = c.origin → eR.port = realPort → EdgeDischarged g k eR) ∧
  NoWriterBetween (newBody g k order) realProd c.origin realPort ∧
  NoWriterBetween (oldBody g) realProd c.origin realPort ∧
  (∀ s, stateAfterOrigin (newBody g k order) realProd s realPort =
        stateBeforeOrigin (newBody g k order) c.origin s realPort) ∧
  (∀ s, stateBeforeOrigin (newBody g k order) c.origin s realPort =
        stateBeforeOrigin (newBody g k order) c.origin s origPort) ∧
  (∀ s, stateBeforeOrigin (oldBody g) c.origin s realPort =
        stateBeforeOrigin (oldBody g) c.origin s origPort) ∧
  (∀ s, c.run (stateBeforeOrigin (newBody g k order) c.origin s) outPort =
        op.run (stateBeforeOrigin (newBody g k order) c.origin s) outPort)

def ValidFoldWitness (g : Graph) (k : FusedKernel) (order : List Nat)
    (c : Checkpoint) (op : Kernel) (outPort origPort origProd origVer : Nat) (constVal : Int) : Prop :=
  OperandWitness.fold c.origin outPort origPort origProd origVer constVal ∈ k.operandWitnesses ∧
  readsPortFor op.run outPort origPort ∧
  origProd < g.ops.length ∧
  ((newBody g k order).map Checkpoint.origin).idxOf origProd <
    ((newBody g k order).map Checkpoint.origin).idxOf c.origin ∧
  ((oldBody g).map Checkpoint.origin).idxOf origProd <
    ((oldBody g).map Checkpoint.origin).idxOf c.origin ∧
  (∃ opP, g.ops[origProd]? = some opP ∧ writesPort opP.run origPort) ∧
  (∃ cP ∈ newBody g k order, cP.origin = origProd ∧ writesPort cP.run origPort) ∧
  (∃ e ∈ g.edges, e.dst = c.origin ∧ e.port = origPort ∧ e.src = origProd ∧ e.version = origVer ∧ ¬ EdgeDischarged g k e) ∧
  (∀ e ∈ g.edges, e.dst = c.origin → e.port = origPort → ¬ EdgeDischarged g k e →
    e.src = origProd ∧ e.version = origVer) ∧
  NoWriterBetween (newBody g k order) origProd c.origin origPort ∧
  NoWriterBetween (oldBody g) origProd c.origin origPort ∧
  (∀ s, stateAfterOrigin (newBody g k order) origProd s origPort = constVal) ∧
  (∀ s, stateBeforeOrigin (newBody g k order) c.origin s origPort = constVal) ∧
  (∀ s, stateBeforeOrigin (oldBody g) c.origin s origPort = constVal) ∧
  (∀ s, c.run (stateBeforeOrigin (newBody g k order) c.origin s) outPort =
        op.run (stateBeforeOrigin (newBody g k order) c.origin s) outPort)

structure FusionTile (g : Graph) (f : List Nat) (k : FusedKernel) (order : List Nat)
    (keep added gone : List Tx) (budget : Nat) : Prop where
  nonempty : 0 < f.length
  distinct : f.Nodup
  members : ∀ v ∈ f, v < g.ops.length
  connected : ∀ a ∈ f, ∀ b ∈ f, a=b ∨ Path
    (fun u v => u ∈ f ∧ v ∈ f ∧ (arc (view g f) u v ∨ arc (view g f) v u)) a b
  topo : ∀ u v, arc (view g f) u v → u<v ∧ v<g.ops.length
  regionConvex : convex (view g f)
  ports : k.ports = boundary g f
  orderIDs : order.Perm (g.ops.length :: (List.range g.ops.length).filter (!f.contains ·))
  precedence : ∀ a b, quotient (view g f) a b → order.idxOf a < order.idxOf b
  oldPart : (accessIDs g.ops).Perm (keep++gone)
  newPart : (accessIDs (rewriteOps g k order)).Perm (keep++added)
  distinctTx : ((keep++added++gone).map Prod.fst).Nodup
  crossingValues : ∀ s, ∀ e ∈ boundary g f,
    (replacementAt g f k order e s - originalAt g e s).natAbs ≤ budget
  values : ∀ s, ∀ p ∈ g.exports ++ (boundary g f).map PortEdge.observer,
    ((runOps (rewriteOps g k order) s p) - (runOps g.ops s p)).natAbs ≤ budget

  observerSites : ∀ pt ∈ obsPoints g f, pt.op < g.ops.length
  bodySites : (k.body.map Checkpoint.origin).Perm f
  internalOrder : ∀ e ∈ g.edges, e.src ∈ f → e.dst ∈ f →
    (k.body.map Checkpoint.origin).idxOf e.src < (k.body.map Checkpoint.origin).idxOf e.dst ∨
    EdgeDischarged g k e
  internalValues : ∀ e ∈ g.edges, e.src ∈ f → e.dst ∈ f → ¬ EdgeDischarged g k e →
    (∀ s, (stateAfterOrigin (newBody g k order) e.src s e.port -
           stateAfterOrigin (oldBody g) e.src s e.port).natAbs ≤ budget ∧
          (stateBeforeOrigin (newBody g k order) e.dst s e.port -
           stateBeforeOrigin (oldBody g) e.dst s e.port).natAbs ≤ budget ∧
          (stateBeforeOrigin (newBody g k order) e.dst s e.port -
           stateAfterOrigin (newBody g k order) e.src s e.port).natAbs ≤ budget ∧
          (stateAfterOrigin (newBody g k order) e.dst s e.observer -
           stateAfterOrigin (oldBody g) e.dst s e.observer).natAbs ≤ budget) ∧
    (∃ opU, g.ops[e.src]? = some opU ∧ ∃ cu ∈ k.body, cu.origin = e.src ∧
      ∀ s p, (cu.run (stateBeforeOrigin (newBody g k order) e.src s) p -
              opU.run (stateBeforeOrigin (newBody g k order) e.src s) p).natAbs ≤ budget) ∧
    (∃ opV, g.ops[e.dst]? = some opV ∧ ∃ cv ∈ k.body, cv.origin = e.dst ∧
      ∀ s p, (cv.run (stateBeforeOrigin (newBody g k order) e.dst s) p -
              opV.run (stateBeforeOrigin (newBody g k order) e.dst s) p).natAbs ≤ budget)
  edgeOperands : ∀ e ∈ g.edges, ¬ EdgeDischarged g k e →
    ∀ s, (stateBeforeOrigin (newBody g k order) e.dst s e.port -
          stateBeforeOrigin (oldBody g) e.dst s e.port).natAbs ≤ budget ∧
         (stateBeforeOrigin (newBody g k order) e.dst s e.port -
          stateAfterOrigin (newBody g k order) e.src s e.port).natAbs ≤ budget
  allCheckpointsFaithful : ∀ c ∈ k.body,
    ∃ op, g.ops[c.origin]? = some op ∧
      finiteReadSupport c.run ∧
      (∀ p, writesPort c.run p → writesPort op.run p) ∧
      (∀ p q, readsPortFor c.run p q →
        readsPortFor op.run p q ∨
        ∃ origPort origProd origVer realProd realVer,
          ValidAliasWitness g k order c op p q origPort origProd origVer realProd realVer) ∧
      (∀ p q0, readsPortFor op.run p q0 → ¬ readsPortFor c.run p q0 →
        (∃ realPort origProd origVer realProd realVer,
          readsPortFor c.run p realPort ∧
          ValidAliasWitness g k order c op p realPort q0 origProd origVer realProd realVer) ∨
        (∃ origProd origVer constVal,
          ValidFoldWitness g k order c op p q0 origProd origVer constVal)) ∧
      ∀ (s : State) (p : Nat),
        (c.run (stateBeforeOrigin (newBody g k order) c.origin s) p -
         op.run (stateBeforeOrigin (newBody g k order) c.origin s) p).natAbs ≤ budget
  opsDetermined : ∀ op ∈ g.ops, readDetermined op.run
  opsFiniteSupport : ∀ op ∈ g.ops, finiteReadSupport op.run
  inversionIndependent : ∀ u v, u < v → v < g.ops.length →
    ((newBody g k order).map Checkpoint.origin).idxOf v <
      ((newBody g k order).map Checkpoint.origin).idxOf u →
    ∃ opU opV, g.ops[u]? = some opU ∧ g.ops[v]? = some opV ∧
      independentOps opU.run opV.run ∧
      ∀ cU ∈ newBody g k order, cU.origin = u →
        ∀ cV ∈ newBody g k order, cV.origin = v →
          independentOps cU.run cV.run ∧
          independentOps opU.run cV.run ∧
          independentOps cU.run opV.run
  checkpointDelta : ∀ c ∈ k.body,
    ∃ op, g.ops[c.origin]? = some op ∧
      (∀ s p, (c.run (stateBeforeOrigin (newBody g k order) c.origin s) p -
               op.run (stateBeforeOrigin (newBody g k order) c.origin s) p).natAbs ≤ budget) ∧
      (∀ s p, (op.run (stateBeforeOrigin (oldBody g) c.origin s) p ≠
                 stateBeforeOrigin (oldBody g) c.origin s p ∨
               c.run (stateBeforeOrigin (newBody g k order) c.origin s) p ≠
                 stateBeforeOrigin (newBody g k order) c.origin s p) →
        (c.run (stateBeforeOrigin (newBody g k order) c.origin s) p -
         op.run (stateBeforeOrigin (oldBody g) c.origin s) p).natAbs ≤ budget)
  realization : ∀ s, k.body.foldl (fun x p => p.run x) s = k.run s
  kernelEffects : k.effects = k.body.flatMap Checkpoint.effects
  observed : ∀ s, traceWithin budget (obsTrace (obsPoints g f) s (oldBody g))
    (obsTrace (obsPoints g f) s (newBody g k order))
  effectOrder : effectTrace (oldBody g) = effectTrace (newBody g k order)
  interleaving : observationEffectOrder (obsPoints g f) (oldBody g) =
    observationEffectOrder (obsPoints g f) (newBody g k order)
  witnessIds : (k.witnesses.map ElimWitness.txId).Perm (gone.map Prod.fst)
  needsUnique : (g.needs.map (fun n => n.tx.1)).Nodup
  storageUnique : (k.storage.map Residence.id).Nodup
  eliminated : ∀ t ∈ gone, ∃ w ∈ k.witnesses, bindsElim g k t w

theorem fusion_internal_order {g f k order keep added gone budget}
    (h : FusionTile g f k order keep added gone budget) :
    (∀ e ∈ g.edges, e.src ∈ f → e.dst ∈ f →
      (k.body.map Checkpoint.origin).idxOf e.src < (k.body.map Checkpoint.origin).idxOf e.dst ∨
      EdgeDischarged g k e) ∧
    (∀ e ∈ g.edges, ¬ EdgeDischarged g k e →
      ∀ s, (stateBeforeOrigin (newBody g k order) e.dst s e.port -
            stateBeforeOrigin (oldBody g) e.dst s e.port).natAbs ≤ budget ∧
           (stateBeforeOrigin (newBody g k order) e.dst s e.port -
            stateAfterOrigin (newBody g k order) e.src s e.port).natAbs ≤ budget) ∧
    (∀ c ∈ k.body,
      ∃ op, g.ops[c.origin]? = some op ∧
        finiteReadSupport c.run ∧
        (∀ p, writesPort c.run p → writesPort op.run p) ∧
        (∀ p q, readsPortFor c.run p q →
          readsPortFor op.run p q ∨
          ∃ origPort origProd origVer realProd realVer,
            ValidAliasWitness g k order c op p q origPort origProd origVer realProd realVer) ∧
        (∀ p q0, readsPortFor op.run p q0 → ¬ readsPortFor c.run p q0 →
          (∃ realPort origProd origVer realProd realVer,
            readsPortFor c.run p realPort ∧
            ValidAliasWitness g k order c op p realPort q0 origProd origVer realProd realVer) ∨
          (∃ origProd origVer constVal,
            ValidFoldWitness g k order c op p q0 origProd origVer constVal)) ∧
        ∀ (s : State) (p : Nat),
          (c.run (stateBeforeOrigin (newBody g k order) c.origin s) p -
           op.run (stateBeforeOrigin (newBody g k order) c.origin s) p).natAbs ≤ budget) ∧
    (∀ op ∈ g.ops, readDetermined op.run) ∧
    (∀ op ∈ g.ops, finiteReadSupport op.run) ∧
    (∀ u v, u < v → v < g.ops.length →
      ((newBody g k order).map Checkpoint.origin).idxOf v <
        ((newBody g k order).map Checkpoint.origin).idxOf u →
      ∃ opU opV, g.ops[u]? = some opU ∧ g.ops[v]? = some opV ∧
        independentOps opU.run opV.run ∧
        ∀ cU ∈ newBody g k order, cU.origin = u →
          ∀ cV ∈ newBody g k order, cV.origin = v →
            independentOps cU.run cV.run ∧
            independentOps opU.run cV.run ∧
            independentOps cU.run opV.run) :=
  ⟨h.internalOrder, h.edgeOperands, h.allCheckpointsFaithful, h.opsDetermined, h.opsFiniteSupport, h.inversionIndependent⟩

def invCount : List Nat → Nat
  | [] => 0
  | x :: xs => (xs.filter (fun y => decide (y < x))).length + invCount xs

inductive OccursBefore {α : Type} : List α → α → α → Prop where
  | here {y x xs} : x ∈ xs → OccursBefore (y :: xs) y x
  | there {z y x xs} : OccursBefore xs y x → OccursBefore (z :: xs) y x

theorem occursBefore_swap_back {α : Type} {pre post : List α} {a b y x : α}
    (hne : ¬ (y = b ∧ x = a)) :
    OccursBefore (pre ++ b :: a :: post) y x → OccursBefore (pre ++ a :: b :: post) y x := by
  induction pre with
  | nil =>
    intro h
    cases h with
    | here hx =>
      rcases List.mem_cons.mp hx with rfl | hpost
      · exact absurd ⟨rfl,rfl⟩ hne
      · exact .there (.here hpost)
    | there h1 =>
      cases h1 with
      | here hx => exact .here (List.mem_cons_of_mem _ hx)
      | there h2 => exact .there (.there h2)
  | cons z zs ih =>
    intro h
    cases h with
    | here hx =>
      have hx' : x ∈ zs ++ a :: b :: post :=
        (List.Perm.append_left zs (List.Perm.swap a b post)).mem_iff.mp hx
      exact .here hx'
    | there h1 => exact .there (ih h1)

theorem occursBefore_map {α β : Type} (f : α → β) {xs : List α} {y x : α}
    (h : OccursBefore xs y x) : OccursBefore (xs.map f) (f y) (f x) := by
  induction h with
  | here hx => exact .here (List.mem_map.mpr ⟨_,hx,rfl⟩)
  | there _ ih => exact .there ih

theorem occursBefore_mem_left {α : Type} {xs : List α} {y x : α}
    (h : OccursBefore xs y x) : y ∈ xs := by
  induction h with
  | here _ => exact List.mem_cons_self
  | there _ ih => exact List.mem_cons_of_mem _ ih

theorem occursBefore_mem_right {α : Type} {xs : List α} {y x : α}
    (h : OccursBefore xs y x) : x ∈ xs := by
  induction h with
  | here hx => exact List.mem_cons_of_mem _ hx
  | there _ ih => exact List.mem_cons_of_mem _ ih

theorem indexOf_lt_of_occursBefore {α : Type} [BEq α] [LawfulBEq α] :
    ∀ {xs : List α} {y x : α}, xs.Nodup → OccursBefore xs y x → xs.idxOf y < xs.idxOf x
  | [], _, _, _, h => nomatch h
  | z :: zs, y, x, hnd, h => by
    obtain ⟨hzNot,hzsNd⟩ := List.nodup_cons.mp hnd
    cases h with
    | here hx =>
      have hne : z ≠ x := fun heq => hzNot (heq ▸ hx)
      simp [List.idxOf_cons,beq_false_of_ne hne]
    | there h1 =>
      have hzy : z ≠ y := fun heq => hzNot (heq ▸ occursBefore_mem_left h1)
      have hzx : z ≠ x := fun heq => hzNot (heq ▸ occursBefore_mem_right h1)
      simp [List.idxOf_cons,beq_false_of_ne hzy,beq_false_of_ne hzx]
      exact indexOf_lt_of_occursBefore hzsNd h1

theorem invCount_perm_filter_eq {a b : List Nat} (p : a.Perm b) (x : Nat) :
    (a.filter (fun y => decide (y < x))).length =
    (b.filter (fun y => decide (y < x))).length :=
  (p.filter _).length_eq

theorem invCount_swap_lt (pre post : List Nat) (a b : Nat) (hlt : b < a) :
    invCount (pre ++ b :: a :: post) < invCount (pre ++ a :: b :: post) := by
  induction pre with
  | nil =>
    simp only [List.nil_append,invCount,List.filter_cons]
    have h1 : decide (b < a) = true := decide_eq_true hlt
    have h2 : decide (a < b) = false := decide_eq_false (Nat.not_lt.mpr (Nat.le_of_lt hlt))
    simp [h1,h2]; omega
  | cons x xs ih =>
    change (List.filter (fun y => decide (y < x)) (xs ++ b :: a :: post)).length +
        invCount (xs ++ b :: a :: post) <
      (List.filter (fun y => decide (y < x)) (xs ++ a :: b :: post)).length +
        invCount (xs ++ a :: b :: post)
    have hperm : (xs ++ b :: a :: post).Perm (xs ++ a :: b :: post) :=
      List.Perm.append_left xs (List.Perm.swap a b post)
    rw [invCount_perm_filter_eq hperm x]
    omega

theorem exists_adj_inv : ∀ (xs : List Checkpoint),
    0 < invCount (xs.map Checkpoint.origin) →
    ∃ pre a b post, xs = pre ++ a :: b :: post ∧ b.origin < a.origin
  | [], h => by simp [invCount] at h
  | [a], h => by simp [invCount] at h
  | a :: b :: rest, h => by
    by_cases hlt : b.origin < a.origin
    · exact ⟨[],a,b,rest,rfl,hlt⟩
    · have hge : a.origin ≤ b.origin := Nat.le_of_not_lt hlt
      by_cases htail : 0 < invCount ((b :: rest).map Checkpoint.origin)
      · obtain ⟨pre,x,y,post,heq,hxy⟩ := exists_adj_inv (b :: rest) htail
        exact ⟨a :: pre,x,y,post,by simp [heq],hxy⟩
      · exfalso
        have hzero : invCount ((b :: rest).map Checkpoint.origin) = 0 := Nat.eq_zero_of_not_pos htail
        simp only [List.map_cons,invCount] at h hzero
        have hb0 : ((rest.map Checkpoint.origin).filter (fun y => decide (y < b.origin))).length = 0 := by omega
        have hallb : ∀ y ∈ rest.map Checkpoint.origin, ¬ y < b.origin := by
          intro y hy hylt
          have hmem : y ∈ (rest.map Checkpoint.origin).filter (fun z => decide (z < b.origin)) :=
            List.mem_filter.mpr ⟨hy,decide_eq_true hylt⟩
          have hpos : 0 < ((rest.map Checkpoint.origin).filter (fun z => decide (z < b.origin))).length :=
            List.length_pos_of_mem hmem
          omega
        have halla : ∀ y ∈ b.origin :: rest.map Checkpoint.origin, ¬ y < a.origin := by
          intro y hy hylt
          rcases List.mem_cons.mp hy with rfl | hrest
          · omega
          · exact hallb y hrest (Nat.lt_of_lt_of_le hylt hge)
        have ha0 : ((b.origin :: rest.map Checkpoint.origin).filter (fun y => decide (y < a.origin))).length = 0 := by
          rw [List.length_eq_zero_iff]
          apply List.eq_nil_iff_forall_not_mem.mpr
          intro y hy
          have hf := List.mem_filter.mp hy
          exact halla y hf.1 (of_decide_eq_true hf.2)
        omega

theorem pairwise_lt_perm_eq : ∀ {xs ys : List Nat},
    xs.Pairwise (· < ·) → ys.Pairwise (· < ·) → xs.Perm ys → xs = ys
  | [], [], _, _, _ => rfl
  | [], _ :: _, _, _, hp => absurd hp.length_eq (by simp)
  | _ :: _, [], _, _, hp => absurd hp.length_eq (by simp)
  | x :: xs, y :: ys, hx, hy, hp => by
    have hx' := List.pairwise_cons.mp hx
    have hy' := List.pairwise_cons.mp hy
    have hxy : x = y := by
      have hxIn : x ∈ y :: ys := hp.mem_iff.mp (List.mem_cons_self)
      have hyIn : y ∈ x :: xs := hp.mem_iff.mpr (List.mem_cons_self)
      rcases List.mem_cons.mp hxIn with h1 | h1
      · exact h1
      · rcases List.mem_cons.mp hyIn with h2 | h2
        · exact h2.symm
        · have l1 := hy'.1 x h1
          have l2 := hx'.1 y h2
          omega
    subst hxy
    exact congrArg (x :: ·) (pairwise_lt_perm_eq hx'.2 hy'.2 ((List.perm_cons x).mp hp))

theorem invCount_zero_pairwise_lt : ∀ {xs : List Nat},
    xs.Nodup → invCount xs = 0 → xs.Pairwise (· < ·)
  | [], _, _ => List.Pairwise.nil
  | x :: xs, hnd, hz => by
    simp only [invCount] at hz
    obtain ⟨hxNot,hxsNd⟩ := List.nodup_cons.mp hnd
    have hf0 : (xs.filter (fun y => decide (y < x))).length = 0 := by omega
    refine List.pairwise_cons.mpr ⟨fun y hy => ?_, invCount_zero_pairwise_lt hxsNd (by omega)⟩
    have hne : x ≠ y := fun h => hxNot (h ▸ hy)
    have hnotlt : ¬ y < x := by
      intro hlt
      have hmem : y ∈ xs.filter (fun z => decide (z < x)) := List.mem_filter.mpr ⟨hy,decide_eq_true hlt⟩
      have hpos := List.length_pos_of_mem hmem
      omega
    omega

theorem range_pairwise_lt (n : Nat) : (List.range n).Pairwise (· < ·) := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [List.range_succ,List.pairwise_append]
    refine ⟨ih,by simp,fun a ha b hb => ?_⟩
    simp at ha hb; subst hb; exact ha

theorem stateBeforeOrigin_append (xs ys : List Checkpoint) (orig : Nat) (s : State) :
    stateBeforeOrigin (xs ++ ys) orig s =
      if orig ∈ xs.map Checkpoint.origin then stateBeforeOrigin xs orig s
      else stateBeforeOrigin ys orig (xs.foldl (fun st c => c.run st) s) := by
  induction xs generalizing s with
  | nil => simp [stateBeforeOrigin]
  | cons c cs ih =>
    simp only [List.cons_append,stateBeforeOrigin,List.map_cons,List.mem_cons,List.foldl_cons]
    by_cases h : c.origin = orig
    · subst h; simp
    · have h' : orig ≠ c.origin := fun heq => h heq.symm
      simp [h,h',ih]

theorem stateAfterOrigin_append (xs ys : List Checkpoint) (orig : Nat) (s : State) :
    stateAfterOrigin (xs ++ ys) orig s =
      if orig ∈ xs.map Checkpoint.origin then stateAfterOrigin xs orig s
      else stateAfterOrigin ys orig (xs.foldl (fun st c => c.run st) s) := by
  induction xs generalizing s with
  | nil => simp [stateAfterOrigin]
  | cons c cs ih =>
    simp only [List.cons_append,stateAfterOrigin,List.map_cons,List.mem_cons,List.foldl_cons]
    by_cases h : c.origin = orig
    · subst h; simp
    · have h' : orig ≠ c.origin := fun heq => h heq.symm
      simp [h,h',ih]

theorem take_succ_getElem {α : Type} : ∀ (xs : List α) (k : Nat) (h : k < xs.length),
    xs.take (k + 1) = xs.take k ++ [xs[k]]
  | [], _, h => absurd h (Nat.not_lt_zero _)
  | _ :: _, 0, _ => rfl
  | x :: xs, k + 1, h => by
    simp only [List.take_succ_cons,List.cons_append,List.getElem_cons_succ]
    exact congrArg (x :: ·) (take_succ_getElem xs k (Nat.lt_of_succ_lt_succ h))

theorem nodup_count_of_mem {α : Type} [BEq α] [LawfulBEq α] :
    ∀ {xs : List α} {x : α}, xs.Nodup → x ∈ xs → xs.count x = 1
  | [], _, _, h => nomatch h
  | y :: ys, x, hnd, hx => by
    obtain ⟨hyNot,hysNd⟩ := List.nodup_cons.mp hnd
    rcases List.mem_cons.mp hx with rfl | hmem
    · rw [List.count_cons_self,List.count_eq_zero.mpr hyNot]
    · have hne : y ≠ x := fun h => hyNot (h ▸ hmem)
      rw [List.count_cons_of_ne hne,nodup_count_of_mem hysNd hmem]

theorem adjacent_bernstein_swap (pre post : List Checkpoint) (a b : Checkpoint)
    (hnd : ((pre ++ a :: b :: post).map Checkpoint.origin).Nodup)
    (hind : independentOps a.run b.run) :
    (∀ s, (pre ++ b :: a :: post).foldl (fun st c => c.run st) s =
          (pre ++ a :: b :: post).foldl (fun st c => c.run st) s) ∧
    (∀ c ∈ pre ++ a :: b :: post, ∀ s,
      (∀ q, readsPort c.run q →
        stateBeforeOrigin (pre ++ b :: a :: post) c.origin s q =
        stateBeforeOrigin (pre ++ a :: b :: post) c.origin s q) ∧
      (∀ p, writesPort c.run p →
        stateAfterOrigin (pre ++ b :: a :: post) c.origin s p =
        stateAfterOrigin (pre ++ a :: b :: post) c.origin s p)) := by
  have hcomm : ∀ st, b.run (a.run st) = a.run (b.run st) := hind.1
  have hfold : ∀ s, (pre ++ b :: a :: post).foldl (fun st c => c.run st) s =
      (pre ++ a :: b :: post).foldl (fun st c => c.run st) s := by
    intro s
    simp only [List.foldl_append,List.foldl_cons,hcomm]
  refine ⟨hfold,?_⟩
  have hndSplit : (pre.map Checkpoint.origin ++ a.origin :: b.origin :: post.map Checkpoint.origin).Nodup := by
    simpa [List.map_append] using hnd
  have habNe : a.origin ≠ b.origin := by
    have htail := (List.pairwise_append.mp hndSplit).2.1
    exact fun heq => (List.nodup_cons.mp htail).1 (heq ▸ List.mem_cons_self)
  intro c hc s
  by_cases hcPre : c.origin ∈ pre.map Checkpoint.origin
  · rw [stateBeforeOrigin_append,stateBeforeOrigin_append,stateAfterOrigin_append,stateAfterOrigin_append]
    simp [hcPre]
  · rw [stateBeforeOrigin_append,stateBeforeOrigin_append,stateAfterOrigin_append,stateAfterOrigin_append]
    simp only [hcPre,↓reduceIte]
    let st := pre.foldl (fun x p => p.run x) s
    change (∀ q, readsPort c.run q →
        stateBeforeOrigin (b :: a :: post) c.origin st q =
        stateBeforeOrigin (a :: b :: post) c.origin st q) ∧
      (∀ p, writesPort c.run p →
        stateAfterOrigin (b :: a :: post) c.origin st p =
        stateAfterOrigin (a :: b :: post) c.origin st p)
    rcases List.mem_append.mp hc with hpre | hrest
    · exact absurd (List.mem_map.mpr ⟨c,hpre,rfl⟩) hcPre
    · rcases List.mem_cons.mp hrest with rfl | hrest2
      · refine ⟨fun q hq => ?_, fun p hp => ?_⟩
        · simp only [stateBeforeOrigin,habNe.symm,↓reduceIte]
          have hnw : ¬ writesPort b.run q := fun hw => hind.2.2.2 q ⟨hq,hw⟩
          exact Classical.byContradiction (fun hne => hnw ⟨st,hne⟩)
        · simp only [stateAfterOrigin,habNe.symm,↓reduceIte]
          have hnw : ¬ writesPort b.run p := fun hw => hind.2.1 p ⟨hp,hw⟩
          rw [←hcomm st]
          exact Classical.byContradiction (fun hne => hnw ⟨c.run st,hne⟩)
      · rcases List.mem_cons.mp hrest2 with rfl | hpost
        · refine ⟨fun q hq => ?_, fun p hp => ?_⟩
          · simp only [stateBeforeOrigin,habNe,↓reduceIte]
            have hnw : ¬ writesPort a.run q := fun hw => hind.2.2.1 q ⟨hw,hq⟩
            exact Classical.byContradiction (fun hne => hnw ⟨st,fun h => hne h.symm⟩)
          · simp only [stateAfterOrigin,habNe,↓reduceIte]
            have hnw : ¬ writesPort a.run p := fun hw => hind.2.1 p ⟨hw,hp⟩
            rw [hcomm st]
            exact Classical.byContradiction (fun hne => hnw ⟨c.run st,fun h => hne h.symm⟩)
        · have hcNeA : a.origin ≠ c.origin := by
            have htail := (List.pairwise_append.mp hndSplit).2.1
            intro heq
            exact (List.nodup_cons.mp htail).1 (heq ▸ List.mem_cons_of_mem _ (List.mem_map.mpr ⟨c,hpost,rfl⟩))
          have hcNeB : b.origin ≠ c.origin := by
            have htail := (List.pairwise_append.mp hndSplit).2.1
            have htail2 := (List.nodup_cons.mp htail).2
            intro heq
            exact (List.nodup_cons.mp htail2).1 (heq ▸ List.mem_map.mpr ⟨c,hpost,rfl⟩)
          simp [stateBeforeOrigin,stateAfterOrigin,hcNeA,hcNeB,hcomm]

theorem bernstein_sort_equiv (n : Nat) (ops : List Kernel) (hlen : ops.length = n) :
    ∀ (m : Nat) (xs : List Checkpoint),
      invCount (xs.map Checkpoint.origin) = m →
      (xs.map Checkpoint.origin).Perm (List.range n) →
      (∀ c ∈ xs, ∃ op, ops[c.origin]? = some op ∧ c.run = op.run) →
      (∀ y x, OccursBefore xs y x → x.origin < y.origin → independentOps x.run y.run) →
      (∀ s, xs.foldl (fun st c => c.run st) s = runOps ops s) ∧
      (∀ i op, ops[i]? = some op →
        (∀ s q, readsPort op.run q →
          stateBeforeOrigin xs i s q = stateBeforeOrigin ((List.range n).flatMap (fun j => (ops[j]?.map (fun o => Checkpoint.mk j o.run o.effects)).toList)) i s q) ∧
        (∀ s p, writesPort op.run p →
          stateAfterOrigin xs i s p = stateAfterOrigin ((List.range n).flatMap (fun j => (ops[j]?.map (fun o => Checkpoint.mk j o.run o.effects)).toList)) i s p)) := by
  intro m
  induction m using Nat.strongRecOn with
  | ind m ih =>
    intro xs hinv hperm hmatch hinvInd
    have hnd : (xs.map Checkpoint.origin).Nodup := hperm.nodup_iff.mpr List.nodup_range
    cases m with
    | zero =>
      have hsorted : xs.map Checkpoint.origin = List.range n :=
        pairwise_lt_perm_eq (invCount_zero_pairwise_lt hnd hinv) (range_pairwise_lt n) hperm
      have hbodyEq : ∀ (ls : List Checkpoint) (ks : List Nat),
          ls.map Checkpoint.origin = ks →
          (∀ c ∈ ls, ∃ op, ops[c.origin]? = some op ∧ c.run = op.run) →
          (∀ s, ls.foldl (fun st c => c.run st) s =
            (ks.flatMap (fun j => (ops[j]?.map (fun o => Checkpoint.mk j o.run o.effects)).toList)).foldl (fun st c => c.run st) s) ∧
          (∀ orig s, stateBeforeOrigin ls orig s =
            stateBeforeOrigin (ks.flatMap (fun j => (ops[j]?.map (fun o => Checkpoint.mk j o.run o.effects)).toList)) orig s) ∧
          (∀ orig s, stateAfterOrigin ls orig s =
            stateAfterOrigin (ks.flatMap (fun j => (ops[j]?.map (fun o => Checkpoint.mk j o.run o.effects)).toList)) orig s) := by
        intro ls
        induction ls with
        | nil =>
          intro ks hks _
          cases ks with
          | nil => simp [stateBeforeOrigin,stateAfterOrigin]
          | cons _ _ => simp at hks
        | cons c cs ihls =>
          intro ks hks hm
          cases ks with
          | nil => simp at hks
          | cons k ks' =>
            simp only [List.map_cons,List.cons.injEq] at hks
            obtain ⟨rfl,htail⟩ := hks
            obtain ⟨op,hop,hrun⟩ := hm c (List.mem_cons_self)
            have ⟨hf,hb,ha⟩ := ihls ks' htail (fun x hx => hm x (List.mem_cons_of_mem _ hx))
            refine ⟨fun s => ?_, fun orig s => ?_, fun orig s => ?_⟩
            · simp only [List.flatMap_cons,hop,Option.map_some,Option.toList_some,List.cons_append,
                List.nil_append,List.foldl_cons,hrun]
              exact hf (op.run s)
            · simp only [List.flatMap_cons,hop,Option.map_some,Option.toList_some,List.cons_append,
                List.nil_append,stateBeforeOrigin,hrun]
              split
              · rfl
              · exact hb orig (op.run s)
            · simp only [List.flatMap_cons,hop,Option.map_some,Option.toList_some,List.cons_append,
                List.nil_append,stateAfterOrigin,hrun]
              split
              · rfl
              · exact ha orig (op.run s)
      have ⟨hf,hb,ha⟩ := hbodyEq xs (List.range n) hsorted hmatch
      have holdFold : ∀ s, ((List.range n).flatMap (fun j => (ops[j]?.map (fun o => Checkpoint.mk j o.run o.effects)).toList)).foldl (fun st c => c.run st) s = runOps ops s := by
        have hgen : ∀ (k : Nat) (s : State), k ≤ ops.length →
            ((List.range k).flatMap (fun j => (ops[j]?.map (fun o => Checkpoint.mk j o.run o.effects)).toList)).foldl (fun st c => c.run st) s =
            runOps (ops.take k) s := by
          intro k
          induction k with
          | zero => intro s _; simp [runOps]
          | succ k ihk =>
            intro s hk
            rw [List.range_succ,List.flatMap_append,List.foldl_append,ihk s (Nat.le_of_succ_le hk)]
            have hlt : k < ops.length := hk
            have hget : ops[k]? = some ops[k] := List.getElem?_eq_getElem hlt
            have htake : ops.take (k + 1) = ops.take k ++ [ops[k]] := take_succ_getElem ops k hlt
            simp only [runOps]
            rw [htake, List.foldl_append]
            simp [hget]
        intro s
        have htakeAll : ops.take n = ops := by rw [←hlen]; exact List.take_length
        have hg := hgen n s (Nat.le_of_eq hlen.symm)
        rwa [htakeAll] at hg
      exact ⟨fun s => (hf s).trans (holdFold s),
        fun i op _ => ⟨fun s q _ => congrFun (hb i s) q, fun s p _ => congrFun (ha i s) p⟩⟩
    | succ m' =>
      obtain ⟨pre,a,b,post,rfl,hba⟩ := exists_adj_inv xs (by omega)
      have hobAB : OccursBefore (pre ++ a :: b :: post) a b := by
        clear hinv hperm hmatch hinvInd hnd hba
        induction pre with
        | nil => exact .here (List.mem_cons_self)
        | cons _ _ ihp => exact .there ihp
      have hindBA : independentOps b.run a.run := hinvInd a b hobAB hba
      have hindAB : independentOps a.run b.run :=
        ⟨fun s => (hindBA.1 s).symm,
         fun p ⟨h1,h2⟩ => hindBA.2.1 p ⟨h2,h1⟩,
         fun p ⟨h1,h2⟩ => hindBA.2.2.2 p ⟨h2,h1⟩,
         fun p ⟨h1,h2⟩ => hindBA.2.2.1 p ⟨h2,h1⟩⟩
      let xs' := pre ++ b :: a :: post
      have hltInv : invCount (xs'.map Checkpoint.origin) < m' + 1 := by
        have hlt := invCount_swap_lt (pre.map Checkpoint.origin) (post.map Checkpoint.origin) a.origin b.origin hba
        have hmap1 : xs'.map Checkpoint.origin = pre.map Checkpoint.origin ++ b.origin :: a.origin :: post.map Checkpoint.origin := by
          simp [xs',List.map_append]
        have hmap2 : (pre ++ a :: b :: post).map Checkpoint.origin = pre.map Checkpoint.origin ++ a.origin :: b.origin :: post.map Checkpoint.origin := by
          simp [List.map_append]
        rw [hmap1]; rw [hmap2] at hinv; omega
      have hpermSwap : xs'.Perm (pre ++ a :: b :: post) :=
        List.Perm.append_left pre (List.Perm.swap a b post)
      have hperm' : (xs'.map Checkpoint.origin).Perm (List.range n) :=
        (hpermSwap.map Checkpoint.origin).trans hperm
      have hmatch' : ∀ c ∈ xs', ∃ op, ops[c.origin]? = some op ∧ c.run = op.run :=
        fun c hc => hmatch c (hpermSwap.mem_iff.mp hc)
      have hinvInd' : ∀ y x, OccursBefore xs' y x → x.origin < y.origin → independentOps x.run y.run := by
        intro y x hob hxy
        have hne : ¬ (y = b ∧ x = a) := by rintro ⟨rfl,rfl⟩; omega
        exact hinvInd y x (occursBefore_swap_back hne hob) hxy
      obtain ⟨hfoldSwap,hioSwap⟩ := adjacent_bernstein_swap pre post a b hnd hindAB
      obtain ⟨hfoldIH,hioIH⟩ := ih (invCount (xs'.map Checkpoint.origin)) hltInv xs' rfl hperm' hmatch' hinvInd'
      refine ⟨fun s => (hfoldSwap s).symm.trans (hfoldIH s), fun i op hop => ?_⟩
      have hiIn : i ∈ (pre ++ a :: b :: post).map Checkpoint.origin := by
        have hlt : i < n := hlen ▸ (List.getElem?_eq_some_iff.mp hop).1
        exact hperm.mem_iff.mpr (List.mem_range.mpr hlt)
      obtain ⟨c,hc,horig⟩ := List.mem_map.mp hiIn
      obtain ⟨op',hop',hcrun⟩ := hmatch c hc
      rw [horig,hop] at hop'
      have hopEq : op = op' := Option.some.inj hop'
      subst hopEq
      have ⟨hreadIH,hwriteIH⟩ := hioIH i op hop
      refine ⟨fun s q hq => ?_, fun s p hp => ?_⟩
      · have h1 := (hioSwap c hc s).1 q (hcrun ▸ hq)
        rw [horig] at h1
        exact h1.symm.trans (hreadIH s q hq)
      · have h1 := (hioSwap c hc s).2 p (hcrun ▸ hp)
        rw [horig] at h1
        exact h1.symm.trans (hwriteIH s p hp)

def origBody (g : Graph) (xs : List Checkpoint) : List Checkpoint :=
  xs.map (fun c => ⟨c.origin, (g.ops[c.origin]?.map Kernel.run).getD id, c.effects⟩)

theorem origBody_origins (g : Graph) (xs : List Checkpoint) :
    (origBody g xs).map Checkpoint.origin = xs.map Checkpoint.origin := by
  simp [origBody,List.map_map,Function.comp_def]

theorem prefix_orig_equiv (g : Graph) (xs : List Checkpoint)
    (hnd : (xs.map Checkpoint.origin).Nodup)
    (hstep : ∀ c ∈ xs, ∃ op, g.ops[c.origin]? = some op ∧
      ∀ s, c.run (stateBeforeOrigin xs c.origin s) = op.run (stateBeforeOrigin xs c.origin s)) :
    (∀ s, xs.foldl (fun st c => c.run st) s = (origBody g xs).foldl (fun st c => c.run st) s) ∧
    (∀ orig s, stateBeforeOrigin xs orig s = stateBeforeOrigin (origBody g xs) orig s) ∧
    (∀ orig s, stateAfterOrigin xs orig s = stateAfterOrigin (origBody g xs) orig s) := by
  have haux : ∀ (post pre : List Checkpoint), xs = pre ++ post →
      (∀ s, pre.foldl (fun st c => c.run st) s = (origBody g pre).foldl (fun st c => c.run st) s) →
      (∀ s, xs.foldl (fun st c => c.run st) s = (origBody g xs).foldl (fun st c => c.run st) s) ∧
      (∀ orig s, orig ∉ pre.map Checkpoint.origin →
        stateBeforeOrigin post orig (pre.foldl (fun st c => c.run st) s) =
        stateBeforeOrigin (origBody g post) orig ((origBody g pre).foldl (fun st c => c.run st) s)) ∧
      (∀ orig s, orig ∉ pre.map Checkpoint.origin →
        stateAfterOrigin post orig (pre.foldl (fun st c => c.run st) s) =
        stateAfterOrigin (origBody g post) orig ((origBody g pre).foldl (fun st c => c.run st) s)) := by
    intro post
    induction post with
    | nil =>
      intro pre hpre hfold
      subst hpre
      simp only [List.append_nil] at hfold ⊢
      exact ⟨hfold, fun _ s _ => hfold s, fun _ s _ => hfold s⟩
    | cons c rest ih =>
      intro pre hpre hfold
      have hcMem : c ∈ xs := by rw [hpre]; simp
      have hcNotPre : c.origin ∉ pre.map Checkpoint.origin := by
        have hnd' : (pre.map Checkpoint.origin ++ c.origin :: rest.map Checkpoint.origin).Nodup := by
          simpa [hpre,List.map_append] using hnd
        exact fun hm => (List.pairwise_append.mp hnd').2.2 c.origin hm c.origin (by simp) rfl
      obtain ⟨op,hop,hceq⟩ := hstep c hcMem
      have hbeforeC : ∀ s, stateBeforeOrigin xs c.origin s = pre.foldl (fun st x => x.run st) s := by
        intro s
        rw [hpre,stateBeforeOrigin_append]
        simp [hcNotPre,stateBeforeOrigin]
      have hrunEq : ∀ s, c.run (pre.foldl (fun st x => x.run st) s) = op.run ((origBody g pre).foldl (fun st x => x.run st) s) := by
        intro s
        rw [←hfold s,←hbeforeC s,hceq s]
      have hfoldNext : ∀ s, (pre ++ [c]).foldl (fun st x => x.run st) s =
          (origBody g (pre ++ [c])).foldl (fun st x => x.run st) s := by
        intro s
        simp only [List.foldl_append,List.foldl_cons,List.foldl_nil,origBody,List.map_append,
          List.map_cons,List.map_nil,hop,Option.map_some,Option.getD_some]
        exact hrunEq s
      have hsplitNext : xs = (pre ++ [c]) ++ rest := by simp [hpre,List.append_assoc]
      obtain ⟨hfAll,hbRest,haRest⟩ := ih (pre ++ [c]) hsplitNext hfoldNext
      refine ⟨hfAll, fun orig s hnot => ?_, fun orig s hnot => ?_⟩
      · by_cases heq : c.origin = orig
        · simp only [origBody,List.map_cons,stateBeforeOrigin,hop,Option.map_some,Option.getD_some,heq,↓reduceIte]
          exact hfold s
        · simp only [origBody,List.map_cons,stateBeforeOrigin,hop,Option.map_some,Option.getD_some,heq,↓reduceIte]
          have hnot2 : orig ∉ (pre ++ [c]).map Checkpoint.origin := by
            simp [List.map_append,hnot,Ne.symm heq]
          have := hbRest orig s hnot2
          simpa [List.foldl_append,origBody,List.map_append,hop] using this
      · by_cases heq : c.origin = orig
        · simp only [origBody,List.map_cons,stateAfterOrigin,hop,Option.map_some,Option.getD_some]
          rw [if_pos heq,if_pos heq]
          exact hrunEq s
        · simp only [origBody,List.map_cons,stateAfterOrigin,hop,Option.map_some,Option.getD_some,heq,↓reduceIte]
          have hnot2 : orig ∉ (pre ++ [c]).map Checkpoint.origin := by
            simp [List.map_append,hnot,Ne.symm heq]
          have := haRest orig s hnot2
          simpa [List.foldl_append,origBody,List.map_append,hop] using this
  obtain ⟨hf,hb,ha⟩ := haux xs [] rfl (fun _ => rfl)
  exact ⟨hf, fun orig s => hb orig s (by simp), fun orig s => ha orig s (by simp)⟩

theorem fusion_zero_budget_exact {g f k order keep added gone}
    (h : FusionTile g f k order keep added gone 0) :
    (∀ s, runOps (rewriteOps g k order) s = runOps g.ops s) ∧
    (∀ i op, g.ops[i]? = some op →
      finiteReadSupport op.run ∧ readDetermined op.run ∧
      (∀ s q, readsPort op.run q →
        stateBeforeOrigin (newBody g k order) i s q = stateBeforeOrigin (oldBody g) i s q) ∧
      (∀ s p, writesPort op.run p →
        stateAfterOrigin (newBody g k order) i s p = stateAfterOrigin (oldBody g) i s p)) := by
  have hpermOrig : ((newBody g k order).map Checkpoint.origin).Perm (List.range g.ops.length) := by
    have hmapOrd : (newBody g k order).map Checkpoint.origin =
        order.flatMap (fun i => if i = g.ops.length then k.body.map Checkpoint.origin else (ordinary g i).map Checkpoint.origin) := by
      unfold newBody
      rw [List.map_flatMap]
      congr 1; funext i
      split <;> rfl
    have hpermFlat : ∀ (l1 l2 : List Nat) (fn : Nat → List Nat), l1.Perm l2 → (l1.flatMap fn).Perm (l2.flatMap fn) := by
      intro l1 l2 fn hp
      induction hp with
      | nil => exact .refl _
      | cons x _ ih => exact List.Perm.append_left (fn x) ih
      | swap x y l =>
        simp only [List.flatMap_cons,←List.append_assoc]
        exact List.Perm.append_right _ List.perm_append_comm
      | trans _ _ ih1 ih2 => exact ih1.trans ih2
    rw [hmapOrd]
    have h1 := hpermFlat order (g.ops.length :: (List.range g.ops.length).filter (!f.contains ·))
      (fun i => if i = g.ops.length then k.body.map Checkpoint.origin else (ordinary g i).map Checkpoint.origin) h.orderIDs
    have hrest : ((List.range g.ops.length).filter (!f.contains ·)).flatMap
        (fun i => if i = g.ops.length then k.body.map Checkpoint.origin else (ordinary g i).map Checkpoint.origin) =
        (List.range g.ops.length).filter (!f.contains ·) := by
      have hgen : ∀ (ls : List Nat), (∀ i ∈ ls, i < g.ops.length) →
          ls.flatMap (fun i => if i = g.ops.length then k.body.map Checkpoint.origin else (ordinary g i).map Checkpoint.origin) = ls := by
        intro ls
        induction ls with
        | nil => intro _; rfl
        | cons x xs ihls =>
          intro hlt
          have hx : x < g.ops.length := hlt x (List.mem_cons_self)
          have hne : x ≠ g.ops.length := Nat.ne_of_lt hx
          have hget : g.ops[x]? = some g.ops[x] := List.getElem?_eq_getElem hx
          simp only [List.flatMap_cons,hne,↓reduceIte]
          rw [ihls (fun y hy => hlt y (List.mem_cons_of_mem _ hy))]
          simp [ordinary,hget]
      exact hgen _ (fun i hi => List.mem_range.mp (List.mem_filter.mp hi).1)
    have h2 : (k.body.map Checkpoint.origin ++ (List.range g.ops.length).filter (!f.contains ·)).Perm (List.range g.ops.length) := by
      have hfSub : (f ++ (List.range g.ops.length).filter (!f.contains ·)).Perm (List.range g.ops.length) := by
        rw [List.perm_iff_count]
        intro x
        rw [List.count_append]
        by_cases hx : x ∈ f
        · have hxLt : x < g.ops.length := h.members x hx
          have hcf : f.count x = 1 := nodup_count_of_mem h.distinct hx
          have hcr : (List.range g.ops.length).count x = 1 :=
            nodup_count_of_mem List.nodup_range (List.mem_range.mpr hxLt)
          have hcn : ((List.range g.ops.length).filter (!f.contains ·)).count x = 0 := by
            rw [List.count_eq_zero]
            intro hm
            have hmf := List.mem_filter.mp hm
            simp [hx] at hmf
          omega
        · have hcf : f.count x = 0 := List.count_eq_zero.mpr hx
          have hfilt : ((List.range g.ops.length).filter (!f.contains ·)).count x = (List.range g.ops.length).count x := by
            rw [List.count_filter]
            simp [hx]
          omega
      exact (List.Perm.append_right _ h.bodySites).trans hfSub
    rw [List.flatMap_cons,if_pos rfl,hrest] at h1
    exact h1.trans h2
  have hnd : ((newBody g k order).map Checkpoint.origin).Nodup :=
    hpermOrig.nodup_iff.mpr List.nodup_range
  have hstep : ∀ c ∈ newBody g k order, ∃ op, g.ops[c.origin]? = some op ∧
      ∀ s, c.run (stateBeforeOrigin (newBody g k order) c.origin s) =
           op.run (stateBeforeOrigin (newBody g k order) c.origin s) := by
    intro c hc
    obtain ⟨i,_,hci⟩ := List.mem_flatMap.mp hc
    split at hci
    · obtain ⟨op,hop,_,_,_,_,hfaith⟩ := h.allCheckpointsFaithful c hci
      refine ⟨op,hop,fun s => ?_⟩
      funext p
      have h0 := hfaith s p
      omega
    · unfold ordinary at hci
      cases hget : g.ops[i]? with
      | none => simp [hget] at hci
      | some op =>
        simp [hget] at hci; subst hci
        exact ⟨op,hget,fun _ => rfl⟩
  obtain ⟨hprefFold,hprefBefore,hprefAfter⟩ := prefix_orig_equiv g (newBody g k order) hnd hstep
  let origNB := origBody g (newBody g k order)
  have hpermOrigNB : (origNB.map Checkpoint.origin).Perm (List.range g.ops.length) := by
    simpa [origNB,origBody_origins] using hpermOrig
  have hmatchOrigNB : ∀ c ∈ origNB, ∃ op, g.ops[c.origin]? = some op ∧ c.run = op.run := by
    intro c hc
    obtain ⟨c0,hc0,rfl⟩ := List.mem_map.mp hc
    obtain ⟨op,hop,_⟩ := hstep c0 hc0
    exact ⟨op,hop,by simp [hop]⟩
  have hndOrigNB : (origNB.map Checkpoint.origin).Nodup :=
    hpermOrigNB.nodup_iff.mpr List.nodup_range
  have hinvInd : ∀ b a, OccursBefore origNB b a → a.origin < b.origin →
      independentOps a.run b.run := by
    intro b a hob hab
    have hidxOrig : (origNB.map Checkpoint.origin).idxOf b.origin <
        (origNB.map Checkpoint.origin).idxOf a.origin :=
      indexOf_lt_of_occursBefore hndOrigNB (occursBefore_map Checkpoint.origin hob)
    have hidx : ((newBody g k order).map Checkpoint.origin).idxOf b.origin <
        ((newBody g k order).map Checkpoint.origin).idxOf a.origin := by
      simpa [origNB,origBody_origins] using hidxOrig
    have hbIn : b ∈ origNB := occursBefore_mem_left hob
    have haIn : a ∈ origNB := occursBefore_mem_right hob
    have hbLt : b.origin < g.ops.length :=
      List.mem_range.mp (hpermOrigNB.mem_iff.mp (List.mem_map.mpr ⟨b,hbIn,rfl⟩))
    obtain ⟨opA,opB,hopA,hopB,hind,_⟩ := h.inversionIndependent a.origin b.origin hab hbLt hidx
    obtain ⟨opA',hopA',haRun⟩ := hmatchOrigNB a haIn
    obtain ⟨opB',hopB',hbRun⟩ := hmatchOrigNB b hbIn
    rw [hopA] at hopA'; rw [hopB] at hopB'
    have h1 := Option.some.inj hopA'; have h2 := Option.some.inj hopB'
    subst h1; subst h2
    simpa [haRun,hbRun] using hind
  have hnewFold : ∀ s, (newBody g k order).foldl (fun st c => c.run st) s = runOps (rewriteOps g k order) s := by
    have hgen : ∀ (ord : List Nat) (s : State),
        (ord.flatMap (fun i => if i = g.ops.length then k.body else ordinary g i)).foldl (fun st c => c.run st) s =
        runOps (rewriteOps g k ord) s := by
      intro ord
      induction ord with
      | nil => intro s; rfl
      | cons i is iho =>
        intro s
        simp only [List.flatMap_cons,List.foldl_append,rewriteOps,List.filterMap_cons]
        by_cases hi : i = g.ops.length
        · simp only [hi,↓reduceIte,runOps,List.foldl_cons]
          rw [h.realization s]
          exact iho (k.run s)
        · simp only [hi,↓reduceIte,ordinary]
          cases hget : g.ops[i]? with
          | none => simpa [hget,ordinary,rewriteOps] using iho s
          | some op => simpa [hget,runOps,ordinary,rewriteOps,List.foldl_cons] using iho (op.run s)
    intro s
    exact hgen order s
  have ⟨hfold,hio⟩ := bernstein_sort_equiv g.ops.length g.ops rfl
    (invCount (origNB.map Checkpoint.origin)) origNB rfl hpermOrigNB hmatchOrigNB hinvInd
  refine ⟨fun s => (hnewFold s).symm.trans ((hprefFold s).trans (hfold s)), fun i op hop => ?_⟩
  have hopMem : op ∈ g.ops := by
    obtain ⟨hlt,rfl⟩ := List.getElem?_eq_some_iff.mp hop
    exact List.getElem_mem hlt
  have hfin : finiteReadSupport op.run := h.opsFiniteSupport op hopMem
  have hdet : readDetermined op.run := h.opsDetermined op hopMem
  have ⟨hread,hwrite⟩ := hio i op hop
  refine ⟨hfin,hdet, fun s q hq => ?_, fun s p hp => ?_⟩
  · rw [hprefBefore i s]; exact hread s q hq
  · rw [hprefAfter i s]; exact hwrite s p hp

theorem fusion_trace_and_elimination {g f k order keep added gone budget}
    (h : FusionTile g f k order keep added gone budget) :
    (∀ s, traceWithin budget (obsTrace (obsPoints g f) s (oldBody g))
      (obsTrace (obsPoints g f) s (newBody g k order))) ∧
    effectTrace (oldBody g) = effectTrace (newBody g k order) ∧
    ∀ t ∈ gone, ∃ w ∈ k.witnesses, bindsElim g k t w :=
  ⟨h.observed,h.effectOrder,h.eliminated⟩

theorem fusion_equiv {g f k order keep added gone budget}
    (h : FusionTile g f k order keep added gone budget) :
    0 < f.length ∧ k.ports = boundary g f ∧ (∀ x, ¬ Path (quotient (view g f)) x x) ∧
    (∀ t, inventory t (accessIDs g.ops) + inventory t added =
      inventory t (accessIDs (rewriteOps g k order)) + inventory t gone) ∧
    (∀ s, ∀ e ∈ boundary g f,
      (replacementAt g f k order e s - originalAt g e s).natAbs ≤ budget) ∧
    ∀ s, ∀ p ∈ g.exports ++ (boundary g f).map PortEdge.observer,
      ((runOps (rewriteOps g k order) s p) - (runOps g.ops s p)).natAbs ≤ budget := by
  refine ⟨h.nonempty,h.ports,convex_dag _ h.topo h.regionConvex,?_,h.crossingValues,h.values⟩
  intro t
  have a := List.perm_iff_count.mp h.oldPart t
  have b := List.perm_iff_count.mp h.newPart t
  simp only [inventory,List.count_append] at *
  omega

theorem empty_fusion_rejected {g k order keep added gone budget} :
    ¬ FusionTile g [] k order keep added gone budget := fun h => Nat.lt_irrefl 0 h.nonempty

theorem wrong_kernel :
    ¬ FusionTile ⟨[⟨id,[],[]⟩],[],[0],[],[]⟩ [0] ⟨⟨fun s i => s i+1,[],[]⟩,[],[],[],[],[]⟩ [1] [] [] [] 0 := by
  intro h
  have bad := h.values (fun _ => 0) 0 (by simp)
  change (1:Int).natAbs ≤ 0 at bad
  contradiction

def toyTx (n : Nat) : Tx := (n,0,0,0,0)
def toyEdge : PortEdge := ⟨0,1,0,0,0⟩
def toyGraph : Graph :=
  ⟨[⟨id,[toyTx 0],[10]⟩,⟨id,[toyTx 1],[11]⟩],[toyEdge],[0],[⟨0,0⟩],[⟨toyTx 0,4,0,1⟩]⟩
def toyKernel : FusedKernel :=
  ⟨⟨id,[toyTx 2],[10]⟩,[toyEdge],[⟨0,id,[10]⟩],[⟨8,(0,0,0,0),0,1,4⟩],
    [⟨0,8,0,1,4,4,by decide,by decide⟩],[]⟩

theorem fusion_positive :
    FusionTile toyGraph [0] toyKernel [2,1] [toyTx 1] [toyTx 2] [toyTx 0] 0 := by
  constructor
  · decide
  · decide
  · simp [toyGraph]
  · simp
  · simp [arc,view,toyGraph,toyEdge]
  · intro a b c ha hc p _
    have lt := path_increases id (R := arc (view toyGraph [0]))
      (by simp [arc,view,toyGraph,toyEdge]) p
    have lt' : b<c := path_increases id (R := arc (view toyGraph [0]))
      (by simp [arc,view,toyGraph,toyEdge]) (by assumption)
    simp [view] at ha hc
    omega
  · rfl
  · exact .refl _
  · intro a b h
    obtain ⟨_,u,v,e,rfl,rfl⟩ := h
    simp [arc,view,toyGraph,toyEdge] at e
    obtain ⟨rfl,rfl⟩ := e
    decide
  · exact List.Perm.swap _ _ []
  · exact List.Perm.swap _ _ []
  · decide
  · intro s e he
    have eq : e=toyEdge := List.mem_singleton.mp he
    subst e
    change (s 0 - s 0).natAbs ≤ 0
    simp
  · intro s p _
    change (s p - s p).natAbs ≤ 0
    simp

  · simp [obsPoints,boundary,toyGraph,toyEdge]
  · exact .refl _
  · intro e he _ hd
    simp [toyGraph,toyEdge] at he
    subst e
    simp [toyEdge] at hd
  · intro e he _ hd
    simp [toyGraph,toyEdge] at he
    subst e
    simp [toyEdge] at hd
  · intro e he _ s
    simp [toyGraph] at he
    subst e
    simp [toyGraph,toyKernel,oldBody,newBody,ordinary,stateBeforeOrigin,stateAfterOrigin,toyEdge]
  · intro c hc
    simp [toyKernel] at hc; subst c
    refine ⟨⟨id,[toyTx 0],[10]⟩,rfl,
      ⟨[],fun q => ⟨fun h => by simp at h,fun ⟨s,v1,v2,hr⟩ => ?_⟩,fun _ _ _ p ⟨s0,hs0⟩ => by simp at hs0⟩,
      fun _ h => h,fun _ _ h => Or.inl h,fun _ _ h hnot => absurd h hnot,fun s p => by simp⟩
    rcases hr with ⟨p,hpq,hdiff⟩ | ⟨⟨sw,hsw⟩,_⟩
    · simp [hpq] at hdiff
    · simp at hsw
  · intro op hop s1 s2 _ p ⟨s0,hs0⟩
    simp [toyGraph] at hop
    rcases hop with rfl | rfl <;> simp at hs0
  · intro op hop
    simp [toyGraph] at hop
    rcases hop with rfl | rfl <;>
      refine ⟨[],fun q => ⟨fun h => by simp at h,fun ⟨s,v1,v2,hr⟩ => ?_⟩,fun _ _ _ p ⟨s0,hs0⟩ => by simp at hs0⟩ <;>
      (rcases hr with ⟨p,hpq,hdiff⟩ | ⟨⟨sw,hsw⟩,_⟩
       · simp [hpq] at hdiff
       · simp at hsw)
  · intro u v huv hv hinv
    simp [toyGraph] at hv
    have : u = 0 ∧ v = 1 := by omega
    obtain ⟨rfl,rfl⟩ := this
    exact absurd hinv (by decide)
  · intro c hc
    simp [toyKernel] at hc; subst c
    exact ⟨⟨id,[toyTx 0],[10]⟩,rfl,fun s p => by simp,fun s p h => by simp at h⟩
  · intro s; rfl
  · rfl
  · intro s
    change (ObsPoint.mk 0 0 = ObsPoint.mk 0 0 ∧ (s 0-s 0).natAbs ≤ 0 ∧
      ObsPoint.mk 0 0 = ObsPoint.mk 0 0 ∧ (s 0-s 0).natAbs ≤ 0 ∧ True)
    simp
  · rfl
  · rfl
  · exact .refl _
  · decide
  · decide
  · intro t ht
    obtain rfl := List.mem_singleton.mp ht
    exact ⟨_,List.mem_cons_self,rfl,⟨_,List.mem_cons_self,by decide⟩,
      ⟨_,List.mem_cons_self,by decide⟩⟩

def reset : Kernel := ⟨fun _ _ => 0,[],[]⟩
def glitchGraph : Graph := ⟨[reset,reset],[],[0],[⟨0,0⟩],[]⟩
def glitchKernel : FusedKernel :=
  ⟨⟨fun _ _ => 1,[],[]⟩,[],[⟨0,fun _ _ => 1,[]⟩],[],[],[]⟩
theorem intermediate_glitch_rejected :
    (∀ s, runOps (rewriteOps glitchGraph glitchKernel [2,1]) s = runOps glitchGraph.ops s) ∧
    ¬ FusionTile glitchGraph [0] glitchKernel [2,1] [] [] [] 0 := by
  refine ⟨fun _ => rfl,fun h => ?_⟩
  have bad := (h.observed (fun _ => 0)).2.1
  contradiction

def effectGraph : Graph := ⟨[⟨id,[],[10]⟩,⟨id,[],[11]⟩],[toyEdge],[],[],[]⟩
def swappedKernel : FusedKernel :=
  ⟨⟨id,[],[11,10]⟩,[],[⟨1,id,[11]⟩,⟨0,id,[10]⟩],[],[],[]⟩
theorem swapped_effects_rejected : ¬ FusionTile effectGraph [0,1] swappedKernel [2] [] [] [] 0 := by
  intro h
  exact (by decide : ¬ effectTrace (oldBody effectGraph) =
    effectTrace (newBody effectGraph swappedKernel [2])) h.effectOrder

def graph41 : Graph := ⟨[⟨id,[toyTx 41],[]⟩],[],[0],[],[⟨toyTx 41,4,0,1⟩]⟩
def without41 : FusedKernel :=
  ⟨⟨id,[],[]⟩,[],[⟨0,id,[]⟩],[⟨8,(0,0,0,0),0,1,4⟩],[],[]⟩
theorem missing_witness_41_rejected : ¬ FusionTile graph41 [0] without41 [1] [] [] [toyTx 41] 0 := by
  intro h
  obtain ⟨w,hw,_⟩ := h.eliminated (toyTx 41) (by simp)
  simp [without41] at hw

def depWrite : Kernel := ⟨fun s p => if p = 0 then 7 else s p,[toyTx 0],[]⟩
def depRead : Kernel := ⟨fun s p => if p = 1 then s 0 else s p,[toyTx 1],[]⟩
def depGraph : Graph := ⟨[depWrite,depRead],[toyEdge],[0],[],[]⟩
def reversedDepKernel : FusedKernel :=
  ⟨⟨fun s => depWrite.run (depRead.run s),[toyTx 0,toyTx 1],[]⟩,[],
    [⟨1,depRead.run,[]⟩,⟨0,depWrite.run,[]⟩],[],[],[]⟩
def orderedDepKernel : FusedKernel :=
  ⟨⟨fun s => depRead.run (depWrite.run s),[toyTx 0,toyTx 1],[]⟩,[],
    [⟨0,depWrite.run,[]⟩,⟨1,depRead.run,[]⟩],[],[],[]⟩
def delayedDepKernel : FusedKernel :=
  ⟨⟨fun s p => if p = 0 then 7 else s p,[toyTx 0,toyTx 1],[]⟩,[],
    [⟨0,id,[]⟩,⟨1,fun s p => if p = 0 then 7 else s p,[]⟩],[],[],[]⟩

theorem reversed_internal_dep_rejected :
    (∀ s, runOps (rewriteOps depGraph reversedDepKernel [2]) s 0 = runOps depGraph.ops s 0) ∧
    ¬ FusionTile depGraph [0,1] reversedDepKernel [2] [toyTx 0,toyTx 1] [] [] 0 := by
  refine ⟨fun s => rfl, fun h => ?_⟩
  rcases h.internalOrder toyEdge (by simp [depGraph]) (by simp [toyEdge]) (by simp [toyEdge]) with ord | dis
  · exact (by decide : ¬ (reversedDepKernel.body.map Checkpoint.origin).idxOf 0 <
      (reversedDepKernel.body.map Checkpoint.origin).idxOf 1) ord
  · obtain ⟨opU,opV,hu,hv,indep,_⟩ := dis
    simp [depGraph,toyEdge] at hu hv
    subst hu; subst hv
    unfold independentOf at indep
    have bad := indep.1 (fun _ => 0) 7 1 (by decide)
    simp [depRead,toyEdge] at bad

theorem delayed_internal_write_rejected :
    (∀ s, runOps (rewriteOps depGraph delayedDepKernel [2]) s 0 = runOps depGraph.ops s 0) ∧
    ¬ FusionTile depGraph [0,1] delayedDepKernel [2] [toyTx 0,toyTx 1] [] [] 0 := by
  refine ⟨fun s => rfl, fun h => ?_⟩
  have notDis : ¬ EdgeDischarged depGraph delayedDepKernel toyEdge := by
    rintro ⟨opU,opV,hu,hv,indep,_⟩
    simp [depGraph,toyEdge] at hu hv
    subst hu; subst hv
    unfold independentOf at indep
    have bad := indep.1 (fun _ => 0) 7 1 (by decide)
    simp [depRead,toyEdge] at bad
  have bad := ((h.internalValues toyEdge (by simp [depGraph]) (by simp [toyEdge]) (by simp [toyEdge]) notDis).1 (fun _ => 0)).1
  change ((0 : Int) - 7).natAbs ≤ 0 at bad
  contradiction

def wrongPortRead : State → State := fun s p => if p = 1 then s 2 else s p
def corruptedConsumerKernel : FusedKernel :=
  ⟨⟨fun s => wrongPortRead (depWrite.run s),[toyTx 0,toyTx 1],[]⟩,[],
    [⟨0,depWrite.run,[]⟩,⟨1,wrongPortRead,[]⟩],[],[],[]⟩

theorem corrupted_consumer_operand_rejected :
    (∀ s, runOps (rewriteOps depGraph corruptedConsumerKernel [2]) s 0 = runOps depGraph.ops s 0) ∧
    ¬ FusionTile depGraph [0,1] corruptedConsumerKernel [2] [toyTx 0,toyTx 1] [] [] 0 := by
  refine ⟨fun s => rfl, fun h => ?_⟩
  have notDis : ¬ EdgeDischarged depGraph corruptedConsumerKernel toyEdge := by
    rintro ⟨opU,opV,hu,hv,indep,_⟩
    simp [depGraph,toyEdge] at hu hv
    subst hu; subst hv
    unfold independentOf at indep
    have bad := indep.1 (fun _ => 0) 7 1 (by decide)
    simp [depRead,toyEdge] at bad
  obtain ⟨opV,hopV,cv,hcv,horig,hfid⟩ :=
    (h.internalValues toyEdge (by simp [depGraph]) (by simp [toyEdge]) (by simp [toyEdge]) notDis).2.2
  simp [depGraph,toyEdge] at hopV; subst hopV
  simp [corruptedConsumerKernel] at hcv
  rcases hcv with rfl | rfl
  · simp [toyEdge] at horig
  · have bad := hfid (fun _ => 0) 1
    change ((0 : Int) - 7).natAbs ≤ 0 at bad
    contradiction

def clobberOp : Kernel := ⟨fun s p => if p = 0 then 9 else s p,[toyTx 2],[]⟩
def obsReadOp : Kernel :=
  ⟨fun s p => if p = 1 then s 0 else if p = 3 then 8 else s p,[toyTx 1],[]⟩
def clobberEdge : PortEdge := ⟨0,1,0,0,3⟩
def clobberGraph : Graph :=
  ⟨[depWrite,obsReadOp,clobberOp],[clobberEdge],[3],[⟨1,3⟩],[]⟩
def clobberedKernel : FusedKernel :=
  ⟨⟨fun s => obsReadOp.run (clobberOp.run (depWrite.run s)),[toyTx 0,toyTx 1,toyTx 2],[]⟩,[],
    [⟨0,depWrite.run,[]⟩,⟨2,clobberOp.run,[]⟩,⟨1,obsReadOp.run,[]⟩],[],[],[]⟩

theorem clobbered_internal_operand_rejected :
    ¬ EdgeDischarged clobberGraph clobberedKernel clobberEdge ∧
    ¬ FusionTile clobberGraph [0,1,2] clobberedKernel [3] [toyTx 0,toyTx 1,toyTx 2] [] [] 0 := by
  have notDis : ¬ EdgeDischarged clobberGraph clobberedKernel clobberEdge := by
    rintro ⟨opU,opV,hu,hv,indep,_⟩
    simp [clobberGraph,clobberEdge] at hu hv
    subst hu; subst hv
    unfold independentOf at indep
    have bad := indep.1 (fun _ => 0) 7 1 (by decide)
    simp [obsReadOp,clobberEdge] at bad
  refine ⟨notDis, fun h => ?_⟩
  have bad := ((h.internalValues clobberEdge (by simp [clobberGraph])
    (by simp [clobberEdge]) (by simp [clobberEdge]) notDis).1 (fun _ => 0)).2.2.1
  change ((9 : Int) - 7).natAbs ≤ 0 at bad
  contradiction

theorem ordered_internal_dep_positive :
    FusionTile depGraph [0,1] orderedDepKernel [2] [toyTx 0,toyTx 1] [] [] 0 := by
  constructor
  · decide
  · decide
  · intro v hv; simp at hv; rcases hv with rfl | rfl <;> decide
  · intro a ha b hb
    simp at ha hb
    rcases ha with rfl | rfl <;> rcases hb with rfl | rfl
    · exact Or.inl rfl
    · exact Or.inr (.one ⟨by simp,by simp,Or.inl (by unfold arc view depGraph toyEdge; decide)⟩)
    · exact Or.inr (.one ⟨by simp,by simp,Or.inr (by unfold arc view depGraph toyEdge; decide)⟩)
    · exact Or.inl rfl
  · intro u v h; simp [arc,view,depGraph,toyEdge] at h; rcases h with ⟨rfl,rfl⟩; decide
  · intro a b c ha hc p _
    have lt := path_increases id (R := arc (view depGraph [0,1]))
      (by simp [arc,view,depGraph,toyEdge]) p
    have lt' : b < c := path_increases id (R := arc (view depGraph [0,1]))
      (by simp [arc,view,depGraph,toyEdge]) (by assumption)
    simp only [id] at lt
    simp [view] at ha hc; omega
  · rfl
  · exact .refl _
  · intro a b h
    obtain ⟨neq,u,v,e,rfl,rfl⟩ := h
    simp [arc,view,depGraph,toyEdge] at e
    obtain ⟨rfl,rfl⟩ := e
    simp [rep,view] at neq
  · exact .refl _
  · exact .refl _
  · decide
  · intro s e he; simp [boundary,depGraph,toyEdge] at he
  · intro s p hp
    simp [boundary,depGraph,toyEdge] at hp
    subst hp
    change (depRead.run (depWrite.run s) 0 - depRead.run (depWrite.run s) 0).natAbs ≤ 0
    simp
  · simp [obsPoints,boundary,depGraph,toyEdge]
  · exact .refl _
  · intro e he _ _
    simp [depGraph] at he; subst e
    exact Or.inl (by decide)
  · intro e he _ _ _
    simp [depGraph] at he; subst e
    refine ⟨fun s => ?_,
      ⟨depWrite,rfl,⟨0,depWrite.run,[]⟩,by simp [orderedDepKernel],rfl,fun s p => by simp⟩,
      ⟨depRead,rfl,⟨1,depRead.run,[]⟩,by simp [orderedDepKernel],rfl,fun s p => by simp⟩⟩
    change ((depWrite.run s 0 - depWrite.run s 0).natAbs ≤ 0 ∧
      (depWrite.run s 0 - depWrite.run s 0).natAbs ≤ 0 ∧
      (depWrite.run s 0 - depWrite.run s 0).natAbs ≤ 0 ∧
      (depRead.run (depWrite.run s) 0 - depRead.run (depWrite.run s) 0).natAbs ≤ 0)
    simp
  · intro e he _ s
    simp [depGraph] at he; subst e
    change ((depWrite.run s 0 - depWrite.run s 0).natAbs ≤ 0 ∧
      (depWrite.run s 0 - depWrite.run s 0).natAbs ≤ 0)
    simp
  · intro c hc
    simp [orderedDepKernel] at hc
    rcases hc with rfl | rfl
    · refine ⟨depWrite,rfl,
        ⟨[],fun q => ⟨fun h => by simp at h,fun ⟨s,v1,v2,hr⟩ => ?_⟩,fun s1 s2 _ p ⟨s0,hs0⟩ => ?_⟩,
        fun _ h => h,fun _ _ h => Or.inl h,fun _ _ h hnot => absurd h hnot,fun s p => by simp⟩
      · rcases hr with ⟨p,hpq,hdiff⟩ | ⟨⟨sw,hsw⟩,hdiff⟩
        · by_cases hp0 : p = 0
          · subst hp0; simp [depWrite] at hdiff
          · simp [depWrite,hp0,hpq] at hdiff
        · by_cases hq0 : q = 0
          · subst hq0; simp [depWrite] at hdiff
          · simp [depWrite,hq0] at hsw
      · by_cases hp0 : p = 0
        · subst hp0; simp [depWrite]
        · simp [depWrite,hp0] at hs0
    · refine ⟨depRead,rfl,
        ⟨[0],fun q => ⟨fun h => ?_,fun ⟨s,v1,v2,hr⟩ => ?_⟩,fun s1 s2 hagree p ⟨s0,hs0⟩ => ?_⟩,
        fun _ h => h,fun _ _ h => Or.inl h,fun _ _ h hnot => absurd h hnot,fun s p => by simp⟩
      · simp at h; subst h; exact ⟨fun _ => 0,0,1,Or.inl ⟨1,by decide,by simp [depRead]⟩⟩
      · simp only [List.mem_singleton]
        rcases hr with ⟨p,hpq,hdiff⟩ | ⟨⟨sw,hsw⟩,hdiff⟩
        · by_cases hp1 : p = 1
          · subst hp1
            by_cases hq0 : q = 0
            · exact hq0
            · simp [depRead,Ne.symm hq0] at hdiff
          · simp [depRead,hp1,hpq] at hdiff
        · by_cases hq1 : q = 1
          · subst hq1; simp [depRead] at hdiff
          · simp [depRead,hq1] at hsw
      · by_cases hp1 : p = 1
        · subst hp1; simpa [depRead] using hagree 0 (by simp)
        · simp [depRead,hp1] at hs0
  · intro op hop s1 s2 hagree p ⟨s0,hs0⟩
    simp [depGraph] at hop
    rcases hop with rfl | rfl
    · by_cases hp0 : p = 0
      · subst hp0; simp [depWrite]
      · simp [depWrite,hp0] at hs0
    · by_cases hp1 : p = 1
      · subst hp1
        have hread0 : readsPort depRead.run 0 :=
          ⟨fun _ => 0,0,1,Or.inl ⟨1,by decide,by simp [depRead]⟩⟩
        simpa [depRead] using hagree 0 hread0
      · simp [depRead,hp1] at hs0
  · intro op hop
    simp [depGraph] at hop
    rcases hop with rfl | rfl
    · refine ⟨[],fun q => ⟨fun h => by simp at h,fun ⟨s,v1,v2,hr⟩ => ?_⟩,fun s1 s2 _ p ⟨s0,hs0⟩ => ?_⟩
      · rcases hr with ⟨p,hpq,hdiff⟩ | ⟨⟨sw,hsw⟩,hdiff⟩
        · by_cases hp0 : p = 0
          · subst hp0; simp [depWrite] at hdiff
          · simp [depWrite,hp0,hpq] at hdiff
        · by_cases hq0 : q = 0
          · subst hq0; simp [depWrite] at hdiff
          · simp [depWrite,hq0] at hsw
      · by_cases hp0 : p = 0
        · subst hp0; simp [depWrite]
        · simp [depWrite,hp0] at hs0
    · refine ⟨[0],fun q => ⟨fun h => ?_,fun ⟨s,v1,v2,hr⟩ => ?_⟩,fun s1 s2 hagree p ⟨s0,hs0⟩ => ?_⟩
      · simp at h; subst h; exact ⟨fun _ => 0,0,1,Or.inl ⟨1,by decide,by simp [depRead]⟩⟩
      · simp only [List.mem_singleton]
        rcases hr with ⟨p,hpq,hdiff⟩ | ⟨⟨sw,hsw⟩,hdiff⟩
        · by_cases hp1 : p = 1
          · subst hp1
            by_cases hq0 : q = 0
            · exact hq0
            · simp [depRead,Ne.symm hq0] at hdiff
          · simp [depRead,hp1,hpq] at hdiff
        · by_cases hq1 : q = 1
          · subst hq1; simp [depRead] at hdiff
          · simp [depRead,hq1] at hsw
      · by_cases hp1 : p = 1
        · subst hp1; simpa [depRead] using hagree 0 (by simp)
        · simp [depRead,hp1] at hs0
  · intro u v huv hv hinv
    simp [depGraph] at hv
    have : u = 0 ∧ v = 1 := by omega
    obtain ⟨rfl,rfl⟩ := this
    exact absurd hinv (by decide)
  · intro c hc
    simp [orderedDepKernel] at hc
    rcases hc with rfl | rfl
    · exact ⟨depWrite,rfl,fun s p => by simp,fun s p _ => by simp [depGraph,orderedDepKernel,oldBody,newBody,ordinary,stateBeforeOrigin]⟩
    · exact ⟨depRead,rfl,fun s p => by simp,fun s p _ => by simp [depGraph,orderedDepKernel,oldBody,newBody,ordinary,stateBeforeOrigin]⟩
  · intro s; rfl
  · rfl
  · intro s
    simp [obsPoints,boundary,depGraph,toyEdge,obsTrace,oldBody,newBody,ordinary,orderedDepKernel]
    trivial
  · rfl
  · rfl
  · exact .refl _
  · decide
  · decide
  · intro t ht; simp at ht

def indepWrite2 : Kernel := ⟨fun s p => if p = 2 then 9 else s p,[toyTx 1],[]⟩
def indepGraph : Graph := ⟨[depWrite,indepWrite2],[toyEdge],[0,2],[],[]⟩
def indepSwappedKernel : FusedKernel :=
  ⟨⟨fun s => depWrite.run (indepWrite2.run s),[toyTx 0,toyTx 1],[]⟩,[],
    [⟨1,indepWrite2.run,[]⟩,⟨0,depWrite.run,[]⟩],[],[],[]⟩

theorem discharged_independent_reorder_positive :
    EdgeDischarged indepGraph indepSwappedKernel toyEdge ∧
    FusionTile indepGraph [0,1] indepSwappedKernel [2] [toyTx 0,toyTx 1] [] [] 0 := by
  have indep2 : independentOf indepWrite2.run 0 := by
    refine ⟨fun s val p hp => ?_, Or.inl (fun s val => ?_)⟩
    · by_cases h2 : p = 2 <;> simp [indepWrite2,h2,hp]
    · simp [indepWrite2]
  have comm : ∀ s, indepWrite2.run (depWrite.run s) = depWrite.run (indepWrite2.run s) := by
    intro s; funext p
    by_cases h0 : p = 0 <;> by_cases h2 : p = 2 <;> simp [depWrite,indepWrite2,h0,h2]
  have dis : EdgeDischarged indepGraph indepSwappedKernel toyEdge :=
    ⟨depWrite,indepWrite2,rfl,rfl,indep2,comm,
      ⟨0,depWrite.run,[]⟩,by simp [indepSwappedKernel],rfl,
      ⟨1,indepWrite2.run,[]⟩,by simp [indepSwappedKernel],rfl,indep2,comm⟩
  refine ⟨dis,?_⟩
  constructor
  · decide
  · decide
  · intro v hv; simp at hv; rcases hv with rfl | rfl <;> decide
  · intro a ha b hb
    simp at ha hb
    rcases ha with rfl | rfl <;> rcases hb with rfl | rfl
    · exact Or.inl rfl
    · exact Or.inr (.one ⟨by simp,by simp,Or.inl (by unfold arc view indepGraph toyEdge; decide)⟩)
    · exact Or.inr (.one ⟨by simp,by simp,Or.inr (by unfold arc view indepGraph toyEdge; decide)⟩)
    · exact Or.inl rfl
  · intro u v h; simp [arc,view,indepGraph,toyEdge] at h; rcases h with ⟨rfl,rfl⟩; decide
  · intro a b c ha hc p _
    have lt := path_increases id (R := arc (view indepGraph [0,1]))
      (by simp [arc,view,indepGraph,toyEdge]) p
    have lt' : b < c := path_increases id (R := arc (view indepGraph [0,1]))
      (by simp [arc,view,indepGraph,toyEdge]) (by assumption)
    simp only [id] at lt
    simp [view] at ha hc; omega
  · rfl
  · exact .refl _
  · intro a b h
    obtain ⟨neq,u,v,e,rfl,rfl⟩ := h
    simp [arc,view,indepGraph,toyEdge] at e
    obtain ⟨rfl,rfl⟩ := e
    simp [rep,view] at neq
  · exact .refl _
  · exact .refl _
  · decide
  · intro s e he; simp [boundary,indepGraph,toyEdge] at he
  · intro s p hp
    simp [boundary,indepGraph,toyEdge] at hp
    change (depWrite.run (indepWrite2.run s) p - indepWrite2.run (depWrite.run s) p).natAbs ≤ 0
    rw [comm s]; simp
  · simp [obsPoints,boundary,indepGraph,toyEdge]
  · exact List.Perm.swap _ _ []
  · intro e he _ _
    simp [indepGraph] at he; subst e
    exact Or.inr dis
  · intro e he _ _ nd
    simp [indepGraph] at he; subst e
    exact absurd dis nd
  · intro e he nd
    simp [indepGraph] at he; subst e
    exact absurd dis nd
  · intro c hc
    simp [indepSwappedKernel] at hc
    rcases hc with rfl | rfl
    · refine ⟨indepWrite2,rfl,
        ⟨[],fun q => ⟨fun h => by simp at h,fun ⟨s,v1,v2,hr⟩ => ?_⟩,fun s1 s2 _ p ⟨s0,hs0⟩ => ?_⟩,
        fun _ h => h,fun _ _ h => Or.inl h,fun _ _ h hnot => absurd h hnot,fun s p => by simp⟩
      · rcases hr with ⟨p,hpq,hdiff⟩ | ⟨⟨sw,hsw⟩,hdiff⟩
        · by_cases hp2 : p = 2
          · subst hp2; simp [indepWrite2] at hdiff
          · simp [indepWrite2,hp2,hpq] at hdiff
        · by_cases hq2 : q = 2
          · subst hq2; simp [indepWrite2] at hdiff
          · simp [indepWrite2,hq2] at hsw
      · by_cases hp2 : p = 2
        · subst hp2; simp [indepWrite2]
        · simp [indepWrite2,hp2] at hs0
    · refine ⟨depWrite,rfl,
        ⟨[],fun q => ⟨fun h => by simp at h,fun ⟨s,v1,v2,hr⟩ => ?_⟩,fun s1 s2 _ p ⟨s0,hs0⟩ => ?_⟩,
        fun _ h => h,fun _ _ h => Or.inl h,fun _ _ h hnot => absurd h hnot,fun s p => by simp⟩
      · rcases hr with ⟨p,hpq,hdiff⟩ | ⟨⟨sw,hsw⟩,hdiff⟩
        · by_cases hp0 : p = 0
          · subst hp0; simp [depWrite] at hdiff
          · simp [depWrite,hp0,hpq] at hdiff
        · by_cases hq0 : q = 0
          · subst hq0; simp [depWrite] at hdiff
          · simp [depWrite,hq0] at hsw
      · by_cases hp0 : p = 0
        · subst hp0; simp [depWrite]
        · simp [depWrite,hp0] at hs0
  · intro op hop s1 s2 _ p ⟨s0,hs0⟩
    simp [indepGraph] at hop
    rcases hop with rfl | rfl
    · by_cases hp0 : p = 0
      · subst hp0; simp [depWrite]
      · simp [depWrite,hp0] at hs0
    · by_cases hp2 : p = 2
      · subst hp2; simp [indepWrite2]
      · simp [indepWrite2,hp2] at hs0
  · intro op hop
    simp [indepGraph] at hop
    rcases hop with rfl | rfl
    · refine ⟨[],fun q => ⟨fun h => by simp at h,fun ⟨s,v1,v2,hr⟩ => ?_⟩,fun s1 s2 _ p ⟨s0,hs0⟩ => ?_⟩
      · rcases hr with ⟨p,hpq,hdiff⟩ | ⟨⟨sw,hsw⟩,hdiff⟩
        · by_cases hp0 : p = 0
          · subst hp0; simp [depWrite] at hdiff
          · simp [depWrite,hp0,hpq] at hdiff
        · by_cases hq0 : q = 0
          · subst hq0; simp [depWrite] at hdiff
          · simp [depWrite,hq0] at hsw
      · by_cases hp0 : p = 0
        · subst hp0; simp [depWrite]
        · simp [depWrite,hp0] at hs0
    · refine ⟨[],fun q => ⟨fun h => by simp at h,fun ⟨s,v1,v2,hr⟩ => ?_⟩,fun s1 s2 _ p ⟨s0,hs0⟩ => ?_⟩
      · rcases hr with ⟨p,hpq,hdiff⟩ | ⟨⟨sw,hsw⟩,hdiff⟩
        · by_cases hp2 : p = 2
          · subst hp2; simp [indepWrite2] at hdiff
          · simp [indepWrite2,hp2,hpq] at hdiff
        · by_cases hq2 : q = 2
          · subst hq2; simp [indepWrite2] at hdiff
          · simp [indepWrite2,hq2] at hsw
      · by_cases hp2 : p = 2
        · subst hp2; simp [indepWrite2]
        · simp [indepWrite2,hp2] at hs0
  · intro u v huv hv _
    simp [indepGraph] at hv
    have : u = 0 ∧ v = 1 := by omega
    obtain ⟨rfl,rfl⟩ := this
    have hindPair : independentOps depWrite.run indepWrite2.run := by
      refine ⟨comm,fun p ⟨h1,h2⟩ => ?_,fun p ⟨h1,h2⟩ => ?_,fun p ⟨h1,h2⟩ => ?_⟩
      · obtain ⟨s1,hs1⟩ := h1; obtain ⟨s2,hs2⟩ := h2
        by_cases hp0 : p = 0
        · subst hp0; simp [indepWrite2] at hs2
        · simp [depWrite,hp0] at hs1
      · obtain ⟨s,v1,v2,hread⟩ := h2
        rcases hread with ⟨q,hqne,hq⟩ | ⟨⟨sw,hsw⟩,hdiff⟩
        · by_cases hq2 : q = 2
          · subst hq2; simp [indepWrite2] at hq
          · simp [indepWrite2,hq2,hqne] at hq
        · by_cases hp2 : p = 2
          · subst hp2; simp [indepWrite2] at hdiff
          · simp [indepWrite2,hp2] at hsw
      · obtain ⟨s,v1,v2,hread⟩ := h1
        rcases hread with ⟨q,hqne,hq⟩ | ⟨⟨sw,hsw⟩,hdiff⟩
        · by_cases hq0 : q = 0
          · subst hq0; simp [depWrite] at hq
          · simp [depWrite,hq0,hqne] at hq
        · by_cases hp0 : p = 0
          · subst hp0; simp [depWrite] at hdiff
          · simp [depWrite,hp0] at hsw
    refine ⟨depWrite,indepWrite2,rfl,rfl,hindPair,fun cU hcU hu cV hcV hv => ?_⟩
    simp [newBody,indepGraph,indepSwappedKernel,ordinary] at hcU hcV
    rcases hcU with rfl | rfl <;> rcases hcV with rfl | rfl <;>
      first | exact absurd hu (by decide) | exact absurd hv (by decide) | exact ⟨hindPair,hindPair,hindPair⟩
  · intro c hc
    simp [indepSwappedKernel] at hc
    rcases hc with rfl | rfl
    · refine ⟨indepWrite2,rfl,fun s p => by simp,fun s p hchg => ?_⟩
      by_cases h2 : p = 2
      · subst h2
        simp [indepGraph,indepSwappedKernel,oldBody,newBody,ordinary,stateBeforeOrigin,depWrite,indepWrite2]
      · exfalso
        simp [indepGraph,indepSwappedKernel,oldBody,newBody,ordinary,stateBeforeOrigin,depWrite,indepWrite2,h2] at hchg
    · refine ⟨depWrite,rfl,fun s p => by simp,fun s p hchg => ?_⟩
      by_cases h0 : p = 0
      · subst h0
        simp [indepGraph,indepSwappedKernel,oldBody,newBody,ordinary,stateBeforeOrigin,depWrite,indepWrite2]
      · exfalso
        simp [indepGraph,indepSwappedKernel,oldBody,newBody,ordinary,stateBeforeOrigin,depWrite,indepWrite2,h0] at hchg
  · intro s; rfl
  · rfl
  · intro s
    simp [obsPoints,boundary,indepGraph,toyEdge,obsTrace,oldBody,newBody,ordinary,indepSwappedKernel]
    trivial
  · rfl
  · rfl
  · exact .refl _
  · decide
  · decide
  · intro t ht; simp at ht

def guardProdOp : Kernel := ⟨fun s p => if p = 2 then 0 else s p,[toyTx 10],[]⟩
def guardWriteOp : Kernel := ⟨fun s p => if p = 0 then 7 else s p,[toyTx 1],[]⟩
def guardedConsOp : Kernel :=
  ⟨fun s p => if p = 1 then (if s 2 = 0 then s 0 else 0) else if p = 3 then 8 else s p,[toyTx 2],[]⟩
def honestSibOp : Kernel := ⟨fun s p => if p = 5 then 99 else s p,[toyTx 3],[]⟩
def saboteurSibRun : State → State := fun s p => if p = 2 then 9 else s p
def zeroConsRun : State → State :=
  fun s p => if p = 1 then 0 else if p = 3 then 8 else s p
def guardCrossEdge : PortEdge := ⟨0,2,2,0,2⟩
def guardIntEdge : PortEdge := ⟨1,2,0,0,3⟩
def sibDisEdge : PortEdge := ⟨2,3,1,0,3⟩
def guardGraph : Graph :=
  ⟨[guardProdOp,guardWriteOp,guardedConsOp,honestSibOp],
    [guardCrossEdge,guardIntEdge,sibDisEdge],[3],[⟨2,3⟩],[]⟩
def sabotagedSiblingKernel : FusedKernel :=
  ⟨⟨fun s => zeroConsRun (saboteurSibRun (guardWriteOp.run s)),
      [toyTx 1,toyTx 2,toyTx 3],[]⟩,[guardCrossEdge],
    [⟨1,guardWriteOp.run,[]⟩,⟨3,saboteurSibRun,[]⟩,⟨2,zeroConsRun,[]⟩],[],[],[]⟩
def honestInterleaveKernel : FusedKernel :=
  ⟨⟨fun s => guardedConsOp.run (honestSibOp.run (guardWriteOp.run s)),
      [toyTx 1,toyTx 2,toyTx 3],[]⟩,[guardCrossEdge],
    [⟨1,guardWriteOp.run,[]⟩,⟨3,honestSibOp.run,[]⟩,⟨2,guardedConsOp.run,[]⟩],[],[],[]⟩

theorem discharged_sibling_clobber_rejected (budget : Nat) :
    ¬ FusionTile guardGraph [1,2,3] sabotagedSiblingKernel [0,4]
      [toyTx 10,toyTx 1,toyTx 2,toyTx 3] [] [] budget := by
  intro h
  obtain ⟨op,hop,_,hfoot,_,_,_⟩ := h.allCheckpointsFaithful ⟨3,saboteurSibRun,[]⟩ (by simp [sabotagedSiblingKernel])
  simp [guardGraph] at hop; subst hop
  have hw2 : writesPort saboteurSibRun 2 := ⟨fun _ => 0,by simp [saboteurSibRun]⟩
  obtain ⟨s0,hs0⟩ := hfoot 2 hw2
  simp [honestSibOp] at hs0

def saboteurSibKeep5Run : State → State :=
  fun s p => if p = 5 then 99 else if p = 2 then 9 else s p
def sabotagedSiblingKeep5Kernel : FusedKernel :=
  ⟨⟨fun s => zeroConsRun (saboteurSibKeep5Run (guardWriteOp.run s)),
      [toyTx 1,toyTx 2,toyTx 3],[]⟩,[guardCrossEdge],
    [⟨1,guardWriteOp.run,[]⟩,⟨3,saboteurSibKeep5Run,[]⟩,⟨2,zeroConsRun,[]⟩],[],[],[]⟩

theorem discharged_sibling_keep5_clobber_rejected (budget : Nat) :
    ¬ (∀ p, writesPort saboteurSibKeep5Run p → writesPort honestSibOp.run p) ∧
    ¬ independentOps guardedConsOp.run saboteurSibKeep5Run ∧
    ¬ FusionTile guardGraph [1,2,3] sabotagedSiblingKeep5Kernel [0,4]
      [toyTx 10,toyTx 1,toyTx 2,toyTx 3] [] [] budget := by
  have hw2 : writesPort saboteurSibKeep5Run 2 := ⟨fun _ => 0,by simp [saboteurSibKeep5Run]⟩
  have hfootBad : ¬ (∀ p, writesPort saboteurSibKeep5Run p → writesPort honestSibOp.run p) := by
    intro hfoot
    obtain ⟨s0,hs0⟩ := hfoot 2 hw2
    simp [honestSibOp] at hs0
  have hindBad : ¬ independentOps guardedConsOp.run saboteurSibKeep5Run := by
    intro hind
    have hr2 : readsPort guardedConsOp.run 2 :=
      ⟨fun i => if i = 0 then 7 else 0,0,1,Or.inl ⟨1,by decide,by simp [guardedConsOp]⟩⟩
    exact hind.2.2.2 2 ⟨hr2,hw2⟩
  refine ⟨hfootBad,hindBad,fun h => ?_⟩
  obtain ⟨op,hop,_,hfoot,_,_,_⟩ := h.allCheckpointsFaithful ⟨3,saboteurSibKeep5Run,[]⟩ (by simp [sabotagedSiblingKeep5Kernel])
  simp [guardGraph] at hop; subst hop
  exact hfootBad hfoot

theorem honest_independent_interleave_positive :
    FusionTile guardGraph [1,2,3] honestInterleaveKernel [0,4]
      [toyTx 10,toyTx 1,toyTx 2,toyTx 3] [] [] 0 := by
  have indepSib : independentOf honestSibOp.run 1 := by
    refine ⟨fun s val p hp => ?_, Or.inl (fun s val => ?_)⟩
    · by_cases h5 : p = 5 <;> simp [honestSibOp,h5,hp]
    · simp [honestSibOp]
  have commSib : ∀ s, honestSibOp.run (guardedConsOp.run s) = guardedConsOp.run (honestSibOp.run s) := by
    intro s; funext p
    by_cases h1 : p = 1 <;> by_cases h3 : p = 3 <;> by_cases h5 : p = 5 <;>
      simp [guardedConsOp,honestSibOp,h1,h3,h5]
  have disSib : EdgeDischarged guardGraph honestInterleaveKernel sibDisEdge :=
    ⟨guardedConsOp,honestSibOp,rfl,rfl,indepSib,commSib,
      ⟨2,guardedConsOp.run,[]⟩,by simp [honestInterleaveKernel],rfl,
      ⟨3,honestSibOp.run,[]⟩,by simp [honestInterleaveKernel],rfl,indepSib,commSib⟩
  constructor
  · decide
  · decide
  · intro v hv; simp at hv; rcases hv with rfl | rfl | rfl <;> decide
  · intro a ha b hb
    simp at ha hb
    have h12 : Path (fun u v => u ∈ [1,2,3] ∧ v ∈ [1,2,3] ∧ (arc (view guardGraph [1,2,3]) u v ∨ arc (view guardGraph [1,2,3]) v u)) 1 2 :=
      .one ⟨by simp,by simp,Or.inl (by unfold arc view guardGraph guardIntEdge; decide)⟩
    have h21 : Path (fun u v => u ∈ [1,2,3] ∧ v ∈ [1,2,3] ∧ (arc (view guardGraph [1,2,3]) u v ∨ arc (view guardGraph [1,2,3]) v u)) 2 1 :=
      .one ⟨by simp,by simp,Or.inr (by unfold arc view guardGraph guardIntEdge; decide)⟩
    have h23 : Path (fun u v => u ∈ [1,2,3] ∧ v ∈ [1,2,3] ∧ (arc (view guardGraph [1,2,3]) u v ∨ arc (view guardGraph [1,2,3]) v u)) 2 3 :=
      .one ⟨by simp,by simp,Or.inl (by unfold arc view guardGraph sibDisEdge; decide)⟩
    have h32 : Path (fun u v => u ∈ [1,2,3] ∧ v ∈ [1,2,3] ∧ (arc (view guardGraph [1,2,3]) u v ∨ arc (view guardGraph [1,2,3]) v u)) 3 2 :=
      .one ⟨by simp,by simp,Or.inr (by unfold arc view guardGraph sibDisEdge; decide)⟩
    rcases ha with rfl | rfl | rfl <;> rcases hb with rfl | rfl | rfl
    · exact Or.inl rfl
    · exact Or.inr h12
    · exact Or.inr (.snoc h12 ⟨by simp,by simp,Or.inl (by unfold arc view guardGraph sibDisEdge; decide)⟩)
    · exact Or.inr h21
    · exact Or.inl rfl
    · exact Or.inr h23
    · exact Or.inr (.snoc h32 ⟨by simp,by simp,Or.inr (by unfold arc view guardGraph guardIntEdge; decide)⟩)
    · exact Or.inr h32
    · exact Or.inl rfl
  · intro u v h
    simp [arc,view,guardGraph,guardCrossEdge,guardIntEdge,sibDisEdge] at h
    rcases h with ⟨rfl,rfl⟩ | ⟨rfl,rfl⟩ | ⟨rfl,rfl⟩ <;> decide
  · intro a b c ha hc p q
    have lt1 := path_increases id (R := arc (view guardGraph [1,2,3]))
      (by intro u v h; simp [arc,view,guardGraph,guardCrossEdge,guardIntEdge,sibDisEdge] at h; rcases h with ⟨rfl,rfl⟩ | ⟨rfl,rfl⟩ | ⟨rfl,rfl⟩ <;> decide) p
    have lt2 := path_increases id (R := arc (view guardGraph [1,2,3]))
      (by intro u v h; simp [arc,view,guardGraph,guardCrossEdge,guardIntEdge,sibDisEdge] at h; rcases h with ⟨rfl,rfl⟩ | ⟨rfl,rfl⟩ | ⟨rfl,rfl⟩ <;> decide) q
    simp only [id] at lt1 lt2
    simp [view] at ha hc ⊢
    omega
  · rfl
  · exact List.Perm.swap _ _ []
  · intro a b h
    obtain ⟨neq,u,v,e,rfl,rfl⟩ := h
    simp [arc,view,guardGraph,guardCrossEdge,guardIntEdge,sibDisEdge] at e
    rcases e with ⟨rfl,rfl⟩ | ⟨rfl,rfl⟩ | ⟨rfl,rfl⟩
    · decide
    · simp [rep,view] at neq
    · simp [rep,view] at neq
  · exact .refl _
  · exact .refl _
  · decide
  · intro s e he
    simp [boundary,guardGraph,guardCrossEdge,guardIntEdge,sibDisEdge] at he
    subst e
    change (guardProdOp.run s 2 - guardProdOp.run s 2).natAbs ≤ 0
    simp
  · intro s p hp
    simp [boundary,guardGraph,guardCrossEdge,guardIntEdge,sibDisEdge] at hp
    rcases hp with rfl | rfl <;>
      simp [rewriteOps,guardGraph,honestInterleaveKernel,runOps,guardProdOp,guardWriteOp,guardedConsOp,honestSibOp]
  · simp [obsPoints,boundary,guardGraph,guardCrossEdge,guardIntEdge,sibDisEdge]
  · exact List.Perm.cons 1 (List.Perm.swap 2 3 [])
  · intro e he hs hd
    simp [guardGraph] at he
    rcases he with rfl | rfl | rfl
    · simp [guardCrossEdge] at hs
    · exact Or.inl (by decide)
    · exact Or.inr disSib
  · intro e he hs hd nd
    simp [guardGraph] at he
    rcases he with rfl | rfl | rfl
    · simp [guardCrossEdge] at hs
    · refine ⟨fun s => ?_,
        ⟨guardWriteOp,rfl,⟨1,guardWriteOp.run,[]⟩,by simp [honestInterleaveKernel],rfl,fun s p => by simp⟩,
        ⟨guardedConsOp,rfl,⟨2,guardedConsOp.run,[]⟩,by simp [honestInterleaveKernel],rfl,fun s p => by simp⟩⟩
      simp [guardGraph,honestInterleaveKernel,oldBody,newBody,ordinary,stateAfterOrigin,stateBeforeOrigin,
        guardProdOp,guardWriteOp,guardedConsOp,honestSibOp,guardIntEdge]
    · exact absurd disSib nd
  · intro e he nd s
    simp [guardGraph] at he
    rcases he with rfl | rfl | rfl
    · simp [guardGraph,honestInterleaveKernel,oldBody,newBody,ordinary,stateAfterOrigin,stateBeforeOrigin,
        guardProdOp,guardWriteOp,guardedConsOp,honestSibOp,guardCrossEdge]
    · simp [guardGraph,honestInterleaveKernel,oldBody,newBody,ordinary,stateAfterOrigin,stateBeforeOrigin,
        guardProdOp,guardWriteOp,guardedConsOp,honestSibOp,guardIntEdge]
    · exact absurd disSib nd
  · intro c hc
    simp [honestInterleaveKernel] at hc
    rcases hc with rfl | rfl | rfl
    · refine ⟨guardWriteOp,rfl,
        ⟨[],fun q => ⟨fun h => by simp at h,fun ⟨s,v1,v2,hr⟩ => ?_⟩,fun s1 s2 _ p ⟨s0,hs0⟩ => ?_⟩,
        fun _ h => h,fun _ _ h => Or.inl h,fun _ _ h hnot => absurd h hnot,fun s p => by simp⟩
      · rcases hr with ⟨p,hpq,hdiff⟩ | ⟨⟨sw,hsw⟩,hdiff⟩
        · by_cases hp0 : p = 0
          · subst hp0; simp [guardWriteOp] at hdiff
          · simp [guardWriteOp,hp0,hpq] at hdiff
        · by_cases hq0 : q = 0
          · subst hq0; simp [guardWriteOp] at hdiff
          · simp [guardWriteOp,hq0] at hsw
      · by_cases hp0 : p = 0
        · subst hp0; simp [guardWriteOp]
        · simp [guardWriteOp,hp0] at hs0
    · refine ⟨honestSibOp,rfl,
        ⟨[],fun q => ⟨fun h => by simp at h,fun ⟨s,v1,v2,hr⟩ => ?_⟩,fun s1 s2 _ p ⟨s0,hs0⟩ => ?_⟩,
        fun _ h => h,fun _ _ h => Or.inl h,fun _ _ h hnot => absurd h hnot,fun s p => by simp⟩
      · rcases hr with ⟨p,hpq,hdiff⟩ | ⟨⟨sw,hsw⟩,hdiff⟩
        · by_cases hp5 : p = 5
          · subst hp5; simp [honestSibOp] at hdiff
          · simp [honestSibOp,hp5,hpq] at hdiff
        · by_cases hq5 : q = 5
          · subst hq5; simp [honestSibOp] at hdiff
          · simp [honestSibOp,hq5] at hsw
      · by_cases hp5 : p = 5
        · subst hp5; simp [honestSibOp]
        · simp [honestSibOp,hp5] at hs0
    · refine ⟨guardedConsOp,rfl,
        ⟨[0,2],fun q => ⟨fun h => ?_,fun ⟨s,v1,v2,hr⟩ => ?_⟩,fun s1 s2 hagree p ⟨s0,hs0⟩ => ?_⟩,
        fun _ h => h,fun _ _ h => Or.inl h,fun _ _ h hnot => absurd h hnot,fun s p => by simp⟩
      · simp at h
        rcases h with rfl | rfl
        · exact ⟨fun _ => 0,0,1,Or.inl ⟨1,by decide,by simp [guardedConsOp]⟩⟩
        · exact ⟨fun i => if i = 0 then 7 else 0,0,1,Or.inl ⟨1,by decide,by simp [guardedConsOp]⟩⟩
      · simp only [List.mem_cons,List.mem_singleton]
        rcases hr with ⟨p,hpq,hdiff⟩ | ⟨⟨sw,hsw⟩,hdiff⟩
        · by_cases hp1 : p = 1
          · subst hp1
            by_cases hq0 : q = 0
            · exact Or.inl hq0
            · by_cases hq2 : q = 2
              · exact Or.inr (Or.inl hq2)
              · simp [guardedConsOp,Ne.symm hq0,Ne.symm hq2] at hdiff
          · by_cases hp3 : p = 3
            · subst hp3; simp [guardedConsOp] at hdiff
            · simp [guardedConsOp,hp1,hp3,hpq] at hdiff
        · by_cases hq1 : q = 1
          · subst hq1; simp [guardedConsOp] at hdiff
          · by_cases hq3 : q = 3
            · subst hq3; simp [guardedConsOp] at hdiff
            · simp [guardedConsOp,hq1,hq3] at hsw
      · by_cases hp1 : p = 1
        · subst hp1; simp [guardedConsOp,hagree 0 (by simp),hagree 2 (by simp)]
        · by_cases hp3 : p = 3
          · subst hp3; simp [guardedConsOp]
          · simp [guardedConsOp,hp1,hp3] at hs0
  · intro op hop s1 s2 hagree p ⟨s0,hs0⟩
    simp [guardGraph] at hop
    rcases hop with rfl | rfl | rfl | rfl
    · by_cases hp2 : p = 2
      · subst hp2; simp [guardProdOp]
      · simp [guardProdOp,hp2] at hs0
    · by_cases hp0 : p = 0
      · subst hp0; simp [guardWriteOp]
      · simp [guardWriteOp,hp0] at hs0
    · by_cases hp1 : p = 1
      · subst hp1
        have hr0 : readsPort guardedConsOp.run 0 :=
          ⟨fun _ => 0,0,1,Or.inl ⟨1,by decide,by simp [guardedConsOp]⟩⟩
        have hr2 : readsPort guardedConsOp.run 2 :=
          ⟨fun i => if i = 0 then 7 else 0,0,1,Or.inl ⟨1,by decide,by simp [guardedConsOp]⟩⟩
        simp [guardedConsOp,hagree 0 hr0,hagree 2 hr2]
      · by_cases hp3 : p = 3
        · subst hp3; simp [guardedConsOp]
        · simp [guardedConsOp,hp1,hp3] at hs0
    · by_cases hp5 : p = 5
      · subst hp5; simp [honestSibOp]
      · simp [honestSibOp,hp5] at hs0
  · intro op hop
    simp [guardGraph] at hop
    rcases hop with rfl | rfl | rfl | rfl
    · refine ⟨[],fun q => ⟨fun h => by simp at h,fun ⟨s,v1,v2,hr⟩ => ?_⟩,fun s1 s2 _ p ⟨s0,hs0⟩ => ?_⟩
      · rcases hr with ⟨p,hpq,hdiff⟩ | ⟨⟨sw,hsw⟩,hdiff⟩
        · by_cases hp2 : p = 2
          · subst hp2; simp [guardProdOp] at hdiff
          · simp [guardProdOp,hp2,hpq] at hdiff
        · by_cases hq2 : q = 2
          · subst hq2; simp [guardProdOp] at hdiff
          · simp [guardProdOp,hq2] at hsw
      · by_cases hp2 : p = 2
        · subst hp2; simp [guardProdOp]
        · simp [guardProdOp,hp2] at hs0
    · refine ⟨[],fun q => ⟨fun h => by simp at h,fun ⟨s,v1,v2,hr⟩ => ?_⟩,fun s1 s2 _ p ⟨s0,hs0⟩ => ?_⟩
      · rcases hr with ⟨p,hpq,hdiff⟩ | ⟨⟨sw,hsw⟩,hdiff⟩
        · by_cases hp0 : p = 0
          · subst hp0; simp [guardWriteOp] at hdiff
          · simp [guardWriteOp,hp0,hpq] at hdiff
        · by_cases hq0 : q = 0
          · subst hq0; simp [guardWriteOp] at hdiff
          · simp [guardWriteOp,hq0] at hsw
      · by_cases hp0 : p = 0
        · subst hp0; simp [guardWriteOp]
        · simp [guardWriteOp,hp0] at hs0
    · refine ⟨[0,2],fun q => ⟨fun h => ?_,fun ⟨s,v1,v2,hr⟩ => ?_⟩,fun s1 s2 hagree p ⟨s0,hs0⟩ => ?_⟩
      · simp at h
        rcases h with rfl | rfl
        · exact ⟨fun _ => 0,0,1,Or.inl ⟨1,by decide,by simp [guardedConsOp]⟩⟩
        · exact ⟨fun i => if i = 0 then 7 else 0,0,1,Or.inl ⟨1,by decide,by simp [guardedConsOp]⟩⟩
      · simp only [List.mem_cons,List.mem_singleton]
        rcases hr with ⟨p,hpq,hdiff⟩ | ⟨⟨sw,hsw⟩,hdiff⟩
        · by_cases hp1 : p = 1
          · subst hp1
            by_cases hq0 : q = 0
            · exact Or.inl hq0
            · by_cases hq2 : q = 2
              · exact Or.inr (Or.inl hq2)
              · simp [guardedConsOp,Ne.symm hq0,Ne.symm hq2] at hdiff
          · by_cases hp3 : p = 3
            · subst hp3; simp [guardedConsOp] at hdiff
            · simp [guardedConsOp,hp1,hp3,hpq] at hdiff
        · by_cases hq1 : q = 1
          · subst hq1; simp [guardedConsOp] at hdiff
          · by_cases hq3 : q = 3
            · subst hq3; simp [guardedConsOp] at hdiff
            · simp [guardedConsOp,hq1,hq3] at hsw
      · by_cases hp1 : p = 1
        · subst hp1; simp [guardedConsOp,hagree 0 (by simp),hagree 2 (by simp)]
        · by_cases hp3 : p = 3
          · subst hp3; simp [guardedConsOp]
          · simp [guardedConsOp,hp1,hp3] at hs0
    · refine ⟨[],fun q => ⟨fun h => by simp at h,fun ⟨s,v1,v2,hr⟩ => ?_⟩,fun s1 s2 _ p ⟨s0,hs0⟩ => ?_⟩
      · rcases hr with ⟨p,hpq,hdiff⟩ | ⟨⟨sw,hsw⟩,hdiff⟩
        · by_cases hp5 : p = 5
          · subst hp5; simp [honestSibOp] at hdiff
          · simp [honestSibOp,hp5,hpq] at hdiff
        · by_cases hq5 : q = 5
          · subst hq5; simp [honestSibOp] at hdiff
          · simp [honestSibOp,hq5] at hsw
      · by_cases hp5 : p = 5
        · subst hp5; simp [honestSibOp]
        · simp [honestSibOp,hp5] at hs0
  · intro u v huv hv hinv
    simp [guardGraph] at hv
    have hcases : (u = 2 ∧ v = 3) := by
      have : u = 0 ∨ u = 1 ∨ u = 2 := by omega
      have : v = 1 ∨ v = 2 ∨ v = 3 := by omega
      rcases ‹u = 0 ∨ u = 1 ∨ u = 2› with rfl | rfl | rfl <;>
        rcases ‹v = 1 ∨ v = 2 ∨ v = 3› with rfl | rfl | rfl <;>
        try omega
      all_goals first | exact ⟨rfl,rfl⟩ | (exact absurd hinv (by decide))
    obtain ⟨rfl,rfl⟩ := hcases
    have hindPair : independentOps guardedConsOp.run honestSibOp.run := by
      refine ⟨commSib,fun p ⟨h1,h2⟩ => ?_,fun p ⟨h1,h2⟩ => ?_,fun p ⟨h1,h2⟩ => ?_⟩
      · obtain ⟨s1,hs1⟩ := h1; obtain ⟨s2,hs2⟩ := h2
        by_cases hp5 : p = 5
        · subst hp5; simp [guardedConsOp] at hs1
        · simp [honestSibOp,hp5] at hs2
      · obtain ⟨s,v1,v2,hread⟩ := h2
        rcases hread with ⟨q,hqne,hq⟩ | ⟨⟨sw,hsw⟩,hdiff⟩
        · by_cases hq5 : q = 5
          · subst hq5; simp [honestSibOp] at hq
          · simp [honestSibOp,hq5,hqne] at hq
        · by_cases hp5 : p = 5
          · subst hp5; simp [honestSibOp] at hdiff
          · simp [honestSibOp,hp5] at hsw
      · obtain ⟨s2,hs2⟩ := h2
        have hp5 : p = 5 := Classical.byContradiction (fun hne => by simp [honestSibOp,hne] at hs2)
        subst hp5
        obtain ⟨s,v1,v2,hread⟩ := h1
        rcases hread with ⟨q,hqne,hq⟩ | ⟨⟨sw,hsw⟩,hdiff⟩
        · by_cases hq1 : q = 1
          · subst hq1; simp [guardedConsOp] at hq
          · by_cases hq3 : q = 3
            · subst hq3; simp [guardedConsOp] at hq
            · simp [guardedConsOp,hq1,hq3,hqne] at hq
        · simp [guardedConsOp] at hsw
    refine ⟨guardedConsOp,honestSibOp,rfl,rfl,hindPair,fun cU hcU hu cV hcV hv => ?_⟩
    simp [newBody,guardGraph,honestInterleaveKernel,ordinary] at hcU hcV
    rcases hcU with rfl | rfl | rfl | rfl <;> rcases hcV with rfl | rfl | rfl | rfl <;>
      first | exact absurd hu (by decide) | exact absurd hv (by decide) | exact ⟨hindPair,hindPair,hindPair⟩
  · intro c hc
    simp [honestInterleaveKernel] at hc
    rcases hc with rfl | rfl | rfl
    · exact ⟨guardWriteOp,rfl,fun s p => by simp,fun s p _ => by
        simp [guardGraph,honestInterleaveKernel,oldBody,newBody,ordinary,stateBeforeOrigin,guardProdOp,guardWriteOp]⟩
    · refine ⟨honestSibOp,rfl,fun s p => by simp,fun s p hchg => ?_⟩
      by_cases h5 : p = 5
      · subst h5
        simp [guardGraph,honestInterleaveKernel,oldBody,newBody,ordinary,stateBeforeOrigin,guardProdOp,guardWriteOp,guardedConsOp,honestSibOp]
      · exfalso
        simp [guardGraph,honestInterleaveKernel,oldBody,newBody,ordinary,stateBeforeOrigin,guardProdOp,guardWriteOp,guardedConsOp,honestSibOp,h5] at hchg
    · refine ⟨guardedConsOp,rfl,fun s p => by simp,fun s p hchg => ?_⟩
      by_cases h1 : p = 1
      · subst h1
        simp [guardGraph,honestInterleaveKernel,oldBody,newBody,ordinary,stateBeforeOrigin,guardProdOp,guardWriteOp,guardedConsOp,honestSibOp]
      · by_cases h3 : p = 3
        · subst h3
          simp [guardGraph,honestInterleaveKernel,oldBody,newBody,ordinary,stateBeforeOrigin,guardProdOp,guardWriteOp,guardedConsOp,honestSibOp]
        · exfalso
          simp [guardGraph,honestInterleaveKernel,oldBody,newBody,ordinary,stateBeforeOrigin,guardProdOp,guardWriteOp,guardedConsOp,honestSibOp,h1,h3] at hchg
  · intro s; rfl
  · rfl
  · intro s
    simp [obsPoints,boundary,guardGraph,guardCrossEdge,guardIntEdge,sibDisEdge,obsTrace,oldBody,newBody,
      ordinary,honestInterleaveKernel,guardProdOp,guardWriteOp,guardedConsOp,honestSibOp,traceWithin]
  · rfl
  · rfl
  · exact .refl _
  · decide
  · decide
  · intro t ht; simp at ht

def preloadWriteOp : Kernel :=
  ⟨fun s p => if p = 0 then 7 else if p = 1 then 7 else s p,[toyTx 1],[]⟩
def warSibOp : Kernel :=
  ⟨fun s p => if p = 2 then 9 else if p = 1 then 0 else s p,[toyTx 3],[]⟩
def warGraph : Graph :=
  ⟨[preloadWriteOp,guardedConsOp,warSibOp],[⟨0,1,0,0,3⟩],[3],[⟨1,3⟩],[]⟩
def warReorderedKernel : FusedKernel :=
  ⟨⟨fun s => guardedConsOp.run (warSibOp.run (preloadWriteOp.run s)),
      [toyTx 1,toyTx 2,toyTx 3],[]⟩,[],
    [⟨0,preloadWriteOp.run,[]⟩,⟨2,warSibOp.run,[]⟩,⟨1,guardedConsOp.run,[]⟩],[],[],[]⟩

theorem war_initial_guard_reorder_rejected (budget : Nat) :
    ¬ FusionTile warGraph [0,1,2] warReorderedKernel [3]
      [toyTx 1,toyTx 2,toyTx 3] [] [] budget := by
  intro h
  obtain ⟨op1,op2,h1,h2,hind,_⟩ := h.inversionIndependent 1 2 (by decide) (by simp [warGraph])
    (by decide)
  simp [warGraph] at h1 h2; subst h1; subst h2
  have hw : writesPort guardedConsOp.run 1 ∧ writesPort warSibOp.run 1 :=
    ⟨⟨fun p => if p = 0 then 7 else 0,by simp [guardedConsOp]⟩,
     ⟨fun _ => 7,by simp [warSibOp]⟩⟩
  exact hind.2.1 1 hw

def extClobberOp : Kernel := ⟨fun s p => if p = 2 then 9 else s p,[toyTx 10],[]⟩
def tilePubOp : Kernel := ⟨fun s p => if p = 2 then 0 else s p,[toyTx 12],[]⟩
def extReadOp : Kernel :=
  ⟨fun s p => if p = 1 then (if s 2 = 0 then 7 else 0) else s p,[toyTx 13],[]⟩
def extTailOp : Kernel := ⟨id,[toyTx 14],[]⟩
def outEdge : PortEdge := ⟨2,3,2,0,2⟩
def outGraph : Graph :=
  ⟨[extClobberOp,guardWriteOp,tilePubOp,extReadOp,extTailOp],
    [⟨1,2,0,0,0⟩,outEdge],[0,2],[],[]⟩
def outTileKernel : FusedKernel :=
  ⟨⟨fun s => tilePubOp.run (guardWriteOp.run s),[toyTx 1,toyTx 12],[]⟩,[outEdge],
    [⟨1,guardWriteOp.run,[]⟩,⟨2,tilePubOp.run,[]⟩],[],[],[]⟩

theorem outgoing_edge_clobber_rejected (budget : Nat) :
    ¬ FusionTile outGraph [1,2] outTileKernel [5,0,3,4]
      [toyTx 10,toyTx 1,toyTx 12,toyTx 13,toyTx 14] [] [] budget := by
  intro h
  obtain ⟨op0,op2,h0,h2,hind,_⟩ := h.inversionIndependent 0 2 (by decide) (by simp [outGraph])
    (by decide)
  simp [outGraph] at h0 h2; subst h0; subst h2
  have hcomm := congrFun (hind.1 (fun _ => 0)) 2
  simp [extClobberOp,tilePubOp] at hcomm

def twoPortSelfRead : State → State :=
  fun s p => if p = 0 then (if s 1 = 0 then s 0 else 0) else s p

theorem two_port_guard_reads_self :
    writesPort twoPortSelfRead 0 ∧ readsPort twoPortSelfRead 0 ∧ readDetermined twoPortSelfRead := by
  have hw0 : writesPort twoPortSelfRead 0 := ⟨fun _ => 1,by simp [twoPortSelfRead]⟩
  have hr0 : readsPort twoPortSelfRead 0 :=
    ⟨fun _ => 0,2,3,Or.inr ⟨hw0,by simp [twoPortSelfRead]⟩⟩
  have hr1 : readsPort twoPortSelfRead 1 :=
    ⟨fun i => if i = 0 then 2 else 0,0,1,Or.inl ⟨0,by decide,by simp [twoPortSelfRead]⟩⟩
  refine ⟨hw0,hr0,fun s1 s2 hagree p ⟨s0,hs0⟩ => ?_⟩
  by_cases hp0 : p = 0
  · subst hp0
    simp [twoPortSelfRead,hagree 0 hr0,hagree 1 hr1]
  · simp [twoPortSelfRead,hp0] at hs0

open Classical in
noncomputable def tailReadOp : State → State :=
  fun s p => if p = 0 then
    (if (∃ N, ∀ n ≥ N, s n = 0) ∨ (∃ N, ∀ n ≥ N, s n = 1) then 7 else 9)
  else s p

theorem infinite_tail_not_read_determined :
    (∀ q, ¬ readsPort tailReadOp q) ∧ writesPort tailReadOp 0 ∧ ¬ readDetermined tailReadOp := by
  have htailInv : ∀ (s : State) (q : Nat) (v : Int),
      ((∃ N, ∀ n ≥ N, (if n = q then v else s n) = 0) ↔ (∃ N, ∀ n ≥ N, s n = 0)) ∧
      ((∃ N, ∀ n ≥ N, (if n = q then v else s n) = 1) ↔ (∃ N, ∀ n ≥ N, s n = 1)) := by
    intro s q v
    constructor <;> constructor
    · rintro ⟨N,hN⟩; refine ⟨max N (q + 1),fun n hn => ?_⟩
      have hne : n ≠ q := by omega
      have := hN n (by omega); simpa [hne] using this
    · rintro ⟨N,hN⟩; refine ⟨max N (q + 1),fun n hn => ?_⟩
      have hne : n ≠ q := by omega
      simp [hne,hN n (by omega)]
    · rintro ⟨N,hN⟩; refine ⟨max N (q + 1),fun n hn => ?_⟩
      have hne : n ≠ q := by omega
      have := hN n (by omega); simpa [hne] using this
    · rintro ⟨N,hN⟩; refine ⟨max N (q + 1),fun n hn => ?_⟩
      have hne : n ≠ q := by omega
      simp [hne,hN n (by omega)]
  have hnoRead : ∀ q, ¬ readsPort tailReadOp q := by
    intro q ⟨s,v1,v2,hr⟩
    rcases hr with ⟨p,hpq,hdiff⟩ | ⟨⟨sw,hsw⟩,hdiff⟩
    · by_cases hp0 : p = 0
      · subst hp0
        simp only [tailReadOp,↓reduceIte] at hdiff
        have h1 := htailInv s q v1
        have h2 := htailInv s q v2
        rw [propext h1.1,propext h1.2,propext h2.1,propext h2.2] at hdiff
        exact hdiff rfl
      · simp [tailReadOp,hp0,hpq] at hdiff
    · by_cases hq0 : q = 0
      · subst hq0
        simp only [tailReadOp,↓reduceIte] at hdiff
        have h1 := htailInv s 0 v1
        have h2 := htailInv s 0 v2
        rw [propext h1.1,propext h1.2,propext h2.1,propext h2.2] at hdiff
        exact hdiff rfl
      · simp [tailReadOp,hq0] at hsw
  have hL : tailReadOp (fun _ => 0) 0 = 7 := by
    have hz : (∃ N, ∀ n ≥ N, ((fun _ : Nat => (0 : Int)) n) = 0) := ⟨0,fun _ _ => rfl⟩
    simp [tailReadOp,hz]
  have hw0 : writesPort tailReadOp 0 :=
    ⟨fun _ => 0,by rw [hL]; decide⟩
  refine ⟨hnoRead,hw0,fun hdet => ?_⟩
  let sAlt : State := fun n => if n % 2 = 0 then 0 else 1
  have hNotZero : ¬ ∃ N, ∀ n ≥ N, sAlt n = 0 := by
    rintro ⟨N,hN⟩
    have hodd := hN (2 * N + 1) (by omega)
    have hmod : (2 * N + 1) % 2 = 1 := by omega
    simp [sAlt,hmod] at hodd
  have hNotOne : ¬ ∃ N, ∀ n ≥ N, sAlt n = 1 := by
    rintro ⟨N,hN⟩
    have heven := hN (2 * N) (by omega)
    have hmod : (2 * N) % 2 = 0 := by omega
    simp [sAlt,hmod] at heven
  have hR : tailReadOp sAlt 0 = 9 := by
    simp [tailReadOp,hNotZero,hNotOne]
  have heq := hdet (fun _ => 0) sAlt (fun q hq => absurd hq (hnoRead q)) 0 hw0
  rw [hL,hR] at heq
  contradiction

open Classical in
noncomputable def tailWithAllZeroOp : State → State :=
  fun s p =>
    if p = 0 then
      (if (∃ N, ∀ n ≥ N, s n = 0) ∨ (∃ N, ∀ n ≥ N, s n = 1) then 7 else 9)
    else if p = 1 then
      (if ∀ n ≥ 2, s n = 0 then 1 else 0)
    else s p

theorem infinite_read_set_not_finitary :
    readDetermined tailWithAllZeroOp ∧ ¬ finiteReadSupport tailWithAllZeroOp := by
  have hreadGe2 : ∀ q, q ≥ 2 → readsPort tailWithAllZeroOp q := by
    intro q hq
    refine ⟨fun _ => 0,0,1,Or.inl ⟨1,by omega,?_⟩⟩
    have hAll0 : ∀ n ≥ 2, (if n = q then (0 : Int) else 0) = 0 := fun n _ => by split <;> rfl
    have hNot0 : ¬ ∀ n ≥ 2, (if n = q then (1 : Int) else 0) = 0 := fun hall => by
      have := hall q hq; simp at this
    simp [tailWithAllZeroOp,hAll0,hNot0]
    exact hq
  have hdet : readDetermined tailWithAllZeroOp := by
    intro s1 s2 hagree p ⟨s0,hs0⟩
    have hge2 : ∀ n ≥ 2, s1 n = s2 n := fun n hn => hagree n (hreadGe2 n hn)
    have htail0 : (∃ N, ∀ n ≥ N, s1 n = 0) ↔ (∃ N, ∀ n ≥ N, s2 n = 0) := by
      constructor <;> (rintro ⟨N,hN⟩; refine ⟨max N 2,fun n hn => ?_⟩; have h1 := hge2 n (by omega); have h2 := hN n (by omega); omega)
    have htail1 : (∃ N, ∀ n ≥ N, s1 n = 1) ↔ (∃ N, ∀ n ≥ N, s2 n = 1) := by
      constructor <;> (rintro ⟨N,hN⟩; refine ⟨max N 2,fun n hn => ?_⟩; have h1 := hge2 n (by omega); have h2 := hN n (by omega); omega)
    have hall0 : (∀ n ≥ 2, s1 n = 0) ↔ (∀ n ≥ 2, s2 n = 0) := by
      constructor <;> (intro h n hn; have h1 := hge2 n hn; have h2 := h n hn; omega)
    by_cases hp0 : p = 0
    · subst hp0
      simp only [tailWithAllZeroOp,↓reduceIte]
      rw [propext htail0,propext htail1]
    · by_cases hp1 : p = 1
      · subst hp1
        simp only [tailWithAllZeroOp,show (1 : Nat) ≠ 0 by decide,↓reduceIte]
        rw [propext hall0]
      · simp [tailWithAllZeroOp,hp0,hp1] at hs0
  refine ⟨hdet,?_⟩
  rintro ⟨sup,hiff,_⟩
  have hbound : ∀ x ∈ sup, x ≤ maxList sup := fun x hx =>
    finite_max_upper_bound.mp (Nat.le_refl _) x hx
  have hin : max (maxList sup + 1) 2 ∈ sup := (hiff _).mpr (hreadGe2 _ (by omega))
  have hle := hbound _ hin
  omega

def foldedConstRun : State → State := fun s p => if p = 1 then 7 else s p
def foldedConstantKernel : FusedKernel :=
  ⟨⟨fun s => foldedConstRun (depWrite.run s),[toyTx 0,toyTx 1],[]⟩,[],
    [⟨0,depWrite.run,[]⟩,⟨1,foldedConstRun,[]⟩],[],[],[OperandWitness.fold 1 1 0 0 0 7]⟩

theorem constant_fold_positive :
    FusionTile depGraph [0,1] foldedConstantKernel [2] [toyTx 0,toyTx 1] [] [] 0 := by
  constructor
  · decide
  · decide
  · intro v hv; simp at hv; rcases hv with rfl | rfl <;> decide
  · intro a ha b hb
    simp at ha hb
    rcases ha with rfl | rfl <;> rcases hb with rfl | rfl
    · exact Or.inl rfl
    · exact Or.inr (.one ⟨by simp,by simp,Or.inl (by unfold arc view depGraph toyEdge; decide)⟩)
    · exact Or.inr (.one ⟨by simp,by simp,Or.inr (by unfold arc view depGraph toyEdge; decide)⟩)
    · exact Or.inl rfl
  · intro u v h; simp [arc,view,depGraph,toyEdge] at h; rcases h with ⟨rfl,rfl⟩; decide
  · intro a b c ha hc p _
    have lt := path_increases id (R := arc (view depGraph [0,1]))
      (by simp [arc,view,depGraph,toyEdge]) p
    have lt' : b < c := path_increases id (R := arc (view depGraph [0,1]))
      (by simp [arc,view,depGraph,toyEdge]) (by assumption)
    simp only [id] at lt
    simp [view] at ha hc; omega
  · rfl
  · exact .refl _
  · intro a b h
    obtain ⟨neq,u,v,e,rfl,rfl⟩ := h
    simp [arc,view,depGraph,toyEdge] at e
    obtain ⟨rfl,rfl⟩ := e
    simp [rep,view] at neq
  · exact .refl _
  · exact .refl _
  · decide
  · intro s e he; simp [boundary,depGraph,toyEdge] at he
  · intro s p hp
    simp [boundary,depGraph,toyEdge] at hp
    subst hp
    change (foldedConstRun (depWrite.run s) 0 - depRead.run (depWrite.run s) 0).natAbs ≤ 0
    simp [foldedConstRun,depWrite,depRead]
  · simp [obsPoints,boundary,depGraph,toyEdge]
  · exact .refl _
  · intro e he _ _
    simp [depGraph] at he; subst e
    exact Or.inl (by decide)
  · intro e he _ _ _
    simp [depGraph] at he; subst e
    refine ⟨fun s => ?_,
      ⟨depWrite,rfl,⟨0,depWrite.run,[]⟩,by simp [foldedConstantKernel],rfl,fun s p => by simp⟩,
      ⟨depRead,rfl,⟨1,foldedConstRun,[]⟩,by simp [foldedConstantKernel],rfl,fun s p => ?_⟩⟩
    · simp [depGraph,foldedConstantKernel,oldBody,newBody,ordinary,stateAfterOrigin,stateBeforeOrigin,
        depWrite,depRead,foldedConstRun,toyEdge]
    · by_cases hp1 : p = 1 <;>
        simp [depGraph,foldedConstantKernel,newBody,ordinary,stateBeforeOrigin,depWrite,depRead,foldedConstRun,toyEdge,hp1]
  · intro e he _ s
    simp [depGraph] at he; subst e
    simp [depGraph,foldedConstantKernel,oldBody,newBody,ordinary,stateAfterOrigin,stateBeforeOrigin,
      depWrite,foldedConstRun,toyEdge]
  · intro c hc
    simp [foldedConstantKernel] at hc
    rcases hc with rfl | rfl
    · refine ⟨depWrite,rfl,
        ⟨[],fun q => ⟨fun h => by simp at h,fun ⟨s,v1,v2,hr⟩ => ?_⟩,fun s1 s2 _ p ⟨s0,hs0⟩ => ?_⟩,
        fun _ h => h,fun _ _ h => Or.inl h,fun _ _ h hnot => absurd h hnot,fun s p => by simp⟩
      · rcases hr with ⟨p,hpq,hdiff⟩ | ⟨⟨sw,hsw⟩,hdiff⟩
        · by_cases hp0 : p = 0
          · subst hp0; simp [depWrite] at hdiff
          · simp [depWrite,hp0,hpq] at hdiff
        · by_cases hq0 : q = 0
          · subst hq0; simp [depWrite] at hdiff
          · simp [depWrite,hq0] at hsw
      · by_cases hp0 : p = 0
        · subst hp0; simp [depWrite]
        · simp [depWrite,hp0] at hs0
    · refine ⟨depRead,rfl,
        ⟨[],fun q => ⟨fun h => by simp at h,fun ⟨s,v1,v2,hr⟩ => ?_⟩,fun s1 s2 _ p ⟨s0,hs0⟩ => ?_⟩,
        fun p ⟨s0,hs0⟩ => ?_,fun p q hrc => ?_,fun p q0 hro _ => ?_,fun s p => by
        by_cases hp1 : p = 1 <;>
          simp [depGraph,foldedConstantKernel,newBody,ordinary,stateBeforeOrigin,depWrite,depRead,foldedConstRun,hp1]⟩
      · rcases hr with ⟨p,hpq,hdiff⟩ | ⟨⟨sw,hsw⟩,hdiff⟩
        · by_cases hp1 : p = 1
          · subst hp1; simp [foldedConstRun] at hdiff
          · simp [foldedConstRun,hp1,hpq] at hdiff
        · by_cases hq1 : q = 1
          · subst hq1; simp [foldedConstRun] at hdiff
          · simp [foldedConstRun,hq1] at hsw
      · by_cases hp1 : p = 1
        · subst hp1; simp [foldedConstRun]
        · simp [foldedConstRun,hp1] at hs0
      · by_cases hp1 : p = 1
        · subst hp1; exact ⟨fun i => if i = 0 then 1 else 0,by simp [depRead]⟩
        · simp [foldedConstRun,hp1] at hs0
      · exfalso
        rcases hrc with ⟨⟨s0,hs0⟩,s,v1,v2,hdiff⟩
        by_cases hp1 : p = 1
        · subst hp1; simp [foldedConstRun] at hdiff
        · simp [foldedConstRun,hp1] at hs0
      · rcases hro with ⟨⟨s0,hs0⟩,s,v1,v2,hdiff⟩
        have hp1 : p = 1 := Classical.byContradiction (fun hne => by simp [depRead,hne] at hs0)
        subst hp1
        have hq0 : q0 = 0 := Classical.byContradiction (fun hne => by simp [depRead,Ne.symm hne] at hdiff)
        subst hq0
        have hnotDis : ¬ EdgeDischarged depGraph foldedConstantKernel toyEdge := by
          rintro ⟨opU,opV,hu,hv,indep,_⟩
          simp [depGraph,toyEdge] at hu hv; subst hu; subst hv
          have bad := indep.1 (fun _ => 0) 7 1 (by decide)
          simp [depRead,toyEdge] at bad
        refine Or.inr ⟨0,0,7,by simp [foldedConstantKernel],
          ⟨⟨fun i => if i = 0 then 1 else 0,by simp [depRead]⟩,fun _ => 0,0,1,by simp [depRead]⟩,
          by simp [depGraph],by decide,by decide,
          ⟨depWrite,rfl,⟨fun _ => 0,by simp [depWrite]⟩⟩,
          ⟨⟨0,depWrite.run,[]⟩,by simp [depGraph,foldedConstantKernel,newBody],rfl,⟨fun _ => 0,by simp [depWrite]⟩⟩,
          ⟨toyEdge,by simp [depGraph],rfl,rfl,rfl,rfl,hnotDis⟩,
          fun e he _ _ _ => by simp [depGraph] at he; subst e; simp [toyEdge],
          fun m hm h1 h2 => by
            simp [depGraph,foldedConstantKernel,newBody,ordinary] at hm h1 h2
            rcases hm with rfl | rfl <;> first | exact absurd h1 (by decide) | exact absurd h2 (by decide),
          fun m hm h1 h2 => by
            change m ∈ [⟨0,depWrite.run,[]⟩,⟨1,depRead.run,[]⟩] at hm
            simp at hm
            rcases hm with rfl | rfl <;> first | exact absurd h1 (by decide) | exact absurd h2 (by decide),
          fun s => by simp [depGraph,foldedConstantKernel,newBody,ordinary,stateAfterOrigin,depWrite],
          fun s => by simp [depGraph,foldedConstantKernel,newBody,ordinary,stateBeforeOrigin,depWrite],
          fun s => by simp [depGraph,oldBody,ordinary,stateBeforeOrigin,depWrite],
          fun s => by simp [depGraph,foldedConstantKernel,newBody,ordinary,stateBeforeOrigin,depWrite,depRead,foldedConstRun]⟩
  · intro op hop s1 s2 hagree p ⟨s0,hs0⟩
    simp [depGraph] at hop
    rcases hop with rfl | rfl
    · by_cases hp0 : p = 0
      · subst hp0; simp [depWrite]
      · simp [depWrite,hp0] at hs0
    · by_cases hp1 : p = 1
      · subst hp1
        have hread0 : readsPort depRead.run 0 :=
          ⟨fun _ => 0,0,1,Or.inl ⟨1,by decide,by simp [depRead]⟩⟩
        simpa [depRead] using hagree 0 hread0
      · simp [depRead,hp1] at hs0
  · intro op hop
    simp [depGraph] at hop
    rcases hop with rfl | rfl
    · refine ⟨[],fun q => ⟨fun h => by simp at h,fun ⟨s,v1,v2,hr⟩ => ?_⟩,fun s1 s2 _ p ⟨s0,hs0⟩ => ?_⟩
      · rcases hr with ⟨p,hpq,hdiff⟩ | ⟨⟨sw,hsw⟩,hdiff⟩
        · by_cases hp0 : p = 0
          · subst hp0; simp [depWrite] at hdiff
          · simp [depWrite,hp0,hpq] at hdiff
        · by_cases hq0 : q = 0
          · subst hq0; simp [depWrite] at hdiff
          · simp [depWrite,hq0] at hsw
      · by_cases hp0 : p = 0
        · subst hp0; simp [depWrite]
        · simp [depWrite,hp0] at hs0
    · refine ⟨[0],fun q => ⟨fun h => ?_,fun ⟨s,v1,v2,hr⟩ => ?_⟩,fun s1 s2 hagree p ⟨s0,hs0⟩ => ?_⟩
      · simp at h; subst h; exact ⟨fun _ => 0,0,1,Or.inl ⟨1,by decide,by simp [depRead]⟩⟩
      · simp only [List.mem_singleton]
        rcases hr with ⟨p,hpq,hdiff⟩ | ⟨⟨sw,hsw⟩,hdiff⟩
        · by_cases hp1 : p = 1
          · subst hp1
            by_cases hq0 : q = 0
            · exact hq0
            · simp [depRead,Ne.symm hq0] at hdiff
          · simp [depRead,hp1,hpq] at hdiff
        · by_cases hq1 : q = 1
          · subst hq1; simp [depRead] at hdiff
          · simp [depRead,hq1] at hsw
      · by_cases hp1 : p = 1
        · subst hp1; simpa [depRead] using hagree 0 (by simp)
        · simp [depRead,hp1] at hs0
  · intro u v huv hv hinv
    simp [depGraph] at hv
    have : u = 0 ∧ v = 1 := by omega
    obtain ⟨rfl,rfl⟩ := this
    exact absurd hinv (by decide)
  · intro c hc
    simp [foldedConstantKernel] at hc
    rcases hc with rfl | rfl
    · exact ⟨depWrite,rfl,fun s p => by simp,fun s p _ => by simp [depGraph,foldedConstantKernel,oldBody,newBody,ordinary,stateBeforeOrigin]⟩
    · refine ⟨depRead,rfl,fun s p => ?_,fun s p _ => ?_⟩ <;>
        (by_cases hp1 : p = 1 <;>
          simp [depGraph,foldedConstantKernel,oldBody,newBody,ordinary,stateBeforeOrigin,depWrite,depRead,foldedConstRun,hp1])
  · intro s; rfl
  · rfl
  · intro s
    simp [obsPoints,boundary,depGraph,toyEdge,obsTrace,oldBody,newBody,ordinary,foldedConstantKernel]
    trivial
  · rfl
  · rfl
  · exact .refl _
  · decide
  · decide
  · intro t ht; simp at ht

def unwitnessedFoldKernel : FusedKernel :=
  ⟨⟨fun s => foldedConstRun (depWrite.run s),[toyTx 0,toyTx 1],[]⟩,[],
    [⟨0,depWrite.run,[]⟩,⟨1,foldedConstRun,[]⟩],[],[],[]⟩

theorem unwitnessed_fold_rejected (budget : Nat) :
    ¬ FusionTile depGraph [0,1] unwitnessedFoldKernel [2] [toyTx 0,toyTx 1] [] [] budget := by
  intro h
  obtain ⟨op,hop,_,_,_,hdrop,_⟩ := h.allCheckpointsFaithful ⟨1,foldedConstRun,[]⟩ (by simp [unwitnessedFoldKernel])
  simp [depGraph] at hop; subst hop
  have hr0 : readsPortFor depRead.run 1 0 :=
    ⟨⟨fun i => if i = 0 then 1 else 0,by simp [depRead]⟩,fun _ => 0,0,1,by simp [depRead]⟩
  have hnr0 : ¬ readsPortFor foldedConstRun 1 0 := by
    rintro ⟨_,s,v1,v2,hdiff⟩
    simp [foldedConstRun] at hdiff
  rcases hdrop 1 0 hr0 hnr0 with ⟨_,_,_,_,_,_,hw⟩ | ⟨_,_,_,hw⟩ <;>
    simp [ValidAliasWitness,ValidFoldWitness,unwitnessedFoldKernel] at hw

def splitProdOp : Kernel :=
  ⟨fun s p => if p = 0 then 7 else if p = 2 then (if s 5 = 0 then 8 else 6) else s p,[toyTx 0],[]⟩
def splitProdEdge : PortEdge := ⟨0,1,0,0,1⟩
def splitProdGraph : Graph :=
  ⟨[splitProdOp,depRead],[splitProdEdge],[1],[⟨1,1⟩],[]⟩
def wrongOperandKernel (ws : List OperandWitness) : FusedKernel :=
  ⟨⟨fun s => wrongPortRead (splitProdOp.run s),[toyTx 0,toyTx 1],[]⟩,[],
    [⟨0,splitProdOp.run,[]⟩,⟨1,wrongPortRead,[]⟩],[],[],ws⟩

theorem wrong_operand_positive_budget_rejected (budget : Nat) (ws : List OperandWitness) :
    ¬ FusionTile splitProdGraph [0,1] (wrongOperandKernel ws) [2] [toyTx 0,toyTx 1] [] [] budget := by
  intro h
  obtain ⟨op,hop,_,_,hread,_,_⟩ := h.allCheckpointsFaithful ⟨1,wrongPortRead,[]⟩ (by simp [wrongOperandKernel])
  simp [splitProdGraph] at hop; subst hop
  have hr2 : readsPortFor wrongPortRead 1 2 :=
    ⟨⟨fun i => if i = 2 then 1 else 0,by simp [wrongPortRead]⟩,fun _ => 0,0,1,by simp [wrongPortRead]⟩
  rcases hread 1 2 hr2 with horig | ⟨origPort,_,_,_,_,hval⟩
  · rcases horig with ⟨_,s,v1,v2,hdiff⟩
    simp [depRead] at hdiff
  · have hq0 : origPort = 0 := by
      rcases hval.2.1 with ⟨_,s,v1,v2,hdiff⟩
      exact Classical.byContradiction (fun hne => by simp [depRead,Ne.symm hne] at hdiff)
    subst hq0
    have heq := hval.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 (fun _ => 0)
    simp [splitProdGraph,newBody,wrongOperandKernel,oldBody,ordinary,stateBeforeOrigin,splitProdOp] at heq

def copyProdOp : Kernel :=
  ⟨fun s p => if p = 0 then s 5 else if p = 2 then s 5 else s p,[toyTx 0],[]⟩
def copyProdGraph : Graph :=
  ⟨[copyProdOp,depRead],[splitProdEdge],[1],[⟨1,1⟩],[]⟩
def aliasKernel (ws : List OperandWitness) : FusedKernel :=
  ⟨⟨fun s => wrongPortRead (copyProdOp.run s),[toyTx 0,toyTx 1],[]⟩,[],
    [⟨0,copyProdOp.run,[]⟩,⟨1,wrongPortRead,[]⟩],[],[],ws⟩

theorem unwitnessed_alias_zero_budget_rejected (budget : Nat) :
    (∀ s, runOps (rewriteOps copyProdGraph (aliasKernel []) [2]) s = runOps copyProdGraph.ops s) ∧
    ¬ FusionTile copyProdGraph [0,1] (aliasKernel []) [2] [toyTx 0,toyTx 1] [] [] budget := by
  refine ⟨fun s => ?_,fun h => ?_⟩
  · funext p
    by_cases hp1 : p = 1 <;> simp [rewriteOps,copyProdGraph,aliasKernel,runOps,copyProdOp,depRead,wrongPortRead,hp1]
  · obtain ⟨op,hop,_,_,hread,_,_⟩ := h.allCheckpointsFaithful ⟨1,wrongPortRead,[]⟩ (by simp [aliasKernel])
    simp [copyProdGraph] at hop; subst hop
    have hr2 : readsPortFor wrongPortRead 1 2 :=
      ⟨⟨fun i => if i = 2 then 1 else 0,by simp [wrongPortRead]⟩,fun _ => 0,0,1,by simp [wrongPortRead]⟩
    rcases hread 1 2 hr2 with horig | ⟨_,_,_,_,_,hval⟩
    · rcases horig with ⟨_,s,v1,v2,hdiff⟩
      simp [depRead] at hdiff
    · simp [ValidAliasWitness,aliasKernel] at hval

theorem wrong_version_alias_rejected (budget : Nat) :
    ¬ FusionTile copyProdGraph [0,1] (aliasKernel [OperandWitness.alias 1 1 2 0 0 99 0 none]) [2]
      [toyTx 0,toyTx 1] [] [] budget := by
  intro h
  obtain ⟨op,hop,_,_,hread,_,_⟩ :=
    h.allCheckpointsFaithful ⟨1,wrongPortRead,[]⟩ (by simp [aliasKernel])
  simp [copyProdGraph] at hop; subst hop
  have hr2 : readsPortFor wrongPortRead 1 2 :=
    ⟨⟨fun i => if i = 2 then 1 else 0,by simp [wrongPortRead]⟩,fun _ => 0,0,1,by simp [wrongPortRead]⟩
  rcases hread 1 2 hr2 with horig | ⟨origPort,origProd,origVer,realProd,realVer,hval⟩
  · rcases horig with ⟨_,s,v1,v2,hdiff⟩
    simp [depRead] at hdiff
  · have hw := hval.1
    simp [aliasKernel] at hw
    obtain ⟨rfl,rfl,rfl,rfl,rfl⟩ := hw
    have hnotDis : ¬ EdgeDischarged copyProdGraph (aliasKernel [OperandWitness.alias 1 1 2 0 0 99 0 none]) splitProdEdge := by
      rintro ⟨opU,opV,hu,hv,indep,_⟩
      simp [copyProdGraph,splitProdEdge] at hu hv
      subst hu; subst hv
      have bad := indep.1 (fun _ => 0) 7 1 (by decide)
      simp [depRead,splitProdEdge] at bad
    have hbind := hval.2.2.2.2.2.2.2.2.1 splitProdEdge (by simp [copyProdGraph]) rfl rfl hnotDis
    simp [splitProdEdge] at hbind

theorem witnessed_alias_positive :
    FusionTile copyProdGraph [0,1] (aliasKernel [OperandWitness.alias 1 1 2 0 0 0 0 none]) [2]
      [toyTx 0,toyTx 1] [] [] 0 := by
  have hfinCopy : finiteReadSupport copyProdOp.run := by
    refine ⟨[5],fun q => ⟨fun h => ?_,fun ⟨s,v1,v2,hr⟩ => ?_⟩,fun s1 s2 hagree p ⟨s0,hs0⟩ => ?_⟩
    · simp at h; subst h; exact ⟨fun _ => 0,0,1,Or.inl ⟨0,by decide,by simp [copyProdOp]⟩⟩
    · simp only [List.mem_singleton]
      rcases hr with ⟨p,hpq,hdiff⟩ | ⟨⟨sw,hsw⟩,hdiff⟩
      · by_cases hp0 : p = 0
        · subst hp0
          by_cases hq5 : q = 5
          · exact hq5
          · simp [copyProdOp,Ne.symm hq5] at hdiff
        · by_cases hp2 : p = 2
          · subst hp2
            by_cases hq5 : q = 5
            · exact hq5
            · simp [copyProdOp,Ne.symm hq5] at hdiff
          · simp [copyProdOp,hp0,hp2,hpq] at hdiff
      · by_cases hq0 : q = 0
        · subst hq0; simp [copyProdOp] at hdiff
        · by_cases hq2 : q = 2
          · subst hq2; simp [copyProdOp] at hdiff
          · simp [copyProdOp,hq0,hq2] at hsw
    · by_cases hp0 : p = 0
      · subst hp0; simpa [copyProdOp] using hagree 5 (by simp)
      · by_cases hp2 : p = 2
        · subst hp2; simpa [copyProdOp] using hagree 5 (by simp)
        · simp [copyProdOp,hp0,hp2] at hs0
  have hfinWrong : finiteReadSupport wrongPortRead := by
    refine ⟨[2],fun q => ⟨fun h => ?_,fun ⟨s,v1,v2,hr⟩ => ?_⟩,fun s1 s2 hagree p ⟨s0,hs0⟩ => ?_⟩
    · simp at h; subst h; exact ⟨fun _ => 0,0,1,Or.inl ⟨1,by decide,by simp [wrongPortRead]⟩⟩
    · simp only [List.mem_singleton]
      rcases hr with ⟨p,hpq,hdiff⟩ | ⟨⟨sw,hsw⟩,hdiff⟩
      · by_cases hp1 : p = 1
        · subst hp1
          by_cases hq2 : q = 2
          · exact hq2
          · simp [wrongPortRead,Ne.symm hq2] at hdiff
        · simp [wrongPortRead,hp1,hpq] at hdiff
      · by_cases hq1 : q = 1
        · subst hq1; simp [wrongPortRead] at hdiff
        · simp [wrongPortRead,hq1] at hsw
    · by_cases hp1 : p = 1
      · subst hp1; simpa [wrongPortRead] using hagree 2 (by simp)
      · simp [wrongPortRead,hp1] at hs0
  have hnotDis : ¬ EdgeDischarged copyProdGraph (aliasKernel [OperandWitness.alias 1 1 2 0 0 0 0 none]) splitProdEdge := by
    rintro ⟨opU,opV,hu,hv,indep,_⟩
    simp [copyProdGraph,splitProdEdge] at hu hv; subst hu; subst hv
    have bad := indep.1 (fun _ => 0) 7 1 (by decide)
    simp [depRead,splitProdEdge] at bad
  have hvalidAlias : ValidAliasWitness copyProdGraph (aliasKernel [OperandWitness.alias 1 1 2 0 0 0 0 none]) [2]
      ⟨1,wrongPortRead,[]⟩ depRead 1 2 0 0 0 0 none := by
    refine ⟨by simp [aliasKernel],
      ⟨⟨fun i => if i = 0 then 1 else 0,by simp [depRead]⟩,fun _ => 0,0,1,by simp [depRead]⟩,
      by simp [copyProdGraph],by decide,by decide,
      ⟨copyProdOp,rfl,⟨fun i => if i = 5 then 1 else 0,by simp [copyProdOp]⟩⟩,
      ⟨⟨0,copyProdOp.run,[]⟩,by simp [copyProdGraph,aliasKernel,newBody],rfl,⟨fun i => if i = 5 then 1 else 0,by simp [copyProdOp]⟩⟩,
      ⟨splitProdEdge,by simp [copyProdGraph],rfl,rfl,rfl,rfl,hnotDis⟩,
      fun e he _ _ _ => by simp [copyProdGraph] at he; subst e; simp [splitProdEdge],
      fun m hm h1 h2 => by
        simp [copyProdGraph,aliasKernel,newBody,ordinary] at hm h1 h2
        rcases hm with rfl | rfl <;> first | exact absurd h1 (by decide) | exact absurd h2 (by decide),
      fun m hm h1 h2 => by
        change m ∈ [⟨0,copyProdOp.run,[]⟩,⟨1,depRead.run,[]⟩] at hm
        simp at hm
        rcases hm with rfl | rfl <;> first | exact absurd h1 (by decide) | exact absurd h2 (by decide),
      by simp [copyProdGraph],by decide,by decide,
      ⟨copyProdOp,rfl,⟨fun i => if i = 5 then 1 else 0,by simp [copyProdOp]⟩⟩,
      ⟨⟨0,copyProdOp.run,[]⟩,by simp [copyProdGraph,aliasKernel,newBody],rfl,⟨fun i => if i = 5 then 1 else 0,by simp [copyProdOp]⟩⟩,
      fun eR heR _ hp => by simp [copyProdGraph] at heR; subst eR; simp [splitProdEdge] at hp,
      fun m hm h1 h2 => by
        simp [copyProdGraph,aliasKernel,newBody,ordinary] at hm h1 h2
        rcases hm with rfl | rfl <;> first | exact absurd h1 (by decide) | exact absurd h2 (by decide),
      fun m hm h1 h2 => by
        change m ∈ [⟨0,copyProdOp.run,[]⟩,⟨1,depRead.run,[]⟩] at hm
        simp at hm
        rcases hm with rfl | rfl <;> first | exact absurd h1 (by decide) | exact absurd h2 (by decide),
      fun s => by simp [copyProdGraph,aliasKernel,newBody,ordinary,stateAfterOrigin,stateBeforeOrigin,copyProdOp],
      fun s => by simp [copyProdGraph,aliasKernel,newBody,ordinary,stateBeforeOrigin,copyProdOp],
      fun s => by simp [copyProdGraph,oldBody,ordinary,stateBeforeOrigin,copyProdOp],
      fun s => by simp [copyProdGraph,aliasKernel,newBody,ordinary,stateBeforeOrigin,copyProdOp,depRead,wrongPortRead]⟩
  constructor
  · decide
  · decide
  · intro v hv; simp at hv; rcases hv with rfl | rfl <;> decide
  · intro a ha b hb
    simp at ha hb
    rcases ha with rfl | rfl <;> rcases hb with rfl | rfl
    · exact Or.inl rfl
    · exact Or.inr (.one ⟨by simp,by simp,Or.inl (by unfold arc view copyProdGraph splitProdEdge; decide)⟩)
    · exact Or.inr (.one ⟨by simp,by simp,Or.inr (by unfold arc view copyProdGraph splitProdEdge; decide)⟩)
    · exact Or.inl rfl
  · intro u v h; simp [arc,view,copyProdGraph,splitProdEdge] at h; rcases h with ⟨rfl,rfl⟩; decide
  · intro a b c ha hc p _
    have lt := path_increases id (R := arc (view copyProdGraph [0,1]))
      (by simp [arc,view,copyProdGraph,splitProdEdge]) p
    have lt' : b < c := path_increases id (R := arc (view copyProdGraph [0,1]))
      (by simp [arc,view,copyProdGraph,splitProdEdge]) (by assumption)
    simp only [id] at lt
    simp [view] at ha hc; omega
  · rfl
  · exact .refl _
  · intro a b h
    obtain ⟨neq,u,v,e,rfl,rfl⟩ := h
    simp [arc,view,copyProdGraph,splitProdEdge] at e
    obtain ⟨rfl,rfl⟩ := e
    simp [rep,view] at neq
  · exact .refl _
  · exact .refl _
  · decide
  · intro s e he; simp [boundary,copyProdGraph,splitProdEdge] at he
  · intro s p hp
    simp [boundary,copyProdGraph,splitProdEdge] at hp
    subst hp
    simp [rewriteOps,copyProdGraph,aliasKernel,runOps,copyProdOp,depRead,wrongPortRead]
  · simp [obsPoints,boundary,copyProdGraph,splitProdEdge]
  · exact .refl _
  · intro e he _ _
    simp [copyProdGraph] at he; subst e
    exact Or.inl (by decide)
  · intro e he _ _ _
    simp [copyProdGraph] at he; subst e
    refine ⟨fun s => ?_,
      ⟨copyProdOp,rfl,⟨0,copyProdOp.run,[]⟩,by simp [aliasKernel],rfl,fun s p => by simp⟩,
      ⟨depRead,rfl,⟨1,wrongPortRead,[]⟩,by simp [aliasKernel],rfl,fun s p => ?_⟩⟩
    · simp [copyProdGraph,aliasKernel,oldBody,newBody,ordinary,stateAfterOrigin,stateBeforeOrigin,
        copyProdOp,depRead,wrongPortRead,splitProdEdge]
    · by_cases hp1 : p = 1 <;>
        simp [copyProdGraph,aliasKernel,newBody,ordinary,stateBeforeOrigin,copyProdOp,depRead,wrongPortRead,splitProdEdge,hp1]
  · intro e he _ s
    simp [copyProdGraph] at he; subst e
    simp [copyProdGraph,aliasKernel,oldBody,newBody,ordinary,stateAfterOrigin,stateBeforeOrigin,
      copyProdOp,wrongPortRead,splitProdEdge]
  · intro c hc
    simp [aliasKernel] at hc
    rcases hc with rfl | rfl
    · exact ⟨copyProdOp,rfl,hfinCopy,fun _ h => h,fun _ _ h => Or.inl h,fun _ _ h hnot => absurd h hnot,fun s p => by simp⟩
    · refine ⟨depRead,rfl,hfinWrong,fun p ⟨s0,hs0⟩ => ?_,fun p q hrc => ?_,fun p q0 hro _ => ?_,fun s p => by
        by_cases hp1 : p = 1 <;>
          simp [copyProdGraph,aliasKernel,newBody,ordinary,stateBeforeOrigin,copyProdOp,depRead,wrongPortRead,hp1]⟩
      · by_cases hp1 : p = 1
        · subst hp1; exact ⟨fun i => if i = 0 then 1 else 0,by simp [depRead]⟩
        · simp [wrongPortRead,hp1] at hs0
      · rcases hrc with ⟨⟨s0,hs0⟩,s,v1,v2,hdiff⟩
        have hp1 : p = 1 := Classical.byContradiction (fun hne => by simp [wrongPortRead,hne] at hs0)
        subst hp1
        have hq2 : q = 2 := Classical.byContradiction (fun hne => by simp [wrongPortRead,Ne.symm hne] at hdiff)
        subst hq2
        exact Or.inr ⟨0,0,0,0,none,hvalidAlias⟩
      · rcases hro with ⟨⟨s0,hs0⟩,s,v1,v2,hdiff⟩
        have hp1 : p = 1 := Classical.byContradiction (fun hne => by simp [depRead,hne] at hs0)
        subst hp1
        have hq0 : q0 = 0 := Classical.byContradiction (fun hne => by simp [depRead,Ne.symm hne] at hdiff)
        subst hq0
        exact Or.inl ⟨2,0,0,0,none,
          ⟨⟨fun i => if i = 2 then 1 else 0,by simp [wrongPortRead]⟩,fun _ => 0,0,1,by simp [wrongPortRead]⟩,
          hvalidAlias⟩
  · intro op hop
    simp [copyProdGraph] at hop
    rcases hop with rfl | rfl
    · exact finiteReadSupport_imp_readDetermined hfinCopy
    · intro s1 s2 hagree p ⟨s0,hs0⟩
      by_cases hp1 : p = 1
      · subst hp1
        have hread0 : readsPort depRead.run 0 := ⟨fun _ => 0,0,1,Or.inl ⟨1,by decide,by simp [depRead]⟩⟩
        simpa [depRead] using hagree 0 hread0
      · simp [depRead,hp1] at hs0
  · intro op hop
    simp [copyProdGraph] at hop
    rcases hop with rfl | rfl
    · exact hfinCopy
    · refine ⟨[0],fun q => ⟨fun h => ?_,fun ⟨s,v1,v2,hr⟩ => ?_⟩,fun s1 s2 hagree p ⟨s0,hs0⟩ => ?_⟩
      · simp at h; subst h; exact ⟨fun _ => 0,0,1,Or.inl ⟨1,by decide,by simp [depRead]⟩⟩
      · simp only [List.mem_singleton]
        rcases hr with ⟨p,hpq,hdiff⟩ | ⟨⟨sw,hsw⟩,hdiff⟩
        · by_cases hp1 : p = 1
          · subst hp1
            by_cases hq0 : q = 0
            · exact hq0
            · simp [depRead,Ne.symm hq0] at hdiff
          · simp [depRead,hp1,hpq] at hdiff
        · by_cases hq1 : q = 1
          · subst hq1; simp [depRead] at hdiff
          · simp [depRead,hq1] at hsw
      · by_cases hp1 : p = 1
        · subst hp1; simpa [depRead] using hagree 0 (by simp)
        · simp [depRead,hp1] at hs0
  · intro u v huv hv hinv
    simp [copyProdGraph] at hv
    have : u = 0 ∧ v = 1 := by omega
    obtain ⟨rfl,rfl⟩ := this
    exact absurd hinv (by decide)
  · intro c hc
    simp [aliasKernel] at hc
    rcases hc with rfl | rfl
    · exact ⟨copyProdOp,rfl,fun s p => by simp,fun s p _ => by simp [copyProdGraph,aliasKernel,oldBody,newBody,ordinary,stateBeforeOrigin]⟩
    · refine ⟨depRead,rfl,fun s p => ?_,fun s p _ => ?_⟩ <;>
        (by_cases hp1 : p = 1 <;>
          simp [copyProdGraph,aliasKernel,oldBody,newBody,ordinary,stateBeforeOrigin,copyProdOp,depRead,wrongPortRead,hp1])
  · intro s; rfl
  · rfl
  · intro s
    simp [obsPoints,boundary,copyProdGraph,splitProdEdge,obsTrace,traceWithin,oldBody,newBody,ordinary,aliasKernel,
      copyProdOp,depRead,wrongPortRead]
  · rfl
  · rfl
  · exact .refl _
  · decide
  · decide
  · intro t ht; simp at ht

def swapProdOp (d : Int) : Kernel :=
  ⟨fun s p => if p = 0 then s 5 else if p = 2 then s 5 + d else s p,[toyTx 0],[]⟩
def swapOrigOp : Kernel :=
  ⟨fun s p => if p = 1 then s 0 else if p = 3 then s 2 else s p,[toyTx 1],[]⟩
def swapBadRun : State → State :=
  fun s p => if p = 1 then s 2 else if p = 3 then s 0 else s p
def swapGraph (d : Int) : Graph :=
  ⟨[swapProdOp d,swapOrigOp],[⟨0,1,0,0,1⟩,⟨0,1,2,0,3⟩],[1,3],[⟨1,1⟩,⟨1,3⟩],[]⟩
def swapKernel (d : Int) (ws : List OperandWitness) : FusedKernel :=
  ⟨⟨fun s => swapBadRun ((swapProdOp d).run s),[toyTx 0,toyTx 1],[]⟩,[],
    [⟨0,(swapProdOp d).run,[]⟩,⟨1,swapBadRun,[]⟩],[],[],ws⟩

theorem swapped_live_operands_rejected (d : Int) (budget : Nat) :
    ¬ FusionTile (swapGraph d) [0,1] (swapKernel d []) [2] [toyTx 0,toyTx 1] [] [] budget ∧
    (d ≠ 0 → ∀ ws, ¬ FusionTile (swapGraph d) [0,1] (swapKernel d ws) [2] [toyTx 0,toyTx 1] [] [] budget) := by
  have hr12 : readsPortFor swapBadRun 1 2 :=
    ⟨⟨fun i => if i = 2 then 1 else 0,by simp [swapBadRun]⟩,fun _ => 0,0,1,by simp [swapBadRun]⟩
  have hnotOrig : ¬ readsPortFor swapOrigOp.run 1 2 := by
    rintro ⟨_,s,v1,v2,hdiff⟩
    simp [swapOrigOp] at hdiff
  refine ⟨fun h => ?_,fun hd ws h => ?_⟩
  · obtain ⟨op,hop,_,_,hread,_,_⟩ := h.allCheckpointsFaithful ⟨1,swapBadRun,[]⟩ (by simp [swapKernel])
    simp [swapGraph] at hop; subst hop
    rcases hread 1 2 hr12 with horig | ⟨_,_,_,_,_,hval⟩
    · exact hnotOrig horig
    · simp [ValidAliasWitness,swapKernel] at hval
  · obtain ⟨op,hop,_,_,hread,_,_⟩ := h.allCheckpointsFaithful ⟨1,swapBadRun,[]⟩ (by simp [swapKernel])
    simp [swapGraph] at hop; subst hop
    rcases hread 1 2 hr12 with horig | ⟨origPort,_,_,_,_,hval⟩
    · exact hnotOrig horig
    · have hq0 : origPort = 0 := by
        rcases hval.2.1 with ⟨_,s,v1,v2,hdiff⟩
        exact Classical.byContradiction (fun hne => by simp [swapOrigOp,Ne.symm hne] at hdiff)
      subst hq0
      have heq := hval.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 (fun _ => 0)
      simp [swapGraph,newBody,swapKernel,oldBody,ordinary,stateBeforeOrigin,swapProdOp] at heq
      exact hd heq

def dummyEdge9 : PortEdge := ⟨0,1,9,0,1⟩
def missingEdgeCopyGraph : Graph :=
  ⟨[copyProdOp,depRead],[dummyEdge9],[1],[⟨1,1⟩],[]⟩
def missingEdgeFoldGraph : Graph :=
  ⟨[depWrite,depRead],[dummyEdge9],[1],[⟨1,1⟩],[]⟩
def missingEdgeFoldKernel (v : Nat) : FusedKernel :=
  ⟨⟨fun s => foldedConstRun (depWrite.run s),[toyTx 0,toyTx 1],[]⟩,[],
    [⟨0,depWrite.run,[]⟩,⟨1,foldedConstRun,[]⟩],[],[],[OperandWitness.fold 1 1 0 0 v 7]⟩

theorem missing_orig_edge_alias_and_fold_rejected (v budget : Nat) :
    ¬ FusionTile missingEdgeCopyGraph [0,1] (aliasKernel [OperandWitness.alias 1 1 2 0 0 v 0 none]) [2]
        [toyTx 0,toyTx 1] [] [] budget ∧
    ¬ FusionTile missingEdgeFoldGraph [0,1] (missingEdgeFoldKernel v) [2]
        [toyTx 0,toyTx 1] [] [] budget := by
  constructor
  · intro h
    obtain ⟨op,hop,_,_,hread,_,_⟩ := h.allCheckpointsFaithful ⟨1,wrongPortRead,[]⟩ (by simp [aliasKernel])
    simp [missingEdgeCopyGraph] at hop; subst hop
    have hr2 : readsPortFor wrongPortRead 1 2 :=
      ⟨⟨fun i => if i = 2 then 1 else 0,by simp [wrongPortRead]⟩,fun _ => 0,0,1,by simp [wrongPortRead]⟩
    rcases hread 1 2 hr2 with horig | ⟨origPort,origProd,origVer,_,_,hval⟩
    · rcases horig with ⟨_,s,v1,v2,hdiff⟩; simp [depRead] at hdiff
    · have hw := hval.1; simp [aliasKernel] at hw
      obtain ⟨rfl,rfl,rfl,rfl,rfl⟩ := hw
      obtain ⟨e,he,_,hp,_⟩ := hval.2.2.2.2.2.2.2.1
      simp [missingEdgeCopyGraph] at he; subst e; simp [dummyEdge9] at hp
  · intro h
    obtain ⟨op,hop,_,_,_,hdrop,_⟩ := h.allCheckpointsFaithful ⟨1,foldedConstRun,[]⟩ (by simp [missingEdgeFoldKernel])
    simp [missingEdgeFoldGraph] at hop; subst hop
    have hr0 : readsPortFor depRead.run 1 0 :=
      ⟨⟨fun i => if i = 0 then 1 else 0,by simp [depRead]⟩,fun _ => 0,0,1,by simp [depRead]⟩
    have hnr0 : ¬ readsPortFor foldedConstRun 1 0 := by
      rintro ⟨_,s,v1,v2,hdiff⟩; simp [foldedConstRun] at hdiff
    rcases hdrop 1 0 hr0 hnr0 with ⟨_,_,_,_,_,_,hw⟩ | ⟨_,_,_,hw⟩
    · simp [ValidAliasWitness,missingEdgeFoldKernel] at hw
    · obtain ⟨e,he,_,hp,_⟩ := hw.2.2.2.2.2.2.2.1
      simp [missingEdgeFoldGraph] at he; subst e; simp [dummyEdge9] at hp

def clobber2Op : Kernel := ⟨fun s p => if p = 2 then s 5 + 1 else s p,[toyTx 2],[]⟩
def restore2Op : Kernel := ⟨fun s p => if p = 2 then s 5 else s p,[toyTx 3],[]⟩
def ovEdge0 : PortEdge := ⟨0,3,0,0,1⟩
def ovEdge2 : PortEdge := ⟨2,3,2,99,1⟩
def ovLink01 : PortEdge := ⟨0,1,2,0,2⟩
def ovLink12 : PortEdge := ⟨1,2,2,1,2⟩
def overwriteRestoreGraph : Graph :=
  ⟨[copyProdOp,clobber2Op,restore2Op,depRead],
    [ovLink01,ovLink12,ovEdge0,ovEdge2],[1],[⟨3,1⟩],[]⟩
def overwriteRestoreKernel (ws : List OperandWitness) : FusedKernel :=
  ⟨⟨fun s => wrongPortRead (restore2Op.run (clobber2Op.run (copyProdOp.run s))),
      [toyTx 0,toyTx 2,toyTx 3,toyTx 1],[]⟩,[],
    [⟨0,copyProdOp.run,[]⟩,⟨1,clobber2Op.run,[]⟩,⟨2,restore2Op.run,[]⟩,⟨3,wrongPortRead,[]⟩],
    [],[],ws⟩

theorem stale_producer_across_overwrite_rejected (rv : Option Nat) (budget : Nat) :
    ¬ FusionTile overwriteRestoreGraph [0,1,2,3]
      (overwriteRestoreKernel [OperandWitness.alias 3 1 2 0 0 0 0 rv]) [4]
      [toyTx 0,toyTx 2,toyTx 3,toyTx 1] [] [] budget := by
  intro h
  obtain ⟨op,hop,_,_,hread,_,_⟩ :=
    h.allCheckpointsFaithful ⟨3,wrongPortRead,[]⟩ (by simp [overwriteRestoreKernel])
  simp [overwriteRestoreGraph] at hop; subst hop
  have hr2 : readsPortFor wrongPortRead 1 2 :=
    ⟨⟨fun i => if i = 2 then 1 else 0,by simp [wrongPortRead]⟩,fun _ => 0,0,1,by simp [wrongPortRead]⟩
  rcases hread 1 2 hr2 with horig | ⟨origPort,origProd,origVer,realProd,realVer,hval⟩
  · rcases horig with ⟨_,s,v1,v2,hdiff⟩; simp [depRead] at hdiff
  · have hw := hval.1; simp [overwriteRestoreKernel] at hw
    obtain ⟨rfl,rfl,rfl,rfl,rfl⟩ := hw
    have hnowr := hval.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
      ⟨1,clobber2Op.run,[]⟩
      (by change Checkpoint.mk 1 clobber2Op.run [] ∈
            [Checkpoint.mk 0 copyProdOp.run [], Checkpoint.mk 1 clobber2Op.run [],
             Checkpoint.mk 2 restore2Op.run [], Checkpoint.mk 3 depRead.run []]; simp)
      (by decide) (by decide)
    exact hnowr ⟨fun _ => 0,by simp [clobber2Op]⟩

theorem reaching_producer_alias_positive :
    FusionTile overwriteRestoreGraph [0,1,2,3]
      (overwriteRestoreKernel [OperandWitness.alias 3 1 2 0 0 0 2 (some 99)]) [4]
      [toyTx 0,toyTx 2,toyTx 3,toyTx 1] [] [] 0 := by
  let ws := [OperandWitness.alias 3 1 2 0 0 0 2 (some 99)]
  have hfinCopy : finiteReadSupport copyProdOp.run := by
    refine ⟨[5],fun q => ⟨fun h => ?_,fun ⟨s,v1,v2,hr⟩ => ?_⟩,fun s1 s2 hagree p ⟨s0,hs0⟩ => ?_⟩
    · simp at h; subst h; exact ⟨fun _ => 0,0,1,Or.inl ⟨0,by decide,by simp [copyProdOp]⟩⟩
    · simp only [List.mem_singleton]
      rcases hr with ⟨p,hpq,hdiff⟩ | ⟨⟨sw,hsw⟩,hdiff⟩
      · by_cases hp0 : p = 0
        · subst hp0
          by_cases hq5 : q = 5
          · exact hq5
          · simp [copyProdOp,Ne.symm hq5] at hdiff
        · by_cases hp2 : p = 2
          · subst hp2
            by_cases hq5 : q = 5
            · exact hq5
            · simp [copyProdOp,Ne.symm hq5] at hdiff
          · simp [copyProdOp,hp0,hp2,hpq] at hdiff
      · by_cases hq0 : q = 0
        · subst hq0; simp [copyProdOp] at hdiff
        · by_cases hq2 : q = 2
          · subst hq2; simp [copyProdOp] at hdiff
          · simp [copyProdOp,hq0,hq2] at hsw
    · by_cases hp0 : p = 0
      · subst hp0; simpa [copyProdOp] using hagree 5 (by simp)
      · by_cases hp2 : p = 2
        · subst hp2; simpa [copyProdOp] using hagree 5 (by simp)
        · simp [copyProdOp,hp0,hp2] at hs0
  have hfinClob : finiteReadSupport clobber2Op.run := by
    refine ⟨[5],fun q => ⟨fun h => ?_,fun ⟨s,v1,v2,hr⟩ => ?_⟩,fun s1 s2 hagree p ⟨s0,hs0⟩ => ?_⟩
    · simp at h; subst h; exact ⟨fun _ => 0,0,1,Or.inl ⟨2,by decide,by simp [clobber2Op]⟩⟩
    · simp only [List.mem_singleton]
      rcases hr with ⟨p,hpq,hdiff⟩ | ⟨⟨sw,hsw⟩,hdiff⟩
      · by_cases hp2 : p = 2
        · subst hp2
          by_cases hq5 : q = 5
          · exact hq5
          · simp [clobber2Op,Ne.symm hq5] at hdiff
        · simp [clobber2Op,hp2,hpq] at hdiff
      · by_cases hq2 : q = 2
        · subst hq2; simp [clobber2Op] at hdiff
        · simp [clobber2Op,hq2] at hsw
    · by_cases hp2 : p = 2
      · subst hp2; simpa [clobber2Op] using hagree 5 (by simp)
      · simp [clobber2Op,hp2] at hs0
  have hfinRest : finiteReadSupport restore2Op.run := by
    refine ⟨[5],fun q => ⟨fun h => ?_,fun ⟨s,v1,v2,hr⟩ => ?_⟩,fun s1 s2 hagree p ⟨s0,hs0⟩ => ?_⟩
    · simp at h; subst h; exact ⟨fun _ => 0,0,1,Or.inl ⟨2,by decide,by simp [restore2Op]⟩⟩
    · simp only [List.mem_singleton]
      rcases hr with ⟨p,hpq,hdiff⟩ | ⟨⟨sw,hsw⟩,hdiff⟩
      · by_cases hp2 : p = 2
        · subst hp2
          by_cases hq5 : q = 5
          · exact hq5
          · simp [restore2Op,Ne.symm hq5] at hdiff
        · simp [restore2Op,hp2,hpq] at hdiff
      · by_cases hq2 : q = 2
        · subst hq2; simp [restore2Op] at hdiff
        · simp [restore2Op,hq2] at hsw
    · by_cases hp2 : p = 2
      · subst hp2; simpa [restore2Op] using hagree 5 (by simp)
      · simp [restore2Op,hp2] at hs0
  have hfinDep : finiteReadSupport depRead.run := by
    refine ⟨[0],fun q => ⟨fun h => ?_,fun ⟨s,v1,v2,hr⟩ => ?_⟩,fun s1 s2 hagree p ⟨s0,hs0⟩ => ?_⟩
    · simp at h; subst h; exact ⟨fun _ => 0,0,1,Or.inl ⟨1,by decide,by simp [depRead]⟩⟩
    · simp only [List.mem_singleton]
      rcases hr with ⟨p,hpq,hdiff⟩ | ⟨⟨sw,hsw⟩,hdiff⟩
      · by_cases hp1 : p = 1
        · subst hp1
          by_cases hq0 : q = 0
          · exact hq0
          · simp [depRead,Ne.symm hq0] at hdiff
        · simp [depRead,hp1,hpq] at hdiff
      · by_cases hq1 : q = 1
        · subst hq1; simp [depRead] at hdiff
        · simp [depRead,hq1] at hsw
    · by_cases hp1 : p = 1
      · subst hp1; simpa [depRead] using hagree 0 (by simp)
      · simp [depRead,hp1] at hs0
  have hfinWrong : finiteReadSupport wrongPortRead := by
    refine ⟨[2],fun q => ⟨fun h => ?_,fun ⟨s,v1,v2,hr⟩ => ?_⟩,fun s1 s2 hagree p ⟨s0,hs0⟩ => ?_⟩
    · simp at h; subst h; exact ⟨fun _ => 0,0,1,Or.inl ⟨1,by decide,by simp [wrongPortRead]⟩⟩
    · simp only [List.mem_singleton]
      rcases hr with ⟨p,hpq,hdiff⟩ | ⟨⟨sw,hsw⟩,hdiff⟩
      · by_cases hp1 : p = 1
        · subst hp1
          by_cases hq2 : q = 2
          · exact hq2
          · simp [wrongPortRead,Ne.symm hq2] at hdiff
        · simp [wrongPortRead,hp1,hpq] at hdiff
      · by_cases hq1 : q = 1
        · subst hq1; simp [wrongPortRead] at hdiff
        · simp [wrongPortRead,hq1] at hsw
    · by_cases hp1 : p = 1
      · subst hp1; simpa [wrongPortRead] using hagree 2 (by simp)
      · simp [wrongPortRead,hp1] at hs0
  have hnotDis0 : ¬ EdgeDischarged overwriteRestoreGraph (overwriteRestoreKernel ws) ovEdge0 := by
    rintro ⟨opU,opV,hu,hv,indep,_⟩
    simp [overwriteRestoreGraph,ovEdge0] at hu hv; subst hu; subst hv
    have bad := indep.1 (fun _ => 0) 7 1 (by decide)
    simp [depRead,ovEdge0] at bad
  have hnotDis2 : ¬ EdgeDischarged overwriteRestoreGraph (overwriteRestoreKernel ws) ovEdge2 := by
    rintro ⟨_,_,_,_,_,_,cu,hcu,hcuo,cv,hcv,hcvo,indep,_⟩
    simp [overwriteRestoreKernel,ovEdge2] at hcv hcvo
    rcases hcv with rfl | rfl | rfl | rfl
    · simp at hcvo
    · simp at hcvo
    · simp at hcvo
    · have bad := indep.1 (fun _ => 0) 7 1 (by decide)
      simp [wrongPortRead,ovEdge2] at bad
  have hvalidAlias : ValidAliasWitness overwriteRestoreGraph (overwriteRestoreKernel ws) [4]
      ⟨3,wrongPortRead,[]⟩ depRead 1 2 0 0 0 2 (some 99) := by
    refine ⟨by simp [overwriteRestoreKernel,ws],
      ⟨⟨fun i => if i = 0 then 1 else 0,by simp [depRead]⟩,fun _ => 0,0,1,by simp [depRead]⟩,
      by simp [overwriteRestoreGraph],by decide,by decide,
      ⟨copyProdOp,rfl,⟨fun i => if i = 5 then 1 else 0,by simp [copyProdOp]⟩⟩,
      ⟨⟨0,copyProdOp.run,[]⟩,by simp [overwriteRestoreGraph,overwriteRestoreKernel,newBody],rfl,
        ⟨fun i => if i = 5 then 1 else 0,by simp [copyProdOp]⟩⟩,
      ⟨ovEdge0,by simp [overwriteRestoreGraph],rfl,rfl,rfl,rfl,hnotDis0⟩,
      fun e he hd hp _ => by
        simp [overwriteRestoreGraph] at he
        rcases he with rfl | rfl | rfl | rfl <;>
          simp [ovLink01,ovLink12,ovEdge0,ovEdge2] at hd hp ⊢,
      fun m hm h1 h2 => by
        simp [overwriteRestoreGraph,overwriteRestoreKernel,newBody,ordinary] at hm h1 h2
        rcases hm with rfl | rfl | rfl | rfl
        · exact absurd h1 (by decide)
        · rintro ⟨s,hs⟩; simp [clobber2Op] at hs
        · rintro ⟨s,hs⟩; simp [restore2Op] at hs
        · exact absurd h2 (by decide),
      fun m hm h1 h2 => by
        change m ∈ [⟨0,copyProdOp.run,[]⟩,⟨1,clobber2Op.run,[]⟩,⟨2,restore2Op.run,[]⟩,⟨3,depRead.run,[]⟩] at hm
        simp at hm
        rcases hm with rfl | rfl | rfl | rfl
        · exact absurd h1 (by decide)
        · rintro ⟨s,hs⟩; simp [clobber2Op] at hs
        · rintro ⟨s,hs⟩; simp [restore2Op] at hs
        · exact absurd h2 (by decide),
      by simp [overwriteRestoreGraph],by decide,by decide,
      ⟨restore2Op,rfl,⟨fun i => if i = 5 then 1 else 0,by simp [restore2Op]⟩⟩,
      ⟨⟨2,restore2Op.run,[]⟩,by simp [overwriteRestoreGraph,overwriteRestoreKernel,newBody],rfl,
        ⟨fun i => if i = 5 then 1 else 0,by simp [restore2Op]⟩⟩,
      ⟨⟨ovEdge2,by simp [overwriteRestoreGraph],rfl,rfl,rfl,rfl,hnotDis2⟩,
       fun eR heR hd hp _ => by
        simp [overwriteRestoreGraph] at heR
        rcases heR with rfl | rfl | rfl | rfl <;>
          simp [ovLink01,ovLink12,ovEdge0,ovEdge2] at hd hp ⊢⟩,
      fun m hm h1 h2 => by
        simp [overwriteRestoreGraph,overwriteRestoreKernel,newBody,ordinary] at hm h1 h2
        rcases hm with rfl | rfl | rfl | rfl <;> first | exact absurd h1 (by decide) | exact absurd h2 (by decide),
      fun m hm h1 h2 => by
        change m ∈ [⟨0,copyProdOp.run,[]⟩,⟨1,clobber2Op.run,[]⟩,⟨2,restore2Op.run,[]⟩,⟨3,depRead.run,[]⟩] at hm
        simp at hm
        rcases hm with rfl | rfl | rfl | rfl <;> first | exact absurd h1 (by decide) | exact absurd h2 (by decide),
      fun s => by simp [overwriteRestoreGraph,overwriteRestoreKernel,newBody,ordinary,stateAfterOrigin,stateBeforeOrigin,copyProdOp,clobber2Op,restore2Op],
      fun s => by simp [overwriteRestoreGraph,overwriteRestoreKernel,newBody,ordinary,stateBeforeOrigin,copyProdOp,clobber2Op,restore2Op],
      fun s => by simp [overwriteRestoreGraph,oldBody,ordinary,stateBeforeOrigin,copyProdOp,clobber2Op,restore2Op],
      fun s => by simp [overwriteRestoreGraph,overwriteRestoreKernel,newBody,ordinary,stateBeforeOrigin,copyProdOp,clobber2Op,restore2Op,depRead,wrongPortRead]⟩
  constructor
  · decide
  · decide
  · intro v hv; simp at hv; rcases hv with rfl | rfl | rfl | rfl <;> decide
  · intro a ha b hb
    simp at ha hb
    have h01 : Path (fun u v => u ∈ [0,1,2,3] ∧ v ∈ [0,1,2,3] ∧ (arc (view overwriteRestoreGraph [0,1,2,3]) u v ∨ arc (view overwriteRestoreGraph [0,1,2,3]) v u)) 0 1 :=
      .one ⟨by simp,by simp,Or.inl (by unfold arc view overwriteRestoreGraph ovLink01; decide)⟩
    have h10 : Path (fun u v => u ∈ [0,1,2,3] ∧ v ∈ [0,1,2,3] ∧ (arc (view overwriteRestoreGraph [0,1,2,3]) u v ∨ arc (view overwriteRestoreGraph [0,1,2,3]) v u)) 1 0 :=
      .one ⟨by simp,by simp,Or.inr (by unfold arc view overwriteRestoreGraph ovLink01; decide)⟩
    have h12 : Path (fun u v => u ∈ [0,1,2,3] ∧ v ∈ [0,1,2,3] ∧ (arc (view overwriteRestoreGraph [0,1,2,3]) u v ∨ arc (view overwriteRestoreGraph [0,1,2,3]) v u)) 1 2 :=
      .one ⟨by simp,by simp,Or.inl (by unfold arc view overwriteRestoreGraph ovLink12; decide)⟩
    have h21 : Path (fun u v => u ∈ [0,1,2,3] ∧ v ∈ [0,1,2,3] ∧ (arc (view overwriteRestoreGraph [0,1,2,3]) u v ∨ arc (view overwriteRestoreGraph [0,1,2,3]) v u)) 2 1 :=
      .one ⟨by simp,by simp,Or.inr (by unfold arc view overwriteRestoreGraph ovLink12; decide)⟩
    have h23 : Path (fun u v => u ∈ [0,1,2,3] ∧ v ∈ [0,1,2,3] ∧ (arc (view overwriteRestoreGraph [0,1,2,3]) u v ∨ arc (view overwriteRestoreGraph [0,1,2,3]) v u)) 2 3 :=
      .one ⟨by simp,by simp,Or.inl (by unfold arc view overwriteRestoreGraph ovEdge2; decide)⟩
    have h32 : Path (fun u v => u ∈ [0,1,2,3] ∧ v ∈ [0,1,2,3] ∧ (arc (view overwriteRestoreGraph [0,1,2,3]) u v ∨ arc (view overwriteRestoreGraph [0,1,2,3]) v u)) 3 2 :=
      .one ⟨by simp,by simp,Or.inr (by unfold arc view overwriteRestoreGraph ovEdge2; decide)⟩
    have h03 : Path (fun u v => u ∈ [0,1,2,3] ∧ v ∈ [0,1,2,3] ∧ (arc (view overwriteRestoreGraph [0,1,2,3]) u v ∨ arc (view overwriteRestoreGraph [0,1,2,3]) v u)) 0 3 :=
      .one ⟨by simp,by simp,Or.inl (by unfold arc view overwriteRestoreGraph ovEdge0; decide)⟩
    have h30 : Path (fun u v => u ∈ [0,1,2,3] ∧ v ∈ [0,1,2,3] ∧ (arc (view overwriteRestoreGraph [0,1,2,3]) u v ∨ arc (view overwriteRestoreGraph [0,1,2,3]) v u)) 3 0 :=
      .one ⟨by simp,by simp,Or.inr (by unfold arc view overwriteRestoreGraph ovEdge0; decide)⟩
    rcases ha with rfl | rfl | rfl | rfl <;> rcases hb with rfl | rfl | rfl | rfl
    · exact Or.inl rfl
    · exact Or.inr h01
    · exact Or.inr (.snoc h01 ⟨by simp,by simp,Or.inl (by unfold arc view overwriteRestoreGraph ovLink12; decide)⟩)
    · exact Or.inr h03
    · exact Or.inr h10
    · exact Or.inl rfl
    · exact Or.inr h12
    · exact Or.inr (.snoc h12 ⟨by simp,by simp,Or.inl (by unfold arc view overwriteRestoreGraph ovEdge2; decide)⟩)
    · exact Or.inr (.snoc h21 ⟨by simp,by simp,Or.inr (by unfold arc view overwriteRestoreGraph ovLink01; decide)⟩)
    · exact Or.inr h21
    · exact Or.inl rfl
    · exact Or.inr h23
    · exact Or.inr h30
    · exact Or.inr (.snoc h30 ⟨by simp,by simp,Or.inl (by unfold arc view overwriteRestoreGraph ovLink01; decide)⟩)
    · exact Or.inr h32
    · exact Or.inl rfl
  · intro u v h
    simp [arc,view,overwriteRestoreGraph,ovLink01,ovLink12,ovEdge0,ovEdge2] at h
    rcases h with ⟨rfl,rfl⟩ | ⟨rfl,rfl⟩ | ⟨rfl,rfl⟩ | ⟨rfl,rfl⟩ <;> decide
  · intro a b c ha hc p q
    have hlt : ∀ u v, arc (view overwriteRestoreGraph [0,1,2,3]) u v → u < v := by
      intro u v h
      simp [arc,view,overwriteRestoreGraph,ovLink01,ovLink12,ovEdge0,ovEdge2] at h
      rcases h with ⟨rfl,rfl⟩ | ⟨rfl,rfl⟩ | ⟨rfl,rfl⟩ | ⟨rfl,rfl⟩ <;> decide
    have lt1 := path_increases id hlt p
    have lt2 := path_increases id hlt q
    simp only [id] at lt1 lt2
    simp [view] at ha hc ⊢; omega
  · rfl
  · exact .refl _
  · intro a b h
    obtain ⟨neq,u,v,e,rfl,rfl⟩ := h
    simp [arc,view,overwriteRestoreGraph,ovLink01,ovLink12,ovEdge0,ovEdge2] at e
    rcases e with ⟨rfl,rfl⟩ | ⟨rfl,rfl⟩ | ⟨rfl,rfl⟩ | ⟨rfl,rfl⟩ <;> simp [rep,view] at neq
  · exact .refl _
  · exact .refl _
  · decide
  · intro s e he; simp [boundary,overwriteRestoreGraph,ovLink01,ovLink12,ovEdge0,ovEdge2] at he
  · intro s p hp
    simp [boundary,overwriteRestoreGraph,ovLink01,ovLink12,ovEdge0,ovEdge2] at hp
    subst hp
    simp [rewriteOps,overwriteRestoreGraph,overwriteRestoreKernel,runOps,copyProdOp,clobber2Op,restore2Op,depRead,wrongPortRead]
  · simp [obsPoints,boundary,overwriteRestoreGraph,ovLink01,ovLink12,ovEdge0,ovEdge2]
  · exact .refl _
  · intro e he _ _
    simp [overwriteRestoreGraph] at he
    rcases he with rfl | rfl | rfl | rfl <;> exact Or.inl (by decide)
  · intro e he _ _ _
    simp [overwriteRestoreGraph] at he
    rcases he with rfl | rfl | rfl | rfl
    · refine ⟨fun s => by simp [overwriteRestoreGraph,overwriteRestoreKernel,oldBody,newBody,ordinary,stateAfterOrigin,stateBeforeOrigin,copyProdOp,clobber2Op,restore2Op,ovLink01],
        ⟨copyProdOp,rfl,⟨0,copyProdOp.run,[]⟩,by simp [overwriteRestoreKernel],rfl,fun s p => by simp⟩,
        ⟨clobber2Op,rfl,⟨1,clobber2Op.run,[]⟩,by simp [overwriteRestoreKernel],rfl,fun s p => by simp⟩⟩
    · refine ⟨fun s => by simp [overwriteRestoreGraph,overwriteRestoreKernel,oldBody,newBody,ordinary,stateAfterOrigin,stateBeforeOrigin,copyProdOp,clobber2Op,restore2Op,ovLink12],
        ⟨clobber2Op,rfl,⟨1,clobber2Op.run,[]⟩,by simp [overwriteRestoreKernel],rfl,fun s p => by simp⟩,
        ⟨restore2Op,rfl,⟨2,restore2Op.run,[]⟩,by simp [overwriteRestoreKernel],rfl,fun s p => by simp⟩⟩
    · refine ⟨fun s => by simp [overwriteRestoreGraph,overwriteRestoreKernel,oldBody,newBody,ordinary,stateAfterOrigin,stateBeforeOrigin,copyProdOp,clobber2Op,restore2Op,depRead,wrongPortRead,ovEdge0],
        ⟨copyProdOp,rfl,⟨0,copyProdOp.run,[]⟩,by simp [overwriteRestoreKernel],rfl,fun s p => by simp⟩,
        ⟨depRead,rfl,⟨3,wrongPortRead,[]⟩,by simp [overwriteRestoreKernel],rfl,fun s p => by
          by_cases hp1 : p = 1 <;>
            simp [overwriteRestoreGraph,overwriteRestoreKernel,newBody,ordinary,stateBeforeOrigin,copyProdOp,clobber2Op,restore2Op,depRead,wrongPortRead,ovEdge0,hp1]⟩⟩
    · refine ⟨fun s => by simp [overwriteRestoreGraph,overwriteRestoreKernel,oldBody,newBody,ordinary,stateAfterOrigin,stateBeforeOrigin,copyProdOp,clobber2Op,restore2Op,depRead,wrongPortRead,ovEdge2],
        ⟨restore2Op,rfl,⟨2,restore2Op.run,[]⟩,by simp [overwriteRestoreKernel],rfl,fun s p => by simp⟩,
        ⟨depRead,rfl,⟨3,wrongPortRead,[]⟩,by simp [overwriteRestoreKernel],rfl,fun s p => by
          by_cases hp1 : p = 1 <;>
            simp [overwriteRestoreGraph,overwriteRestoreKernel,newBody,ordinary,stateBeforeOrigin,copyProdOp,clobber2Op,restore2Op,depRead,wrongPortRead,ovEdge2,hp1]⟩⟩
  · intro e he _ s
    simp [overwriteRestoreGraph] at he
    rcases he with rfl | rfl | rfl | rfl <;>
      simp [overwriteRestoreGraph,overwriteRestoreKernel,oldBody,newBody,ordinary,stateAfterOrigin,stateBeforeOrigin,
        copyProdOp,clobber2Op,restore2Op,ovLink01,ovLink12,ovEdge0,ovEdge2]
  · intro c hc
    simp [overwriteRestoreKernel] at hc
    rcases hc with rfl | rfl | rfl | rfl
    · exact ⟨copyProdOp,rfl,hfinCopy,fun _ h => h,fun _ _ h => Or.inl h,fun _ _ h hnot => absurd h hnot,fun s p => by simp⟩
    · exact ⟨clobber2Op,rfl,hfinClob,fun _ h => h,fun _ _ h => Or.inl h,fun _ _ h hnot => absurd h hnot,fun s p => by simp⟩
    · exact ⟨restore2Op,rfl,hfinRest,fun _ h => h,fun _ _ h => Or.inl h,fun _ _ h hnot => absurd h hnot,fun s p => by simp⟩
    · refine ⟨depRead,rfl,hfinWrong,fun p ⟨s0,hs0⟩ => ?_,fun p q hrc => ?_,fun p q0 hro _ => ?_,fun s p => by
        by_cases hp1 : p = 1 <;>
          simp [overwriteRestoreGraph,overwriteRestoreKernel,newBody,ordinary,stateBeforeOrigin,copyProdOp,clobber2Op,restore2Op,depRead,wrongPortRead,hp1]⟩
      · by_cases hp1 : p = 1
        · subst hp1; exact ⟨fun i => if i = 0 then 1 else 0,by simp [depRead]⟩
        · simp [wrongPortRead,hp1] at hs0
      · rcases hrc with ⟨⟨s0,hs0⟩,s,v1,v2,hdiff⟩
        have hp1 : p = 1 := Classical.byContradiction (fun hne => by simp [wrongPortRead,hne] at hs0)
        subst hp1
        have hq2 : q = 2 := Classical.byContradiction (fun hne => by simp [wrongPortRead,Ne.symm hne] at hdiff)
        subst hq2
        exact Or.inr ⟨0,0,0,2,some 99,hvalidAlias⟩
      · rcases hro with ⟨⟨s0,hs0⟩,s,v1,v2,hdiff⟩
        have hp1 : p = 1 := Classical.byContradiction (fun hne => by simp [depRead,hne] at hs0)
        subst hp1
        have hq0 : q0 = 0 := Classical.byContradiction (fun hne => by simp [depRead,Ne.symm hne] at hdiff)
        subst hq0
        exact Or.inl ⟨2,0,0,2,some 99,
          ⟨⟨fun i => if i = 2 then 1 else 0,by simp [wrongPortRead]⟩,fun _ => 0,0,1,by simp [wrongPortRead]⟩,
          hvalidAlias⟩
  · intro op hop
    simp [overwriteRestoreGraph] at hop
    rcases hop with rfl | rfl | rfl | rfl
    · exact finiteReadSupport_imp_readDetermined hfinCopy
    · exact finiteReadSupport_imp_readDetermined hfinClob
    · exact finiteReadSupport_imp_readDetermined hfinRest
    · exact finiteReadSupport_imp_readDetermined hfinDep
  · intro op hop
    simp [overwriteRestoreGraph] at hop
    rcases hop with rfl | rfl | rfl | rfl
    · exact hfinCopy
    · exact hfinClob
    · exact hfinRest
    · exact hfinDep
  · intro u v huv hv hinv
    simp [overwriteRestoreGraph] at hv
    have hu : u = 0 ∨ u = 1 ∨ u = 2 := by omega
    have hv' : v = 1 ∨ v = 2 ∨ v = 3 := by omega
    rcases hu with rfl | rfl | rfl <;> rcases hv' with rfl | rfl | rfl <;>
      first | omega | (exact absurd hinv (by decide))
  · intro c hc
    simp [overwriteRestoreKernel] at hc
    rcases hc with rfl | rfl | rfl | rfl
    · exact ⟨copyProdOp,rfl,fun s p => by simp,fun s p _ => by simp [overwriteRestoreGraph,overwriteRestoreKernel,oldBody,newBody,ordinary,stateBeforeOrigin]⟩
    · exact ⟨clobber2Op,rfl,fun s p => by simp,fun s p _ => by simp [overwriteRestoreGraph,overwriteRestoreKernel,oldBody,newBody,ordinary,stateBeforeOrigin]⟩
    · exact ⟨restore2Op,rfl,fun s p => by simp,fun s p _ => by simp [overwriteRestoreGraph,overwriteRestoreKernel,oldBody,newBody,ordinary,stateBeforeOrigin]⟩
    · refine ⟨depRead,rfl,fun s p => ?_,fun s p _ => ?_⟩ <;>
        (by_cases hp1 : p = 1 <;>
          simp [overwriteRestoreGraph,overwriteRestoreKernel,oldBody,newBody,ordinary,stateBeforeOrigin,copyProdOp,clobber2Op,restore2Op,depRead,wrongPortRead,hp1])
  · intro s; rfl
  · rfl
  · intro s
    simp [obsPoints,boundary,overwriteRestoreGraph,ovLink01,ovLink12,ovEdge0,ovEdge2,obsTrace,traceWithin,
      oldBody,newBody,ordinary,overwriteRestoreKernel,copyProdOp,clobber2Op,restore2Op,depRead,wrongPortRead]
  · rfl
  · rfl
  · exact .refl _
  · decide
  · decide
  · intro t ht; simp at ht

def wrongFoldLitRun : State → State := fun s p => if p = 1 then 8 else s p
def wrongFoldLitKernel : FusedKernel :=
  ⟨⟨fun s => wrongFoldLitRun (depWrite.run s),[toyTx 0,toyTx 1],[]⟩,[],
    [⟨0,depWrite.run,[]⟩,⟨1,wrongFoldLitRun,[]⟩],[],[],[OperandWitness.fold 1 1 0 0 0 7]⟩

theorem wrong_fold_literal_rejected (budget : Nat) :
    ¬ FusionTile depGraph [0,1] wrongFoldLitKernel [2] [toyTx 0,toyTx 1] [] [] budget := by
  intro h
  obtain ⟨op,hop,_,_,_,hdrop,_⟩ := h.allCheckpointsFaithful ⟨1,wrongFoldLitRun,[]⟩ (by simp [wrongFoldLitKernel])
  simp [depGraph] at hop; subst hop
  have hr0 : readsPortFor depRead.run 1 0 :=
    ⟨⟨fun i => if i = 0 then 1 else 0,by simp [depRead]⟩,fun _ => 0,0,1,by simp [depRead]⟩
  have hnr0 : ¬ readsPortFor wrongFoldLitRun 1 0 := by
    rintro ⟨_,s,v1,v2,hdiff⟩; simp [wrongFoldLitRun] at hdiff
  rcases hdrop 1 0 hr0 hnr0 with ⟨_,_,_,_,_,_,hw⟩ | ⟨_,_,_,hw⟩
  · simp [ValidAliasWitness,wrongFoldLitKernel] at hw
  · have heval := hw.2.2.2.2.2.2.2.2.2.2.2.2.2.2 (fun _ => 0)
    simp [depGraph,wrongFoldLitKernel,newBody,ordinary,stateBeforeOrigin,depWrite,depRead,wrongFoldLitRun] at heval

/-! INV-KHOP-OFFLOAD-CONSERVATION. Hop payloads, publication, leases, periods, and restart. -/

abbrev Interval := Nat × Nat
inductive Tiles : Nat → List Interval → Nat → Prop where
  | stop (a) : Tiles a [] a
  | next {a b c xs} : a<b → Tiles b xs c → Tiles a ((a,b)::xs) c
def volume (xs : List Interval) := sumList (xs.map (fun (a,b) => b-a))
theorem tiled_volume {a xs b} (h : Tiles a xs b) : a+volume xs=b := by
  induction h with
  | stop => simp [volume,sumList]
  | next _ _ ih => simp [volume,sumList] at *; omega
theorem khop (s : Nat) (hs : List (List Interval))
    (ok : ∀ h ∈ hs, Tiles 0 h s) :
    sumList (hs.map volume) = hs.length*s := by
  induction hs with
  | nil => simp [sumList]
  | cons h hs ih =>
    have hv := tiled_volume (ok h (by simp))
    have ht := ih (fun x hx => ok x (by simp [hx]))
    simp [sumList,Nat.succ_mul] at *
    omega

structure Leg where
  (lo hi start finish version : Nat)
  deriving DecidableEq
def overlaps (x y : Leg) := x.lo < y.hi ∧ y.lo < x.hi
def Follows (xs ys : List Leg) :=
  (∀ y ∈ ys, ∀ b, y.lo ≤ b → b < y.hi →
    ∃ x ∈ xs, x.lo ≤ b ∧ b < x.hi ∧ x.version=y.version) ∧
  ∀ x ∈ xs, ∀ y ∈ ys, overlaps x y → x.version=y.version ∧ x.finish≤y.start
def arrival (xs : List Leg) (y : Leg) :=
  maxList ((xs.filter (fun x => decide (x.lo < y.hi ∧ y.lo < x.hi))).map Leg.finish)

theorem forward_causal (xs ys : List Leg)
    (up : ∀ y ∈ ys, ∀ b, y.lo ≤ b → b < y.hi →
      ∃ x ∈ xs, x.lo ≤ b ∧ b < x.hi ∧ x.version=y.version)
    (same : ∀ x ∈ xs, ∀ y ∈ ys, overlaps x y → x.version=y.version)
    (ready : ∀ y ∈ ys, arrival xs y ≤ y.start) : Follows xs ys := by
  refine ⟨up,?_⟩
  intro x hx y hy ov
  refine ⟨same x hx y hy ov,?_⟩
  have en : x.finish ∈ ((xs.filter
       (fun a => decide (a.lo < y.hi ∧ y.lo < a.hi))).map Leg.finish) :=
    List.mem_map.mpr ⟨x,by simp [List.mem_filter,hx,ov.1,ov.2],rfl⟩
  exact Nat.le_trans (finite_max_upper_bound.mp (Nat.le_refl _) _ en) (ready y hy)

theorem absent_producer : ¬ Follows [] [⟨0,2,2,3,7⟩] := by
  intro h
  obtain ⟨x,hx,_⟩ := h.1 ⟨0,2,2,3,7⟩ (by simp) 0 (by decide) (by decide)
  simp at hx
theorem wrong_hop_version : ¬ Follows [⟨0,4,0,2,6⟩] [⟨0,2,2,3,7⟩] := by
  intro h
  obtain ⟨x,hx,_,_,hv⟩ := h.1 ⟨0,2,2,3,7⟩ (by simp) 0 (by decide) (by decide)
  simp at hx; subst hx
  contradiction

structure Attempt where
  attemptId : Nat
  key : Delivery
  leg : Leg
  failedBytes : Nat
  committed : Bool
def Attempt.region (a : Attempt) : Interval := (a.leg.lo,a.leg.hi)
def sent (a : Attempt) := if a.committed then a.region.2-a.region.1 else a.failedBytes
def completions (xs : List Attempt) := xs.filter Attempt.committed
def success (xs : List Attempt) := (completions xs).map Attempt.region
def waste (xs : List Attempt) := sumList (xs.map (fun a => if a.committed then 0 else a.failedBytes))
def keyed (xs : List Attempt) := (completions xs).map (fun a => (a.key,a.region))
def successfulLegs (xs : List Attempt) := (completions xs).map Attempt.leg
def payloadAttempts (xs : List Attempt) := xs.filter (fun a => 0 < sent a)
def payloadLegs (xs : List Attempt) := (payloadAttempts xs).map Attempt.leg

structure ChunkOK (key : Delivery) (s : Nat) (xs : List Attempt) : Prop where
  attemptIds : (xs.map Attempt.attemptId).Nodup
  identity : ∀ a ∈ xs, a.key=key ∧ a.leg.version=key.2.1
  valid : ∀ a ∈ xs, a.leg.lo < a.leg.hi ∧ a.leg.hi ≤ s ∧ a.leg.start ≤ a.leg.finish
  payloadBound : ∀ a ∈ xs,
    (a.committed = true → a.failedBytes = 0) ∧
    (a.committed = false → a.failedBytes = a.leg.hi - a.leg.lo)
  coverage : ∃ ordered, (success xs).Perm ordered ∧ Tiles 0 ordered s
  unique : (keyed xs).Nodup

theorem attempt_sent_eq_interval_width {key s xs} (h : ChunkOK key s xs) :
    ∀ a ∈ xs, sent a = a.leg.hi - a.leg.lo := by
  intro a ha
  obtain ⟨_,hf⟩ := h.payloadBound a ha
  cases hc : a.committed
  · simp [sent,hc,hf hc]
  · simp [sent,hc,Attempt.region]

structure Hop where
  (src dst readTier writeTier : Nat)
  attempts : List Attempt
  (reads writes : List Nat)
def byteList (xs : List Attempt) := (success xs).map (fun (a,b) => b-a)
structure HopOK (key : Delivery) (s : Nat) (h : Hop) extends ChunkOK key s h.attempts : Prop where
  readBinding : h.readTier=h.src ∧ h.reads=byteList h.attempts
  writeBinding : h.writeTier=h.dst ∧ h.writes=byteList h.attempts

theorem attempt_uniqueness (need : List (Delivery × Interval)) (xs : List Attempt)
    (once : need.Nodup) (counts : ∀ k, inventory k need = inventory k (keyed xs)) :
    need.Perm (keyed xs) ∧ (keyed xs).Nodup := by
  have p := List.perm_iff_count.mpr counts
  exact ⟨p,p.nodup_iff.mp once⟩

theorem attempt_accounting (xs : List Attempt) :
    sumList (xs.map sent) = volume (success xs)+waste xs := by
  induction xs with
  | nil => rfl
  | cons a xs ih =>
    cases h : a.committed <;> simp [success,completions,waste,volume,sumList,sent,h] at * <;> omega

theorem sum_perm {xs ys : List Nat} (p : xs.Perm ys) : sumList xs = sumList ys := by
  induction p with
  | nil => rfl
  | cons _ _ ih => simp [sumList,ih]
  | swap => simp [sumList]; omega
  | trans _ _ a b => exact a.trans b

theorem hop_volume {key s xs} (h : ChunkOK key s xs) : volume (success xs)=s := by
  obtain ⟨o,p,t⟩ := h.coverage
  have eqv := sum_perm (p.map (fun a => a.2-a.1))
  simpa [volume,←eqv] using tiled_volume t

def endpointService (reads writes : List Nat) := reads.sum + writes.sum
def linked (hs : List Hop) :=
  ((hs.flatMap Hop.attempts).map Attempt.attemptId).Nodup ∧
  ∀ p ∈ pairs hs, p.1.dst=p.2.src ∧
    Follows (successfulLegs p.1.attempts) (payloadLegs p.2.attempts) ∧
    ∀ d ∈ payloadAttempts p.2.attempts, ∀ b, d.leg.lo ≤ b → b < d.leg.hi →
      ∃ u ∈ completions p.1.attempts, u.key = d.key ∧
        u.leg.lo ≤ b ∧ b < u.leg.hi ∧ u.leg.version = d.leg.version ∧
        u.leg.finish ≤ d.leg.start

theorem linked_implies_successful_follows (key : Delivery) (s : Nat) {hs : List Hop}
    (ok : ∀ h ∈ hs, HopOK key s h) (links : linked hs) :
    ∀ p ∈ pairs hs, p.1.dst=p.2.src ∧
      Follows (successfulLegs p.1.attempts) (successfulLegs p.2.attempts) ∧
      ∀ d ∈ completions p.2.attempts, ∀ b, d.leg.lo ≤ b → b < d.leg.hi →
        ∃ u ∈ completions p.1.attempts, u.key = key ∧ d.key = key ∧
          u.leg.lo ≤ b ∧ b < u.leg.hi ∧ u.leg.version = key.2.1 ∧
          u.leg.finish ≤ d.leg.start := by
  intro p hp
  obtain ⟨dstEq,foll,keyCov⟩ := links.2 p hp
  have h1mem : p.1 ∈ hs := by
    clear ok links dstEq foll keyCov
    induction hs with
    | nil => simp [pairs] at hp
    | cons a tail ih =>
      cases tail with
      | nil => simp [pairs] at hp
      | cons b bs =>
        rcases List.mem_cons.mp hp with rfl | rest
        · exact List.mem_cons_self
        · exact List.mem_cons_of_mem _ (ih rest)
  have h2mem : p.2 ∈ hs := by
    clear ok links dstEq foll keyCov h1mem
    induction hs with
    | nil => simp [pairs] at hp
    | cons a tail ih =>
      cases tail with
      | nil => simp [pairs] at hp
      | cons b bs =>
        rcases List.mem_cons.mp hp with rfl | rest
        · exact List.mem_cons_of_mem _ (List.mem_cons_self)
        · exact List.mem_cons_of_mem _ (ih rest)
  have hop1 := ok p.1 h1mem
  have hop2 := ok p.2 h2mem
  have liftAttempt : ∀ a ∈ completions p.2.attempts, a ∈ payloadAttempts p.2.attempts := by
    intro a ha
    simp only [completions,List.mem_filter] at ha
    have pos : 0 < sent a := by
      have lt := (hop2.valid a ha.1).1
      simp [sent,ha.2,Attempt.region]; omega
    exact List.mem_filter.mpr ⟨ha.1,by simp [pos]⟩
  have lift : ∀ y ∈ successfulLegs p.2.attempts, y ∈ payloadLegs p.2.attempts := by
    intro y hy
    obtain ⟨a,ha,rfl⟩ := List.mem_map.mp hy
    exact List.mem_map.mpr ⟨a,liftAttempt a ha,rfl⟩
  refine ⟨dstEq,⟨fun y hy b hlo hhi => foll.1 y (lift y hy) b hlo hhi,
    fun x hx y hy ov => foll.2 x hx y (lift y hy) ov⟩,?_⟩
  intro d hd b hlo hhi
  obtain ⟨u,hu,hk,ulo,uhi,hv,hfin⟩ := keyCov d (liftAttempt d hd) b hlo hhi
  have hdMem : d ∈ p.2.attempts := (List.mem_filter.mp hd).1
  have huMem : u ∈ p.1.attempts := (List.mem_filter.mp hu).1
  have ⟨hdKey,hdVer⟩ := hop2.identity d hdMem
  have ⟨huKey,huVer⟩ := hop1.identity u huMem
  exact ⟨u,hu,huKey,hdKey,ulo,uhi,huVer,hfin⟩
theorem list_sum (xs : List Nat) : xs.sum = sumList xs := by
  induction xs with
  | nil => rfl
  | cons a xs ih => simp [sumList,ih]
theorem nat_sum_append (a b : List Nat) : (a++b).sum=a.sum+b.sum := by
  induction a with
  | nil => simp
  | cons x xs ih => simp [ih,Nat.add_assoc]
theorem hop_endpoints {key s h} (ok : HopOK key s h) :
    h.reads.sum=s ∧ h.writes.sum=s := by
  have bytes : (byteList h.attempts).sum=s := (list_sum _).trans (hop_volume ok.toChunkOK)
  exact ⟨ok.readBinding.2 ▸ bytes,ok.writeBinding.2 ▸ bytes⟩
theorem hop_service (key : Delivery) (s : Nat) (hs : List Hop)
    (ok : ∀ h ∈ hs, HopOK key s h) (links : linked hs) :
    linked hs ∧ sumList (hs.map (fun h => sumList (h.attempts.map sent))) =
      hs.length*s+sumList (hs.map (fun h => waste h.attempts)) ∧
    endpointService (hs.flatMap Hop.reads) (hs.flatMap Hop.writes) = 2*hs.length*s := by
  refine ⟨links,?_⟩
  clear links
  induction hs with
  | nil => simp [sumList,endpointService]
  | cons h hs ih =>
    have one := ok h (by simp)
    have v := hop_volume one.toChunkOK
    obtain ⟨rd,wr⟩ := hop_endpoints one
    obtain ⟨a,b⟩ := ih (fun x hx => ok x (by simp [hx]))
    constructor
    · simp only [List.map_cons,List.length_cons,sumList,Nat.succ_mul]
      rw [attempt_accounting h.attempts,v,a]
      omega
    · simp only [endpointService] at b ⊢
      simp only [List.flatMap_cons,nat_sum_append,List.length_cons,rd,wr,Nat.mul_succ,Nat.add_mul]
      omega

theorem rechunk :
    Tiles 0 [(0,4)] 4 ∧ Tiles 0 [(0,2),(2,4)] 4 ∧
    Follows [⟨0,4,0,2,7⟩] [⟨0,2,2,3,7⟩,⟨2,4,3,4,7⟩] := by
  refine ⟨.next (by decide) (.stop _),.next (by decide) (.next (by decide) (.stop _)),?_,?_⟩
  · intro y hy b hlo hhi
    simp at hy
    rcases hy with rfl | rfl <;> (dsimp at hlo hhi; exact ⟨⟨0,4,0,2,7⟩,by simp,by dsimp; omega,by dsimp; omega,rfl⟩)
  · simp [overlaps]

def forKey (xs : List Attempt) (key : Delivery) := xs.filter (fun a => a.key == key)
structure FinalBatch where
  needed : List (Delivery × Nat)
  attempts : List Attempt
  route : Delivery → List Hop
  finalHop : Delivery → Hop
  requiredOnce : (needed.map Prod.fst).Nodup
  attemptOnce : (attempts.map Attempt.attemptId).Nodup
  routeAttemptsUnique :
    ((needed.flatMap (fun d => (route d.1).flatMap Hop.attempts)).map Attempt.attemptId).Nodup
  assigned : ∀ a ∈ attempts, a.key ∈ needed.map Prod.fst
  routeOK : ∀ d ∈ needed,
    linked (route d.1) ∧
    (∀ h ∈ route d.1, HopOK d.1 d.2 h) ∧
    (route d.1).getLast? = some (finalHop d.1)
  finalOK : ∀ d ∈ needed, (finalHop d.1).attempts=forKey attempts d.1 ∧
    (finalHop d.1).dst=d.1.2.2.2 ∧ HopOK d.1 d.2 (finalHop d.1)
structure Publication where
  key : Delivery
  (bytes ready : Nat)
  completedIds : List Nat
def assemble (xs : List Attempt) (key : Delivery) : Publication :=
  let parts := forKey xs key
  ⟨key,volume (success parts),maxList ((successfulLegs parts).map Leg.finish),
    (completions parts).map Attempt.attemptId⟩
def publications (b : FinalBatch) := b.needed.map (fun d => assemble b.attempts d.1)

theorem routed_publication_destination (b : FinalBatch) :
    ∀ d ∈ b.needed,
      (b.route d.1).getLast? = some (b.finalHop d.1) ∧
      (b.finalHop d.1).dst = d.1.2.2.2 ∧
      (b.finalHop d.1).writeTier = d.1.2.2.2 ∧
      linked (b.route d.1) ∧
      endpointService ((b.route d.1).flatMap Hop.reads) ((b.route d.1).flatMap Hop.writes) =
        2 * (b.route d.1).length * d.2 := by
  intro d hd
  obtain ⟨links,hopsOK,lastEq⟩ := b.routeOK d hd
  obtain ⟨_,dstEq,fok⟩ := b.finalOK d hd
  have svc := (hop_service d.1 d.2 (b.route d.1) hopsOK links).2.2
  exact ⟨lastEq,dstEq,fok.writeBinding.1.trans dstEq,links,svc⟩

theorem reassembled_publication_bijection (b : FinalBatch) :
    (b.needed.map Prod.fst).Perm ((publications b).map Publication.key) ∧
    ((publications b).map Publication.key).Nodup ∧
    ∀ d ∈ b.needed, (assemble b.attempts d.1).bytes=d.2 := by
  have keys : (publications b).map Publication.key = b.needed.map Prod.fst := by
    simp [publications,assemble,List.map_map,Function.comp_def]
  rw [keys]
  refine ⟨.refl _,b.requiredOnce,?_⟩
  intro d hd
  obtain ⟨parts,_,ok⟩ := b.finalOK d hd
  change volume (success (forKey b.attempts d.1)) = d.2
  rw [←parts]
  exact hop_volume ok.toChunkOK

theorem publication_bijection (b : FinalBatch) :
    (b.needed.map Prod.fst).Perm ((publications b).map Publication.key) ∧
    ((publications b).map Publication.key).Nodup :=
  ⟨(reassembled_publication_bijection b).1,(reassembled_publication_bijection b).2.1⟩

def key4 : Delivery := (0,7,0,2)
def firstHop : Hop := ⟨0,1,0,1,[⟨1,key4,⟨0,4,0,2,7⟩,0,true⟩],[4],[4]⟩
def lastHop : Hop := ⟨1,2,1,2,
  [⟨2,key4,⟨0,2,2,3,7⟩,0,true⟩,⟨3,key4,⟨2,4,3,4,7⟩,0,true⟩],[2,2],[2,2]⟩
theorem first_hop_ok : HopOK key4 4 firstHop :=
  ⟨⟨by decide,by decide,by decide,by decide,⟨_,.refl _,rechunk.1⟩,by decide⟩,by decide,by decide⟩
theorem final_hop_ok : HopOK key4 4 lastHop :=
  ⟨⟨by decide,by decide,by decide,by decide,⟨_,.refl _,rechunk.2.1⟩,by decide⟩,by decide,by decide⟩
def batch4 : FinalBatch :=
  ⟨[(key4,4)],lastHop.attempts,fun _ => [firstHop,lastHop],fun _ => lastHop,
    by decide,by decide,by decide,by decide,
    fun d hd => by
      obtain rfl := List.mem_singleton.mp hd
      refine ⟨⟨by decide,fun p hp => by
        obtain rfl := List.mem_singleton.mp hp
        refine ⟨rfl,rechunk.2.2,?_⟩
        intro a ha b hlo hhi
        simp [lastHop,payloadAttempts,sent,Attempt.region] at ha
        rcases ha with rfl | rfl <;>
          (dsimp at hlo hhi; exact ⟨⟨1,key4,⟨0,4,0,2,7⟩,0,true⟩,by simp [firstHop,completions],rfl,by dsimp; omega,by dsimp; omega,rfl,by decide⟩)⟩,
        fun h hh => by rcases List.mem_cons.mp hh with rfl | h2; exact first_hop_ok; obtain rfl := List.mem_singleton.mp h2; exact final_hop_ok,
        rfl⟩,
    fun d hd => by obtain rfl := List.mem_singleton.mp hd; exact ⟨rfl,rfl,final_hop_ok⟩⟩
theorem one_rechunked_publication :
    (publications batch4).map (fun p => (p.key,p.bytes,p.ready,p.completedIds)) =
      [(key4,4,4,[2,3])] ∧ linked [firstHop,lastHop] := by
  refine ⟨rfl,by decide,fun p hp => ?_⟩
  obtain rfl := List.mem_singleton.mp hp
  refine ⟨rfl,rechunk.2.2,?_⟩
  intro a ha b hlo hhi
  simp [lastHop,payloadAttempts,sent,Attempt.region] at ha
  rcases ha with rfl | rfl <;>
    (dsimp at hlo hhi; exact ⟨⟨1,key4,⟨0,4,0,2,7⟩,0,true⟩,by simp [firstHop,completions],rfl,by dsimp; omega,by dsimp; omega,rfl,by decide⟩)

def wrongDstHop : Hop := {lastHop with dst := 3, writeTier := 3}
theorem mismatched_route_destination_rejected :
    linked [firstHop,wrongDstHop] ∧ HopOK key4 4 wrongDstHop ∧
    ¬ ∃ b : FinalBatch, b.needed = [(key4,4)] ∧ b.route key4 = [firstHop,wrongDstHop] := by
  refine ⟨⟨by decide,fun p hp => by
    obtain rfl := List.mem_singleton.mp hp
    refine ⟨rfl,rechunk.2.2,?_⟩
    intro a ha b hlo hhi
    simp [wrongDstHop,lastHop,payloadAttempts,sent,Attempt.region] at ha
    rcases ha with rfl | rfl <;>
      (dsimp at hlo hhi; exact ⟨⟨1,key4,⟨0,4,0,2,7⟩,0,true⟩,by simp [firstHop,completions],rfl,by dsimp; omega,by dsimp; omega,rfl,by decide⟩)⟩,
    ⟨⟨by decide,by decide,by decide,by decide,⟨_,.refl _,rechunk.2.1⟩,by decide⟩,by decide,by decide⟩,?_⟩
  rintro ⟨b,hneed,hroute⟩
  have hmem : (key4,4) ∈ b.needed := by simp [hneed]
  have ⟨_,_,hlast⟩ := b.routeOK (key4,4) hmem
  have ⟨_,hdst,_⟩ := b.finalOK (key4,4) hmem
  rw [hroute] at hlast
  have hfh : b.finalHop key4 = wrongDstHop := (Option.some.inj hlast).symm
  rw [hfh] at hdst
  contradiction

def failedAttempt : Attempt := ⟨9,key4,⟨0,1,0,1,7⟩,1,false⟩
def causalFailedAttempt : Attempt := ⟨9,key4,⟨0,1,2,3,7⟩,1,false⟩
theorem premature_failed_retry_rejected :
    HopOK key4 4 {lastHop with attempts := failedAttempt::lastHop.attempts} ∧
    ¬ linked [firstHop,{lastHop with attempts := failedAttempt::lastHop.attempts}] := by
  refine ⟨⟨⟨by decide,by decide,by decide,by decide,⟨_,.refl _,rechunk.2.1⟩,by decide⟩,by decide,by decide⟩,?_⟩
  intro h
  have ⟨_,foll,_⟩ := h.2 (firstHop,{lastHop with attempts := failedAttempt::lastHop.attempts}) (by simp [pairs])
  have bad := foll.2 ⟨0,4,0,2,7⟩ (by simp [firstHop,successfulLegs,completions])
    ⟨0,1,0,1,7⟩ (by simp [payloadLegs,payloadAttempts,failedAttempt,sent]) (by simp [overlaps])
  exact (by decide : ¬ 2 ≤ 0) bad.2

theorem causal_failed_retry_linked :
    linked [firstHop,{lastHop with attempts := causalFailedAttempt::lastHop.attempts}] := by
  refine ⟨by decide,fun p hp => ?_⟩
  obtain rfl := List.mem_singleton.mp hp
  refine ⟨rfl,⟨?_,?_⟩,?_⟩
  · intro y hy b hlo hhi
    simp [lastHop,causalFailedAttempt,payloadLegs,payloadAttempts,sent,Attempt.region] at hy
    rcases hy with rfl | rfl | rfl <;>
      (dsimp at hlo hhi; exact ⟨⟨0,4,0,2,7⟩,by simp [firstHop,successfulLegs,completions],by dsimp; omega,by dsimp; omega,rfl⟩)
  · simp [firstHop,lastHop,causalFailedAttempt,successfulLegs,payloadLegs,payloadAttempts,
      completions,sent,Attempt.region,overlaps]
  · intro a ha b hlo hhi
    simp [lastHop,causalFailedAttempt,payloadAttempts,sent,Attempt.region] at ha
    rcases ha with rfl | rfl | rfl <;>
      (dsimp at hlo hhi; exact ⟨⟨1,key4,⟨0,4,0,2,7⟩,0,true⟩,by simp [firstHop,completions],rfl,by dsimp; omega,by dsimp; omega,rfl,by decide⟩)

def inflatedFailedAttempt : Attempt := ⟨9,key4,⟨0,1,2,3,7⟩,4,false⟩
theorem inflated_failed_bytes_rejected :
    ¬ ChunkOK key4 4 (inflatedFailedAttempt::lastHop.attempts) ∧
    ¬ HopOK key4 4 {lastHop with attempts := inflatedFailedAttempt::lastHop.attempts} := by
  have badChunk : ¬ ChunkOK key4 4 (inflatedFailedAttempt::lastHop.attempts) := by
    intro h
    have bad := (h.payloadBound inflatedFailedAttempt (by simp)).2 rfl
    simp [inflatedFailedAttempt] at bad
  exact ⟨badChunk, fun h => badChunk h.toChunkOK⟩

def foreignKey4 : Delivery := (23,7,0,2)
def foreignFirstHop : Hop := ⟨0,1,0,1,[⟨1,foreignKey4,⟨0,4,0,2,7⟩,0,true⟩],[4],[4]⟩
theorem foreign_upstream_key_rejected :
    HopOK foreignKey4 4 foreignFirstHop ∧ HopOK key4 4 lastHop ∧
    ¬ linked [foreignFirstHop,lastHop] := by
  refine ⟨⟨⟨by decide,by decide,by decide,by decide,⟨_,.refl _,rechunk.1⟩,by decide⟩,by decide,by decide⟩,
    final_hop_ok, ?_⟩
  intro h
  have ⟨_,_,keyCov⟩ := h.2 (foreignFirstHop,lastHop) (by simp [pairs])
  obtain ⟨u,hu,hk,_⟩ := keyCov ⟨2,key4,⟨0,2,2,3,7⟩,0,true⟩
    (by simp [lastHop,payloadAttempts,sent,Attempt.region]) 0 (by decide) (by decide)
  simp [foreignFirstHop,completions] at hu
  subst hu
  exact (by decide : foreignKey4 ≠ key4) hk

def oneByteFirstHop : Hop := ⟨0,1,0,1,[⟨1,key4,⟨0,1,0,2,7⟩,0,true⟩],[1],[1]⟩
theorem incomplete_producer_coverage_rejected :
    ¬ Follows [⟨0,1,0,2,7⟩] [⟨0,4,2,3,7⟩] ∧
    ¬ linked [oneByteFirstHop,lastHop] := by
  refine ⟨?_,?_⟩
  · intro h
    obtain ⟨x,hx,_,hhi,_⟩ := h.1 ⟨0,4,2,3,7⟩ (by simp) 1 (by decide) (by decide)
    simp at hx; subst hx
    exact (by decide : ¬ 1 < 1) hhi
  · intro h
    have ⟨_,foll,_⟩ := h.2 (oneByteFirstHop,lastHop) (by simp [pairs])
    obtain ⟨x,hx,_,hhi,_⟩ := foll.1 ⟨0,2,2,3,7⟩
      (by simp [lastHop,payloadLegs,payloadAttempts,sent,Attempt.region]) 1 (by decide) (by decide)
    simp [oneByteFirstHop,successfulLegs,completions] at hx; subst hx
    exact (by decide : ¬ 1 < 1) hhi

theorem duplicate_retry_rejected :
    ¬ HopOK key4 4 {lastHop with attempts := failedAttempt::failedAttempt::lastHop.attempts} := by
  intro h
  exact (by decide : ¬ ((failedAttempt::failedAttempt::lastHop.attempts).map Attempt.attemptId).Nodup)
    h.attemptIds

theorem distinct_retry_control :
    let h := {lastHop with attempts :=
      failedAttempt::{failedAttempt with attemptId := 10}::lastHop.attempts}
    HopOK key4 4 h ∧ sumList (h.attempts.map sent)=6 ∧ h.reads.sum+h.writes.sum=8 := by
  refine ⟨⟨⟨by decide,by decide,by decide,by decide,⟨_,.refl _,rechunk.2.1⟩,by decide⟩,by decide,by decide⟩,
    rfl,rfl⟩

theorem incomplete_reassembly_rejected :
    ¬ ChunkOK key4 4 (lastHop.attempts.take 1) := by
  intro h
  exact (by decide : volume (success (lastHop.attempts.take 1))≠4) (hop_volume h)
theorem premature_forward_rejected : ¬ Follows [⟨0,4,0,2,7⟩] [⟨0,4,1,3,7⟩] := by
  intro h
  have bad := h.2 ⟨0,4,0,2,7⟩ (by simp) ⟨0,4,1,3,7⟩ (by simp) (by simp [overlaps])
  exact (by decide : ¬ 2 ≤ 1) bad.2
theorem foreign_delivery_rejected : ¬ HopOK (1,7,0,2) 4 lastHop := by
  intro h
  have bad := (h.identity _ (List.mem_cons_self)).1
  contradiction

theorem missing_ddr_endpoints_rejected :
    endpointService (firstHop.reads++lastHop.reads) (firstHop.writes++lastHop.writes)=2*2*4 ∧
    endpointService (firstHop.reads++lastHop.reads.tail) (firstHop.writes++lastHop.writes)≠2*2*4 ∧
    endpointService (firstHop.reads++lastHop.reads) (firstHop.writes.tail++lastHop.writes)≠2*2*4 ∧
    ¬ HopOK key4 4 {lastHop with reads := lastHop.reads.tail} ∧
    ¬ HopOK key4 4 {firstHop with writes := firstHop.writes.tail} := by
  exact ⟨rfl,by decide,by decide,
    fun h => (by decide : ¬ lastHop.reads.tail=byteList lastHop.attempts) h.readBinding.2,
    fun h => (by decide : ¬ firstHop.writes.tail=byteList firstHop.attempts) h.writeBinding.2⟩

def occupancy (ls : List Leg) (tick : Nat) :=
  sumList (ls.map (fun l => if l.start ≤ tick ∧ tick < l.finish then l.hi-l.lo else 0))
def poolOK (ls : List Leg) (cap : Nat) := ∀ t, occupancy ls t ≤ cap
theorem lease_collision : ¬ poolOK [⟨0,1,0,2,7⟩,⟨0,1,1,3,7⟩] 1 := fun h => by
  have := h 1
  contradiction
def fills (cap : Nat) (cache : List Nat) : List Nat → Nat
  | [] => 0
  | x::xs => (if cache.contains x then 0 else 1) +
      fills cap ((x::cache.erase x).take cap) xs
theorem reload : fills 1 [] [0,1,0] = 3 := rfl

def poolPeak (ls : List Leg) (span : Nat) :=
  maxList ((List.range span).map (occupancy ls))
theorem lease_peak (ls : List Leg) (span cap : Nat) :
    poolPeak ls span ≤ cap ↔ ∀ t < span, occupancy ls t ≤ cap := by
  unfold poolPeak
  rw [finite_max_upper_bound]
  constructor
  · intro h t ht; exact h _ (List.mem_map.mpr ⟨t,List.mem_range.mpr ht,rfl⟩)
  · intro h x hx
    obtain ⟨t,ht,rfl⟩ := List.mem_map.mp hx
    exact h _ (List.mem_range.mp ht)

theorem lease_full_lifetime (ls : List Leg) (stop cap : Nat)
    (ends : ∀ l ∈ ls, l.finish ≤ stop) (peak : poolPeak ls stop ≤ cap) : poolOK ls cap := by
  intro tick
  by_cases h : tick < stop
  · exact (lease_peak ls stop cap).1 peak tick h
  · suffices occupancy ls tick = 0 by omega
    clear peak
    induction ls with
    | nil => rfl
    | cons l ls ih =>
      have last := ends l (by simp)
      have tail := ih (fun a ha => ends a (by simp [ha]))
      simp [occupancy,sumList,show ¬ tick < l.finish by omega] at *
      exact tail

structure Lease where
  (reserve release alignedBytes : Nat)
  uses : List Leg
def leaseBound (l : Lease) :=
  l.reserve ≤ l.release ∧ ∀ x ∈ l.uses,
    l.reserve ≤ x.start ∧ x.start ≤ x.finish ∧ x.finish ≤ l.release ∧ x.hi-x.lo ≤ l.alignedBytes
def allocation (l : Lease) : Leg := ⟨0,l.alignedBytes,l.reserve,l.release,0⟩

theorem leased_use {l : Lease} (ok : leaseBound l) {x : Leg} (hx : x ∈ l.uses) {t : Nat}
    (busy : x.start ≤ t ∧ t < x.finish) :
    occupancy [allocation l] t = l.alignedBytes := by
  obtain ⟨lo,_,hi,_⟩ := ok.2 x hx
  simp [occupancy,allocation,sumList,show l.reserve≤t by omega,show t<l.release by omega]

abbrev Edge := Nat × Int × Nat
def joinEdge (a b : Edge) : Edge := (a.1,a.2.1+b.2.1,b.2.2)
def joined (x : Nat) (es : List Edge) :=
  (es.filter (fun a => a.2.2 == x)).flatMap
    (fun a => (es.filter (fun b => b.1 == x)).map (joinEdge a))
def elim (x : Nat) (es : List Edge) :=
  (es ++ joined x es).filter (fun e => e.1 != x && e.2.2 != x)
theorem joined_mem {x es e} : e ∈ joined x es ↔
    ∃ a ∈ es, a.2.2=x ∧ ∃ b ∈ es, b.1=x ∧ joinEdge a b=e := by
  simp [joined,List.mem_flatMap,List.mem_map,and_assoc]
def sup (seed : Int) : List Int → Int
  | [] => seed
  | a::xs => max a (sup seed xs)
theorem sup_le {seed y : Int} {xs : List Int} :
    sup seed xs ≤ y ↔ seed ≤ y ∧ ∀ z ∈ xs, z ≤ y := by
  induction xs with
  | nil => simp [sup]
  | cons a xs ih => simp [sup,Int.max_le,ih,and_left_comm,and_assoc,and_comm]
theorem member_le (seed : Int) {z : Int} {xs : List Int} (h : z ∈ xs) :
    z ≤ sup seed xs := (sup_le.mp (Int.le_refl _)).2 z h

inductive Walk (es : List Edge) : Nat → Int → Nat → Prop where
  | edge {a w b} : (a,w,b) ∈ es → Walk es a w b
  | cat {a b c u v} : Walk es a u b → Walk es b v c → Walk es a (u+v) c
def fits (p : Nat → Int) (e : Edge) := p e.1 + e.2.1 ≤ p e.2.2
theorem potential_finite (vs : List Nat) (es : List Edge)
    (inside : ∀ e ∈ es, e.1 ∈ vs ∧ e.2.2 ∈ vs)
    (closed : ∀ v w, Walk es v w v → w ≤ 0) :
    ∃ p, ∀ e ∈ es, fits p e := by
  induction vs generalizing es with
  | nil =>
    exact ⟨fun _ => 0,fun e h => by have := (inside e h).1; simp at this⟩
  | cons x vs ih =>
    let red := elim x es
    have de {e : Edge} (he : e ∈ red) :
        (e ∈ es ∨ e ∈ joined x es) ∧ e.1 ≠ x ∧ e.2.2 ≠ x := by
      simpa [red,elim,List.mem_filter,or_and_right] using he
    have liftE {e : Edge} (he : e ∈ red) : Walk es e.1 e.2.1 e.2.2 := by
      rcases (de he).1 with h | h
      · exact .edge h
      · obtain ⟨a,ha,ax,b,hb,bx,rfl⟩ := joined_mem.mp h
        have way : Walk es a.1 a.2.1 b.1 := by rw [bx,←ax]; exact .edge ha
        exact .cat way (.edge hb)
    have liftW {u w v} (h : Walk red u w v) : Walk es u w v := by
      induction h with
      | edge he => exact liftE he
      | cat _ _ a b => exact .cat a b
    have range {e : Edge} (he : e ∈ red) : e.1 ∈ vs ∧ e.2.2 ∈ vs := by
      obtain ⟨hh,hn,hm⟩ := de he
      have hr : e.1 ∈ x::vs ∧ e.2.2 ∈ x::vs := by
        rcases hh with h | h
        · exact inside e h
        · obtain ⟨a,ha,_,b,hb,_,rfl⟩ := joined_mem.mp h
          exact ⟨(inside a ha).1,(inside b hb).2⟩
      simpa [hn,hm] using hr
    obtain ⟨p,hp⟩ := ih red (fun _ h => range h) (fun v w h => closed v w (liftW h))
    let seed := -sup 0 (es.map (fun b => b.2.1-p b.2.2))
    let incoming := es.filter (fun a => a.2.2 == x && a.1 != x)
    let val := sup seed (incoming.map (fun a => p a.1+a.2.1))
    refine ⟨fun v => if v=x then val else p v,?_⟩
    intro b hb
    by_cases bx : b.1=x <;> by_cases byx : b.2.2=x
    · have w := Walk.edge (es:=es) hb
      have z := closed x _ (by simpa [bx,byx] using w)
      simpa [fits,bx,byx] using Int.add_le_add_left z val
    · simp only [fits,if_pos bx,if_neg byx]
      suffices hh : val ≤ p b.2.2-b.2.1 by omega
      apply sup_le.mpr
      constructor
      · have := member_le 0 (List.mem_map.mpr ⟨b,hb,rfl⟩ :
            b.2.1-p b.2.2 ∈ es.map (fun e => e.2.1-p e.2.2))
        unfold seed; omega
      · intro y hy
        obtain ⟨a,ha,rfl⟩ := List.mem_map.mp hy
        have ⟨hae,ax,an⟩ : a ∈ es ∧ a.2.2=x ∧ a.1≠x := by
          simpa [incoming,List.mem_filter] using ha
        have hj := joined_mem.mpr ⟨a,hae,ax,b,hb,bx,rfl⟩
        have hred : joinEdge a b ∈ red := by
          apply List.mem_filter.mpr
          exact ⟨List.mem_append.mpr (Or.inr hj),by simp [joinEdge,an,byx]⟩
        have hf := hp _ hred
        simp [fits,joinEdge] at hf
        omega
    · simp only [fits,if_neg bx,if_pos byx]
      apply member_le
      exact List.mem_map.mpr ⟨b,by simp [incoming,List.mem_filter,hb,bx,byx],rfl⟩
    · have he : b ∈ red := by simp [red,elim,List.mem_filter,hb,bx,byx]
      simpa [fits,bx,byx] using hp _ he
theorem periodic_iff (vs : List Nat) (es : List Edge)
    (mem : ∀ e ∈ es, e.1 ∈ vs ∧ e.2.2 ∈ vs) :
    (∃ p, ∀ e ∈ es, fits p e) ↔ ∀ v w, Walk es v w v → w ≤ 0 := by
  refine ⟨?_,potential_finite vs es mem⟩
  rintro ⟨p,h⟩ v w wh
  have along {a c z} (path : Walk es a z c) : p a+z ≤ p c := by
    induction path with
    | edge he => exact h _ he
    | cat _ _ h1 h2 => omega
  have := along wh
  omega

inductive LagWalk (es : List LagEdge) : Nat → Nat → Nat → Prop where
  | edge {a b l} : (a,b,l) ∈ es → LagWalk es a l b
  | cat {a b c i j} : LagWalk es a i b → LagWalk es b j c → LagWalk es a (i+j) c
theorem positive_cycle (es : List LagEdge) (r : Nat → Nat)
    (z : ∀ a b, (a,b,0) ∈ es → r a < r b) {v l} (h : LagWalk es v l v) : 0<l := by
  have strict {a b n} (p : LagWalk es a n b) : n=0 → r a<r b := by
    induction p with
    | edge he => intro hz; subst hz; exact z _ _ he
    | cat _ _ h1 h2 => intro hz; exact Nat.lt_trans (h1 (by omega)) (h2 (by omega))
  have := strict h
  omega

def timedEdges (period scale : Nat) (es : List (Nat × Nat × Nat × Nat)) : List Edge :=
  es.map (fun (u,v,d,l) => (u,(scale*d:Int)-(period*l:Int),v))

theorem affine_period (period scale : Nat) (positive : 0 < scale)
    (es : List (Nat × Nat × Nat × Nat)) (vs : List Nat)
    (inside : ∀ e ∈ timedEdges period scale es, e.1 ∈ vs ∧ e.2.2 ∈ vs) :
    0 < scale ∧ ((∃ p, ∀ e ∈ timedEdges period scale es, fits p e) ↔
      ∀ v w, Walk (timedEdges period scale es) v w v → w ≤ 0) :=
  ⟨positive,periodic_iff _ _ inside⟩

theorem positive_self_loop (p q d v : Nat) (hq : 0<q) (hd : 0<d) :
    ¬ ∃ s, ∀ e ∈ timedEdges p q [(v,v,d,0)], fits s e := by
  rintro ⟨s,h⟩
  have bad := h (v,(q: Int)*d,v) (by simp [timedEdges])
  have pos : (0:Int) < (q:Int)*d := Int.mul_pos (by omega) (by omega)
  unfold fits at bad
  dsimp at bad
  omega

structure Cut (α : Type) where
  journal : α
  (clock pending : Nat)
def save {α} (c : Cut α) := (c.journal,c.clock,c.clock+c.pending)
def restore {α} (w : α × Nat × Nat) : Cut α := ⟨w.1,w.2.1,w.2.2-w.2.1⟩
theorem cut_roundtrip {α} (c : Cut α) : restore (save c) = c := by
  cases c; simp [save,restore]
theorem splice {α β} (step : Cut α → β → Cut α) (s : Cut α) (xs ys : List β) :
    (xs++ys).foldl step s = ys.foldl step (restore (save (xs.foldl step s))) := by
  rw [cut_roundtrip,List.foldl_append]
def drain (c : Cut Nat) := c.clock+c.pending
theorem lossy_cut : (Cut.mk 7 20 0).journal = (Cut.mk 7 20 3).journal ∧
    drain ⟨7,20,0⟩ ≠ drain ⟨7,20,3⟩ := by decide

structure JournalImage where
  iteration : Nat
  (versions readers dma grants queue tieOrder rng clocks journal : List Nat)

theorem seeded_restart {α} (step : Cut JournalImage → α → Cut JournalImage)
    (s : Cut JournalImage) (xs ys : List α) :
    (xs++ys).foldl step s = ys.foldl step (restore (save (xs.foldl step s))) := splice step s xs ys

def forgetDMA (c : Cut Nat) := (c.journal,c.clock)
theorem lossy_suffix :
    forgetDMA ⟨7,20,0⟩ = forgetDMA ⟨7,20,3⟩ ∧ drain ⟨7,20,0⟩ ≠ drain ⟨7,20,3⟩ := by decide

/-! INV-DISAGG-RESOURCE-CONSERVATION. Disaggregated demand, physical ports, and replay contention. -/

inductive Act where
  | move (id : Delivery) (src dst lane rc bytesMinusOne : Nat)
  | kernel (port workMinusOne : Nat)
def charge (r : Nat) (a : Act) :=
  match a with
  | .move _ src dst lane rc n => ([src,dst,lane,rc].count r)*(n+1)
  | .kernel port n => if r=port then n+1 else 0
def demand (q : List Act) (r : Nat) := sumList (q.map (charge r))
theorem kernel_live (r n : Nat) : 0 < demand [.kernel r n] r := by simp [demand,charge,sumList]
theorem sum_swap {α β} (f : α → β → Nat) (xs : List α) (ys : List β) :
    sumList (xs.map (fun x => sumList (ys.map (f x)))) =
      sumList (ys.map (fun y => sumList (xs.map (fun x => f x y)))) := by
  induction xs with
  | nil => induction ys <;> simp only [List.map_cons,List.map_nil,sumList] at * <;> omega
  | cons a xs ih =>
    simp only [List.map_cons,sumList,ih]
    clear ih
    induction ys <;> simp only [List.map_cons,List.map_nil,sumList] at * <;> omega

def Act.ports : Act → List Nat
  | .kernel p _ => [p]
  | .move _ s d l rc _ => [s,d,l,rc]
def Covers (qs : List (List Act)) (rs : List Nat) :=
  ∀ ops ∈ qs, ∀ op ∈ ops, ∀ p ∈ op.ports, p ∈ rs

theorem missing_port_rejected : ¬ Covers [[.kernel 0 99]] [1] := by simp [Covers,Act.ports]

theorem common_peak {qs : List (List Act)} {rs : List Nat} {d : Nat}
    (member : d ∈ rs) (common : ∀ q ∈ qs, requestPeak demand rs q = demand q d) :
    maxList (rs.map (dieLoad demand qs)) = sumList (qs.map (requestPeak demand rs)) := by
  apply Nat.le_antisymm (max_of_sums_le_sum_of_max _ _ _)
  have eq := List.map_congr_left common
  rw [eq]
  exact finite_max_upper_bound.mp (Nat.le_refl _) _ (List.mem_map.mpr ⟨d,member,rfl⟩)

structure Task where
  (port work release : Nat)
def pairFinish (first second : Task) (dependent : Bool) :=
  let e := first.release+first.work
  let start := max second.release (if dependent || first.port==second.port then e else 0)
  max e (start+second.work)

theorem exclusive_replay (a b : Task) (rs : List Nat)
    (coverage : ∀ op ∈ [a,b], op.port ∈ rs) (atZero : a.release=0 ∧ b.release=0)
    (shared : a.port=b.port) : (∀ op ∈ [a,b], op.port ∈ rs) ∧
    pairFinish a b false = a.work+b.work := by
  refine ⟨coverage,?_⟩
  simp [pairFinish,atZero.1,atZero.2,shared]

theorem independent_attainment (a b : Task) (separate : a.port≠b.port)
    (atZero : a.release=0 ∧ b.release=0) :
    pairFinish a b false = max a.work b.work := by simp [pairFinish,separate,atZero.1,atZero.2]

theorem serial_handoff :
    Covers [[.kernel 0 99],[.kernel 1 99]] [0,1] ∧
    pairFinish ⟨0,100,0⟩ ⟨1,100,0⟩ true = 200 ∧
    maxList ([0,1].map (dieLoad demand [[.kernel 0 99],[.kernel 1 99]])) = 100 ∧
    200 > (100:Nat) := by simp [Covers,Act.ports]; decide

theorem shared_rc :
    demand [.move (0,0,0,0) 0 1 2 8 99,.move (1,0,0,0) 3 4 5 8 99] 8=200 := rfl

theorem disagg_resource_conservation (qs : List (List Act)) (rs : List Nat)
    (coverage : Covers qs rs) (distinct : rs.Nodup) :
    let a := maxList (rs.map (dieLoad demand qs))
    let s := sumList (qs.map (requestPeak demand rs))
    Covers qs rs ∧ rs.Nodup ∧ a ≤ s ∧ s ≤ rs.length*a := by
  dsimp only
  refine ⟨coverage,distinct,max_of_sums_le_sum_of_max demand qs rs,?_⟩
  clear coverage distinct
  have row : sumList (qs.map (requestPeak demand rs)) ≤
      sumList (qs.map (fun q => sumList (rs.map (demand q)))) := by
    induction qs with
    | nil => simp [sumList]
    | cons a as ih => exact Nat.add_le_add (single_die_peak_le_total _) ih
  rw [sum_swap] at row
  apply Nat.le_trans row
  let loads := rs.map (dieLoad demand qs)
  have h : ∀ x ∈ loads, x ≤ maxList loads := finite_max_upper_bound.mp (Nat.le_refl _)
  have ub (xs : List Nat) (m : Nat) (ok : ∀ x ∈ xs, x ≤ m) : sumList xs ≤ xs.length*m := by
    induction xs with
    | nil => simp [sumList]
    | cons a xs ih =>
      have one := ok a (by simp)
      have rest := ih (fun x hx => ok x (by simp [hx]))
      simp [sumList,Nat.succ_mul]; omega
  have hres := ub loads (maxList loads) h
  rw [List.length_map] at hres
  exact hres

theorem duplicate_resource_rejected :
    Covers [[.kernel 0 99]] [0,0] ∧ ¬ ([0,0] : List Nat).Nodup ∧
    [0,0].length * maxList ([0,0].map (dieLoad demand [[.kernel 0 99]]))=200 ∧
    [0].length * maxList ([0].map (dieLoad demand [[.kernel 0 99]]))=100 := by
  exact ⟨by simp [Covers,Act.ports],by decide,rfl,rfl⟩

theorem registry_both {reg : List RegEntry} (p : reg.Perm [gapEntry,exclEntry]) :
    evalRegistry reg ⟨true,true,true⟩ = [.MutualExclusion 1 0 0,.CapabilityGap 2 0 0] :=
  (diagnostic_order p _).trans combined_failure.1

theorem exclusive_control : pairFinish ⟨0,100,0⟩ ⟨0,100,0⟩ false = 200 ∧
    pairFinish ⟨0,100,0⟩ ⟨1,100,0⟩ false = 100 := by decide

/-! INV-PD-DECODE-SUM-STATEFUL. Stateful context sums and certified affine prefixes. -/

abbrev Work := Nat → Nat
abbrev Result (S : Type) := S × Work × Nat
def advance {S} (step : S → Nat → Result S) (z : Result S) (n : Nat) : Result S :=
  let y := step z.1 n
  (y.1,fun r => z.2.1 r + y.2.1 r,z.2.2+y.2.2)
def blocks {S} (step : S → Nat → Result S) (z : Result S) (xs : List (List Nat)) :=
  xs.foldl (fun acc part => part.foldl (advance step) acc) z
theorem decode_stateful {S} (step : S → Nat → Result S) (z : Result S) (xs : List (List Nat)) :
    blocks step z xs = xs.flatten.foldl (advance step) z := by
  induction xs generalizing z with
  | nil => rfl
  | cons part xs ih => simp [blocks,List.foldl_append] at *; apply ih
def contextSum (o : Nat) := sumList ((List.range (o-1)).map (512+·))
theorem horizons : [0,1,128,512].map contextSum = [0,0,73025,391937] := by decide

def tri : Nat → Nat
  | 0 => 0
  | n+1 => tri n+n
theorem twice_tri (n : Nat) : 2*tri n=n*(n-1) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [tri,Nat.mul_add,ih,Nat.succ_sub_one,Nat.succ_mul]
    cases n with
    | zero => rfl
    | succ m =>
      simp only [Nat.succ_sub_one,Nat.succ_mul,Nat.mul_succ]
      omega

def affineSum (base slope : Int) (n : Nat) : Int :=
  (n:Int)*base+((n*(n-1)/2:Nat):Int)*slope
theorem affine_succ (a b : Int) (n : Nat) :
    affineSum a b (n+1) = affineSum a b n + (a+(n:Int)*b) := by
  simp only [affineSum,←twice_tri,Nat.mul_div_cancel_left _ (by decide : 0<2),tri,
    Int.natCast_add,Int.natCast_one,Int.add_mul,Int.one_mul]
  omega

def literal {S} (step : S → Nat → Result S) (z : Result S) (start n : Nat) :=
  (List.range n).foldl (fun acc i => advance step acc (start+i)) z
def invariantAt {S} (step : S → Nat → Result S) (trace : Nat → S) (start i : Nat)
    (a b : Nat → Int) (c d : Int) :=
  let v := step (trace i) (start+i)
  v.1=trace (i+1) ∧ (∀ r, (v.2.1 r:Int)=a r+(i:Int)*b r) ∧ (v.2.2:Int)=c+(i:Int)*d

def prefixMatches {S} (z v : Result S) (trace : Nat → S) (a b : Nat → Int) (c d : Int) (n : Nat) :=
  v.1=trace n ∧ (∀ r, (v.2.1 r:Int)=(z.2.1 r:Int)+affineSum (a r) (b r) n) ∧
    (v.2.2:Int)=(z.2.2:Int)+affineSum c d n

theorem affine_prefix_iff {S} (step : S → Nat → Result S) (z : Result S) (trace : Nat → S)
    (start n : Nat) (a b : Nat → Int) (c d : Int) (entry : z.1=trace 0) :
    (∀ j, j≤n → prefixMatches z (literal step z start j) trace a b c d j) ↔
    ∀ i, i<n → invariantAt step trace start i a b c d := by
  have next (i) : literal step z start (i+1) =
      advance step (literal step z start i) (start+i) := by simp [literal,List.range_succ,List.foldl_append]
  constructor
  · intro all i hi
    obtain ⟨si,wi,ti⟩ := all i (by omega)
    obtain ⟨sj,wj,tj⟩ := all (i+1) hi
    rw [next] at sj wj tj
    simp only [advance,si,Int.natCast_add,affine_succ] at sj wj tj
    exact ⟨sj,fun r => by have := wi r; have := wj r; omega,by omega⟩
  · intro law j
    induction j with
    | zero =>
      intro _
      simp [prefixMatches,literal,affineSum,entry]
    | succ i ih =>
      intro bound
      obtain ⟨si,wi,ti⟩ := ih (by omega)
      obtain ⟨sj,wj,tj⟩ := law i bound
      rw [next]
      simp only [prefixMatches,advance,si,Int.natCast_add,affine_succ]
      exact ⟨sj,fun r => by rw [wi r,wj r]; omega,by rw [ti,tj]; omega⟩

def compressed {S} (z : Result S) (trace : Nat → S) (a b : Nat → Int) (c d : Int) (n : Nat) :
    Result S := (trace n,fun r => ((z.2.1 r:Int)+affineSum (a r) (b r) n).toNat,
      ((z.2.2:Int)+affineSum c d n).toNat)

theorem affine_reducer {S} (step : S → Nat → Result S) (z : Result S) (trace : Nat → S)
    (start n : Nat) (a b : Nat → Int) (c d : Int) (entry : z.1=trace 0)
    (law : ∀ i, i<n → invariantAt step trace start i a b c d) :
    literal step z start n = compressed z trace a b c d n := by
  obtain ⟨s,w,t⟩ := (affine_prefix_iff step z trace start n a b c d entry).2 law n (Nat.le_refl _)
  apply Prod.ext s
  apply Prod.ext
  · funext r
    exact congrArg Int.toNat (w r)
  · exact congrArg Int.toNat t

def pageStep (s : Bool) (i : Nat) : Result Bool :=
  if i=0 then (s,fun _ => 1,10) else (s,fun _ => if s then 1 else 4,if s then 1 else 4)
theorem resident_suffix :
    (pageStep true 0).2.2=10 ∧ (pageStep false 0).2.2=10 ∧
    (literal pageStep (true,fun _ => 0,0) 0 2).2.2=11 ∧
    (literal pageStep (false,fun _ => 0,0) 0 2).2.2=14 := by decide

/-! INV-DVFS-CAUSAL-WATERFALL. Causal service, attainable ticks, and signed waterfall intervals. -/

def service (f : Nat → Nat) (s : Nat) : Nat → Nat
  | 0 => 0
  | n+1 => service f s n + (if s ≤ n then f n else 0)

def finishCert (f : Nat → Nat) (s w e : Nat) :=
  s ≤ e ∧ w ≤ service f s e ∧ ∀ z, s ≤ z → w ≤ service f s z → e ≤ z

theorem service_domination {fast slow : Nat → Nat} {a b : Nat}
    (early : a ≤ b) (speed : ∀ i, slow i ≤ fast i) (z : Nat) :
    service slow b z ≤ service fast a z := by
  induction z with
  | zero => exact Nat.le_refl 0
  | succ n ih =>
    have h := speed n
    simp only [service]
    split <;> split <;> omega

theorem finish_frequency_monotone {fast slow : Nat → Nat} {a b w e g : Nat}
    (early : a ≤ b) (speed : ∀ i, slow i ≤ fast i)
    (hf : finishCert fast a w e) (hs : finishCert slow b w g) (fixed : Nat) :
    max e (a+fixed) ≤ max g (b+fixed) := by
  have eg := hf.2.2 g (Nat.le_trans early hs.1)
    (Nat.le_trans hs.2.1 (service_domination early speed g))
  omega

def released (r : Nat) (edges : List (Nat × Nat)) :=
  max r (maxList (edges.map (fun (e,d) => e+d)))
theorem release_controls : released 1000 [(800,0)]=1000 ∧ released 0 [(800,0)]>700 ∧
    max (500*4) 1000=2000 := by decide

structure Physical where
  (lo hi : Nat)
  owner : Fin 6
def owner (ps : List Physical) (t : Nat) : Nat :=
  ps.foldr (fun p best => if p.lo ≤ t ∧ t < p.hi then min p.owner.val best else best) 6
def ticks (ps : List Physical) (start span : Nat) :=
  (List.range span).map (fun i => owner ps (start+i))
theorem owner_valid (ps : List Physical) (t : Nat) : owner ps t ≤ 6 := by
  induction ps with
  | nil => exact Nat.le_refl _
  | cons p ps ih =>
    change (if _ then min _ (owner ps t) else owner ps t) ≤ 6
    split
    · exact Nat.le_trans (Nat.min_le_right _ _) ih
    · exact ih
def histogram (xs : List Nat) := (List.range 7).map (fun i => inventory i xs)
theorem tick_partition (ps : List Physical) (s n : Nat) :
    sumList (histogram (ticks ps s n)) = n := by
  have h (xs : List Nat) (ok : ∀ i ∈ xs, i≤6) : sumList (histogram xs) = xs.length := by
    induction xs with
    | nil => rfl
    | cons i xs ih =>
      have hi := ok i (by simp)
      have ht := ih (fun j hj => ok j (by simp [hj]))
      simp only [histogram,inventory,List.range_succ,List.range_zero,
        List.map_append,List.map_cons,List.map_nil,List.nil_append,List.cons_append,
        List.count_cons,sumList,List.length_cons] at *
      have seven : i=0 ∨ i=1 ∨ i=2 ∨ i=3 ∨ i=4 ∨ i=5 ∨ i=6 := by omega
      rcases seven with h|h|h|h|h|h|h <;> subst i <;> simp at * <;> omega
  have ht := h (ticks ps s n) (fun i hi => by
    obtain ⟨j,_,rfl⟩ := List.mem_map.mp hi; exact owner_valid _ _)
  simpa [ticks] using ht

structure Marker where
  (traceId step tick : Nat)
structure Trace where
  (first last : Marker)
  intervals : List Physical
def Trace.span (t : Trace) := t.last.tick-t.first.tick
def validTrace (t : Trace) :=
  t.first.traceId=t.last.traceId ∧ t.first.step=t.last.step ∧ t.first.tick≤t.last.tick ∧
    ∀ iv ∈ t.intervals, iv.lo ≤ iv.hi
structure RawMarker where
  (traceId step : Nat)
  tick : Int
structure RawInterval where
  (lo hi owner : Int)
structure RawTrace where
  (first last : RawMarker)
  intervals : List RawInterval
def rawValid (r : RawTrace) : Bool :=
  decide (r.first.traceId=r.last.traceId ∧ r.first.step=r.last.step ∧
    0≤r.first.tick ∧ r.first.tick≤r.last.tick) &&
    r.intervals.all (fun iv => decide (0≤iv.lo ∧ iv.lo≤iv.hi ∧ 0≤iv.owner ∧ iv.owner<6))
def RawInterval.decode? (iv : RawInterval) : Option Physical :=
  if h : 0≤iv.lo ∧ iv.lo≤iv.hi ∧ 0≤iv.owner ∧ iv.owner<6 then
    have hlt : iv.owner.toNat < 6 := by omega
    some ⟨iv.lo.toNat,iv.hi.toNat,⟨iv.owner.toNat,hlt⟩⟩
  else none
def decodeIntervals : List RawInterval → Option (List Physical)
  | [] => some []
  | iv::ivs =>
    match iv.decode?, decodeIntervals ivs with
    | some p, some ps => some (p::ps)
    | _, _ => none
def RawMarker.decode (m : RawMarker) : Marker := ⟨m.traceId,m.step,m.tick.toNat⟩
def decodeTrace (r : RawTrace) : Option Trace :=
  if rawValid r then
    match decodeIntervals r.intervals with
    | some ivs => some ⟨r.first.decode,r.last.decode,ivs⟩
    | none => none
  else none
def importOK (r : RawTrace) (rows : List Int) :=
  ∃ t, decodeTrace r=some t ∧ validTrace t ∧
    rows=(histogram (ticks t.intervals t.first.tick t.span)).map Int.ofNat

theorem decodeIntervals_preserves : ∀ (rs : List RawInterval) (ps : List Physical),
    decodeIntervals rs = some ps →
    ps.map (fun iv => ((iv.lo:Int),(iv.hi:Int),(iv.owner.val:Int))) =
      rs.map (fun iv => (iv.lo,iv.hi,iv.owner))
  | [], ps, h => by
    cases h; rfl
  | iv::rs, ps, h => by
    simp only [decodeIntervals] at h
    cases h1 : iv.decode? with
    | none => simp [h1] at h
    | some p =>
      cases h2 : decodeIntervals rs with
      | none => simp [h1,h2] at h
      | some qs =>
        simp [h1,h2] at h
        subst h
        unfold RawInterval.decode? at h1
        split at h1
        · rename_i ok
          cases h1
          have ih := decodeIntervals_preserves rs qs h2
          simp only [List.map_cons,ih,Int.toNat_of_nonneg ok.1,
            Int.toNat_of_nonneg (Int.le_trans ok.1 ok.2.1),
            Int.toNat_of_nonneg ok.2.2.1]
        · contradiction

theorem endpoints_preserved {r : RawTrace} {t : Trace} (ok : decodeTrace r=some t) :
    (t.first.tick:Int)=r.first.tick ∧ (t.last.tick:Int)=r.last.tick ∧
    t.intervals.map (fun iv => ((iv.lo:Int),(iv.hi:Int),(iv.owner.val:Int))) =
      r.intervals.map (fun iv => (iv.lo,iv.hi,iv.owner)) := by
  unfold decodeTrace at ok
  split at ok
  · rename_i valid
    cases hdec : decodeIntervals r.intervals with
    | none => simp [hdec] at ok
    | some ivs =>
      simp [hdec] at ok
      subst ok
      simp only [rawValid,Bool.and_eq_true,decide_eq_true_eq,List.all_eq_true] at valid
      obtain ⟨⟨_,_,lo,hi⟩,_⟩ := valid
      exact ⟨Int.toNat_of_nonneg lo,Int.toNat_of_nonneg (Int.le_trans lo hi),
        decodeIntervals_preserves r.intervals ivs hdec⟩
  · contradiction

theorem reversed_rejected (rows : List Int) :
    ¬ importOK ⟨⟨7,5,0⟩,⟨7,5,100⟩,[⟨100,0,2⟩]⟩ rows := by
  rintro ⟨t,h,_⟩
  contradiction
theorem negative_raw_end_rejected (rows : List Int) :
    decodeTrace ⟨⟨7,5,0⟩,⟨7,5,100⟩,[⟨0,-1,2⟩]⟩=none ∧
    ¬ importOK ⟨⟨7,5,0⟩,⟨7,5,100⟩,[⟨0,-1,2⟩]⟩ rows := by
  exact ⟨rfl,fun ⟨_,h,_⟩ => by contradiction⟩
theorem unknown_owner_rejected (rows : List Int) :
    decodeTrace ⟨⟨7,5,0⟩,⟨7,5,1⟩,[⟨0,1,7⟩]⟩=none ∧
    ¬ importOK ⟨⟨7,5,0⟩,⟨7,5,1⟩,[⟨0,1,7⟩]⟩ rows := by
  exact ⟨rfl,fun ⟨_,h,_⟩ => by contradiction⟩
theorem negative_owner_rejected (rows : List Int) :
    decodeTrace ⟨⟨7,5,0⟩,⟨7,5,1⟩,[⟨0,1,-1⟩]⟩=none ∧
    ¬ importOK ⟨⟨7,5,0⟩,⟨7,5,1⟩,[⟨0,1,-1⟩]⟩ rows := by
  exact ⟨rfl,fun ⟨_,h,_⟩ => by contradiction⟩
theorem valid_aicpu_owner_control :
    importOK ⟨⟨7,5,0⟩,⟨7,5,1⟩,[⟨0,1,1⟩]⟩ [0,1,0,0,0,0,0] := by
  refine ⟨⟨⟨7,5,0⟩,⟨7,5,1⟩,[⟨0,1,1⟩]⟩,rfl,⟨rfl,rfl,by decide,by simp⟩,rfl⟩
theorem idle_rejected :
    ¬ importOK ⟨⟨7,5,0⟩,⟨7,5,100⟩,[⟨0,100,2⟩]⟩ [0,0,0,0,0,0,100] := by
  rintro ⟨t,ht,_,rows⟩
  cases ht
  exact (by decide : ¬ [0,0,0,0,0,0,100] =
    (histogram (ticks [⟨0,100,2⟩] 0 100)).map Int.ofNat) rows

theorem signed_span (r : RawTrace) (rows : List Int) (ok : importOK r rows) :
    (∀ v ∈ rows, 0≤v) ∧ (sumList (rows.map Int.toNat):Int)=r.last.tick-r.first.tick := by
  obtain ⟨t,ht,valid,rfl⟩ := ok
  obtain ⟨lo,hi,_⟩ := endpoints_preserved ht
  constructor
  · intro v hv
    obtain ⟨i,_,rfl⟩ := List.mem_map.mp hv
    exact Int.ofNat_zero_le _
  · have count : sumList (((histogram (ticks t.intervals t.first.tick t.span)).map
        Int.ofNat).map Int.toNat)=t.span := by
      simpa [List.map_map,Function.comp_def] using tick_partition t.intervals t.first.tick t.span
    rw [count,←lo,←hi]
    have order := valid.2.2.1
    unfold Trace.span
    omega

theorem waterfall (t : Trace) (h : validTrace t) :
    validTrace t ∧ sumList (histogram (ticks t.intervals t.first.tick t.span))=t.span :=
  ⟨h,tick_partition _ _ _⟩

theorem sub_tick : ceilDiv 2 5=1 ∧ ¬ (2 ≤ 0*5) := by decide

/-! INV-FORCE-EPLB-AND-SPEC-COMMIT. Force-EPLB assignments and scoped speculative commit. -/

def forceId (p h cursor : Nat) := h * (cursor % p) + cursor / p % h

theorem force_bijection (p h cursor : Nat) (hp : 0 < p) (hh : 0 < h) :
    forceId h p (forceId p h cursor) = cursor % (p*h) ∧
    forceId p h cursor / h = cursor % p := by
  have row := Nat.mod_lt (cursor / p) hh
  have col := Nat.mod_lt cursor hp
  have divId : forceId p h cursor / h = cursor % p := by
    simp [forceId, Nat.mul_add_div hh, Nat.div_eq_of_lt row]
  have modId : forceId p h cursor % h = cursor / p % h := by
    simp [forceId, Nat.mul_add_mod]
  refine ⟨?_, divId⟩
  change p * (forceId p h cursor % h) + forceId p h cursor / h % p = _
  rw [modId, divId, Nat.mod_eq_of_lt col, ← Nat.mod_mul_right_div_self,
    ← Nat.mod_mul_right_mod cursor p h]
  exact Nat.div_add_mod _ _

def classLoad (n m d : Nat) := n / m + if d < n % m then 1 else 0

theorem occurrence_index (n m d j : Nat) (hm : 0 < m) (hd : d < m) :
    d + m*j < n ↔ j < classLoad n m d := by
  have splitN := Nat.div_add_mod n m
  have remN := Nat.mod_lt n hm
  by_cases before : j < n/m
  · have a := Nat.mul_le_mul_left m (Nat.succ_le_of_lt before)
    rw [Nat.mul_succ] at a
    unfold classLoad
    split <;> omega
  · by_cases atQ : j = n/m
    · subst j
      unfold classLoad
      split <;> omega
    · have a := Nat.mul_le_mul_left m (show n/m+1 ≤ j by omega)
      rw [Nat.mul_succ] at a
      unfold classLoad
      split <;> omega

theorem rotated_class (a d j m : Nat) :
    (a + (d + m*j)) % m = (a+d) % m := by
  rw [← Nat.add_assoc, Nat.add_mul_mod_self_left]

theorem unrotate (a d m : Nat) (hm : 0 < m) (hd : d < m) :
    (((a+d) % m) + (m - a%m)) % m = d := by
  rw [Nat.add_mod a d m, Nat.mod_add_mod, Nat.mod_eq_of_lt hd]
  have ha := Nat.mod_lt a hm
  rw [show a%m + d + (m-a%m) = d+m by omega, Nat.add_mod_right, Nat.mod_eq_of_lt hd]

theorem occurrence_offset_iff (a i d m : Nat) (hm : 0 < m) (hd : d < m) :
    (a+i)%m = (a+d)%m ↔ ∃ j, i = d + m*j := by
  constructor
  · intro h
    have hi := Nat.mod_lt i hm
    have h' : (a + i%m)%m = (a+d)%m := by simpa only [Nat.add_mod_mod] using h
    have recover := congrArg (fun x => (x+(m-a%m))%m) h'
    simp only [unrotate a (i%m) m hm hi, unrotate a d m hm hd] at recover
    exact ⟨i/m, by have splitN := Nat.mod_add_div i m; omega⟩
  · rintro ⟨j,rfl⟩
    exact rotated_class a d j m

theorem peak_class_load (n m : Nat) (hm : 0 < m) :
    maxList ((List.range m).map (classLoad n m)) =
      MindIESimSpec.ShardingAndLayout.ceilDiv n m := by
  let peak := classLoad n m 0
  have ub : ∀ d, classLoad n m d ≤ peak := by
    intro d
    simp only [peak, classLoad]
    split <;> split <;> omega
  have member : peak ∈ (List.range m).map (classLoad n m) :=
    List.mem_map.mpr ⟨0, List.mem_range.mpr hm, rfl⟩
  have eqPeak : maxList ((List.range m).map (classLoad n m)) = peak := by
    apply Nat.le_antisymm
    · apply finite_max_upper_bound.mpr
      intro v hv
      obtain ⟨d, _, rfl⟩ := List.mem_map.mp hv
      exact ub d
    · exact finite_max_upper_bound.mp (Nat.le_refl _) peak member
  rw [eqPeak]
  unfold peak classLoad MindIESimSpec.ShardingAndLayout.ceilDiv
  have decomp := Nat.div_add_mod n m
  have remN := Nat.mod_lt n hm
  rw [show n + (m-1) = (n%m + (m-1)) + m*(n/m) by omega, Nat.add_mul_div_left _ _ hm]
  by_cases pos : 0 < n%m
  · have lo := (Nat.le_div_iff_mul_le hm).2 (show 1*m ≤ n%m+(m-1) by omega)
    have hi := (Nat.div_lt_iff_lt_mul hm).2 (show n%m+(m-1) < 2*m by omega)
    simp only [pos, if_true]
    omega
  · have tiny : n%m+(m-1) < m := by omega
    simp [pos, Nat.div_eq_of_lt tiny]

def indices (n p d : Nat) :=
  (List.range (classLoad n p d)).map (fun j => d+p*j)
theorem route_membership (n p h a d i : Nat) (hp : 0<p) (hh : 0<h) (hd : d<p) :
    i ∈ indices n p d ↔ i<n ∧ forceId p h (a+i)/h=(a+d)%p := by
  rw [(force_bijection p h (a+i) hp hh).2,occurrence_offset_iff a i d p hp hd]
  constructor
  · intro hi
    obtain ⟨j,hj,rfl⟩ := List.mem_map.mp hi
    exact ⟨(occurrence_index n p d j hp hd).mpr (List.mem_range.mp hj),j,rfl⟩
  · rintro ⟨hi,j,rfl⟩
    exact List.mem_map.mpr ⟨j,List.mem_range.mpr ((occurrence_index n p d j hp hd).mp hi),rfl⟩

structure SourceRow where
  (allocTokens validTokens : Nat)
  hValid : validTokens ≤ allocTokens
structure Source where
  (rank width : Nat)
  data : SourceRow
  widthPositive : 0 < width
def size (s : Source) := s.data.validTokens*s.width
def offset (s : Source) := (s.data.allocTokens*s.width+1)*s.rank

def row (s : Source) (p dst : Nat) :=
  indices (size s) p ((dst+(p-offset s%p))%p)
def groupLoad (ss : List Source) (p dst : Nat) := sumList (ss.map (fun s => (row s p dst).length))
theorem source_peak (s : Source) (p : Nat) (h : 0<p) :
    0 < s.width ∧ maxList ((List.range p).map (fun d => (row s p ((offset s+d)%p)).length)) =
      ceilDiv (size s) p := by
  refine ⟨s.widthPositive,?_⟩
  rw [←peak_class_load (size s) p h]
  congr 1
  apply List.map_congr_left
  intro d hd
  simp [row,indices,unrotate (offset s) d p h (List.mem_range.mp hd)]

theorem zero_width_live_rejected :
    ¬ ∃ s : Source, s.data.allocTokens=1 ∧ s.data.validTokens=1 ∧ s.width=0 := by
  rintro ⟨s,_,_,zero⟩
  have := s.widthPositive
  omega

def liveLoads (a b : SourceRow) :=
  [0,1].map (groupLoad [⟨0,1,a,by decide⟩,⟨1,1,b,by decide⟩] 2)
theorem collision : liveLoads ⟨1,1,by decide⟩ ⟨1,1,by decide⟩ = [2,0] := rfl
theorem padded_load : liveLoads ⟨1,1,by decide⟩ ⟨2,1,by decide⟩ = [1,1] := rfl
theorem full_load : liveLoads ⟨1,1,by decide⟩ ⟨2,2,by decide⟩ = [2,1] := rfl

def pgfMax := (List.range 4).flatMap (fun a => (List.range 4).map
  (fun b => if a/2=b/2 then 2 else 1))
theorem small_pgf : pgfMax.length=16 ∧ pgfMax.count 1=8 ∧ pgfMax.count 2=8 ∧
    2*sumList pgfMax=3*pgfMax.length := by decide

theorem rotate_back (a j p : Nat) (hp : 0<p) (hj : j<p) :
    (a + ((j+(p-a%p))%p))%p=j := by
  rw [Nat.add_mod_mod, ←Nat.mod_add_mod]
  have ha := Nat.mod_lt a hp
  rw [show a%p + (j+(p-a%p)) = j+p by omega,Nat.add_mod_right,Nat.mod_eq_of_lt hj]
theorem destination_row (s : Source) (p h dst i : Nat) (hp : 0<p) (hh : 0<h)
    (hd : dst<p) : i ∈ row s p dst ↔ i<size s ∧ forceId p h (offset s+i)/h=dst := by
  unfold row
  rw [route_membership _ _ _ _ _ _ hp hh (Nat.mod_lt _ hp),rotate_back _ _ _ hp hd]

inductive Gather {α : Type} : List α → List α → List α → Prop where
  | stop (xs) : Gather [] xs xs
  | pick {a ps left right rest} : Gather ps (left++right) rest →
      Gather (a::ps) (left++a::right) rest
theorem gather_perm {α} {p xs rest : List α} (h : Gather p xs rest) :
    xs.Perm (p++rest) := by
  induction h with
  | stop => exact List.Perm.refl _
  | pick _ ih => exact List.perm_middle.trans (.cons _ ih)

structure ParentRef where
  (slotId inc version : Nat)
  deriving DecidableEq, BEq, Inhabited
structure SlotRec where
  (req plane treeId slotId inc version : Nat)
  parent : Option ParentRef
  deriving DecidableEq, BEq, Inhabited
def SlotRec.ref (s : SlotRec) : ParentRef := ⟨s.slotId,s.inc,s.version⟩
def liveSlotUnique (ls : List SlotRec) := (ls.map SlotRec.slotId).Nodup
def resolve (ls : List SlotRec) (id : Nat) := ls.find? (fun s => s.slotId==id)

theorem resolve_member {ls : List SlotRec} (uniq : liveSlotUnique ls)
    {r : SlotRec} (member : r ∈ ls) : resolve ls r.slotId=some r := by
  induction ls with
  | nil => simp at member
  | cons a ls ih =>
    obtain ⟨fresh,rest⟩ := List.nodup_cons.mp uniq
    rcases List.mem_cons.mp member with rfl | tail
    · simp [resolve]
    · have different : a.slotId ≠ r.slotId := fun h =>
        fresh (h ▸ List.mem_map.mpr ⟨r,tail,rfl⟩)
      simpa [resolve,different] using ih rest tail

def chain (q plane : Nat) (gen : Nat → Nat) (parent : Option ParentRef) : List SlotRec → Bool
  | [] => true
  | r::rs => r.req==q && r.plane==plane && r.inc==gen r.slotId &&
      decide (r.parent=parent) && chain q plane gen (some r.ref) rs

theorem selected_owners (q plane : Nat) (gen : Nat → Nat) (pa : Option ParentRef)
    (rs : List SlotRec) (h : chain q plane gen pa rs=true) :
    ∀ r ∈ rs, r.req=q ∧ r.plane=plane ∧ r.inc=gen r.slotId := by
  induction rs generalizing pa with
  | nil => simp
  | cons a rs ih =>
    simp [chain,Bool.and_eq_true] at h
    intro r hr
    rcases List.mem_cons.mp hr with eq|tail
    · subst r; exact ⟨h.1.1.1.1,h.1.1.1.2,h.1.1.2⟩
    · exact ih _ h.2 _ tail

theorem parent_links {q plane gen pa rs} (chainOK : chain q plane gen pa rs=true) :
    ∀ e ∈ pairs rs, e.2.parent=some e.1.ref := by
  induction rs generalizing pa with
  | nil => simp [pairs]
  | cons a tail ih =>
    cases tail with
    | nil => simp [pairs]
    | cons b bs =>
      have tail : chain q plane gen (some a.ref) (b::bs)=true := by
        simp only [chain,Bool.and_eq_true] at chainOK ⊢
        exact chainOK.2
      intro e he
      rcases List.mem_cons.mp he with rfl | rest
      · simp only [chain,Bool.and_eq_true,decide_eq_true_eq] at tail
        exact tail.1.2
      · exact ih tail e rest

theorem pair_left {α : Type} {rs : List α} {e : α × α} (h : e ∈ pairs rs) : e.1 ∈ rs := by
  induction rs with
  | nil => simp [pairs] at h
  | cons a tail ih =>
    cases tail with
    | nil => simp [pairs] at h
    | cons b bs =>
      rcases List.mem_cons.mp h with rfl | rest
      · exact List.mem_cons_self
      · exact List.mem_cons_of_mem _ (ih rest)

def owns (q plane treeId : Nat) (x : SlotRec) :=
  x.req=q ∧ x.plane=plane ∧ x.treeId=treeId
instance (q plane treeId : Nat) (x : SlotRec) : Decidable (owns q plane treeId x) :=
  inferInstanceAs (Decidable (_ ∧ _ ∧ _))
def scopeSlots (live : List SlotRec) (q plane treeId : Nat) :=
  live.filter (fun x => decide (owns q plane treeId x))
def invalidate (live rest : List SlotRec) :=
  live.filter (fun s => !(rest.map SlotRec.slotId).contains s.slotId)
theorem scope_partition {p live rest : List SlotRec} {q plane treeId}
    (g : Gather p (scopeSlots live q plane treeId) rest) :
    (scopeSlots live q plane treeId).Perm (p++rest) ∧
    ∀ x ∈ p++rest, x ∈ live ∧ owns q plane treeId x := by
  refine ⟨gather_perm g,?_⟩
  intro x hx
  simpa [scopeSlots] using (gather_perm g).mem_iff.mpr hx

inductive CommitDisposition where
  | activeCommit
  | retireTree
  deriving DecidableEq

def commitAuthorized (disp : CommitDisposition) (p : List SlotRec) : Prop :=
  match disp with
  | .activeCommit => ∃ root tail, p = root :: tail ∧ root.parent = none
  | .retireTree => p = []

theorem tree_commit (disp : CommitDisposition) (p live rest : List SlotRec)
    (q plane treeId : Nat) (auth : commitAuthorized disp p)
    (g : Gather p (scopeSlots live q plane treeId) rest)
    (unique : liveSlotUnique live) (gen : Nat → Nat) (ok : chain q plane gen none p=true) :
    (scopeSlots live q plane treeId).Perm (p++rest) ∧
    (∀ e ∈ pairs p, e.2.parent=some e.1.ref ∧ resolve live e.1.slotId=some e.1) ∧
    (∀ x ∈ p, resolve (invalidate live rest) x.slotId=some x) ∧
    (disp = .activeCommit → ∃ root ∈ p, root.parent=none ∧
      resolve (invalidate live rest) root.slotId=some root) ∧
    (disp = .retireTree → p = [] ∧ ∀ x ∈ scopeSlots live q plane treeId,
      resolve (invalidate live rest) x.slotId=none) ∧
    (∀ x ∈ rest, owns q plane treeId x ∧ x.slotId ∉ p.map SlotRec.slotId) ∧
    ∀ x ∈ live, x.req≠q ∨ x.plane≠plane ∨ x.treeId≠treeId →
      resolve (invalidate live rest) x.slotId=some x := by
  obtain ⟨perm,member⟩ := scope_partition g
  have scopedUnique : liveSlotUnique (scopeSlots live q plane treeId) :=
    ((List.filter_sublist).map SlotRec.slotId).nodup unique
  have all := (perm.map SlotRec.slotId).nodup_iff.mp scopedUnique
  rw [List.map_append] at all
  have pSurvives : ∀ x ∈ p, resolve (invalidate live rest) x.slotId = some x := by
    intro x hx
    have liveX : x ∈ live := (member x (List.mem_append_left _ hx)).1
    have absent : x.slotId ∉ rest.map SlotRec.slotId := fun present =>
      (List.pairwise_append.mp all).2.2 x.slotId (List.mem_map.mpr ⟨x,hx,rfl⟩) x.slotId present rfl
    apply resolve_member (((List.filter_sublist).map SlotRec.slotId).nodup unique)
    simpa [invalidate,liveX] using absent
  refine ⟨perm,?_,pSurvives,?_,?_,?_,?_⟩
  · intro e he
    exact ⟨parent_links ok e he,resolve_member unique
      (member _ (List.mem_append_left _ (pair_left he))).1⟩
  · intro hact
    subst hact
    obtain ⟨root,tail,rfl,hroot⟩ := auth
    exact ⟨root,List.mem_cons_self,hroot,pSurvives root (List.mem_cons_self)⟩
  · intro hret
    subst hret
    have hp : p = [] := auth
    refine ⟨hp,?_⟩
    intro x hx
    have xRest : x ∈ rest := by
      have hpr := perm.mem_iff.mp hx
      simpa [hp] using hpr
    have xInRestId : x.slotId ∈ rest.map SlotRec.slotId := List.mem_map.mpr ⟨x,xRest,rfl⟩
    unfold resolve
    rw [List.find?_eq_none]
    intro s hs eq
    simp only [invalidate,List.mem_filter,Bool.not_eq_true'] at hs
    have heq : s.slotId = x.slotId := by simpa using eq
    have hcont : (rest.map SlotRec.slotId).contains s.slotId = true := by
      simpa [heq] using xInRestId
    rw [hs.2] at hcont
    contradiction
  · intro x hx
    exact ⟨(member x (List.mem_append_right _ hx)).2,fun present =>
      (List.pairwise_append.mp all).2.2 x.slotId present x.slotId (List.mem_map.mpr ⟨x,hx,rfl⟩) rfl⟩
  · intro x liveX foreign
    have absent : x.slotId ∉ rest.map SlotRec.slotId := by
      rintro present
      obtain ⟨y,hy,idEq⟩ := List.mem_map.mp present
      obtain ⟨liveY,ownerY⟩ := member y (List.mem_append_right _ hy)
      have same := resolve_member unique liveY
      rw [idEq,resolve_member unique liveX] at same
      have eq := Option.some.inj same
      subst y
      rcases foreign with h | h | h
      · exact h ownerY.1
      · exact h ownerY.2.1
      · exact h ownerY.2.2
    apply resolve_member (((List.filter_sublist).map SlotRec.slotId).nodup unique)
    simpa [invalidate,liveX] using absent

def node (q v : Nat) (p : Option Nat) : SlotRec :=
  ⟨q,0,0,v,1,v,p.map (fun i => ⟨i,1,i⟩)⟩
def rootA : SlotRec := ⟨0,0,0,10,1,7,none⟩
def rootB : SlotRec := ⟨0,0,0,11,1,7,none⟩
def child : SlotRec := ⟨0,0,0,12,1,8,some rootB.ref⟩
theorem two_roots :
    liveSlotUnique [rootA,rootB,child] ∧ rootA.version=rootB.version ∧
    resolve [rootA,rootB,child] 11=some rootB ∧
    chain 0 0 (fun _ => 1) none [rootB,child]=true ∧
    chain 0 0 (fun _ => 1) none [rootA,child]=false := by unfold liveSlotUnique; decide

def tree := [node 0 0 none,node 0 1 (some 0),node 0 2 (some 0),
  node 0 3 (some 1),node 0 4 (some 2)]
theorem branch_controls :
    chain 0 0 (fun _ => 1) none (tree.take 3)=false ∧
    chain 0 0 (fun _ => 1) none [tree[0]!,tree[2]!,tree[4]!]=true ∧
    chain 0 0 (fun _ => 1) none [tree[0]!,node 1 2 (some 0)]=false := by decide

theorem actual_gather : Gather [node 0 0 none,node 0 2 (some 0),node 0 4 (some 2)] tree
    [node 0 1 (some 0),node 0 3 (some 1)] := by
  apply Gather.pick (left:=[])
  apply Gather.pick (left:=[node 0 1 (some 0)])
  apply Gather.pick (left:=[node 0 1 (some 0),node 0 3 (some 1)]) (right:=[])
  exact .stop _

def slot55 : SlotRec := ⟨99,2,0,55,1,7,none⟩
def otherTree : SlotRec := ⟨0,0,8,56,1,7,none⟩
def liveForest := [rootA,slot55,rootB,otherTree,child]
theorem foreign_rest_rejected :
    ¬ Gather [rootB,child] (scopeSlots [rootB,slot55,child] 0 0 0) [slot55] := by
  intro g
  have h := (scope_partition g).2 slot55 (by simp)
  exact (by decide : ¬ owns 0 0 0 slot55) h.2
theorem other_tree_rest_rejected :
    ¬ Gather [rootB,child] (scopeSlots liveForest 0 0 0) [rootA,otherTree] := by
  intro g
  have h := (scope_partition g).2 otherTree (by simp)
  exact (by decide : ¬ owns 0 0 0 otherTree) h.2
theorem forest_control :
    Gather [rootB,child] (scopeSlots liveForest 0 0 0) [rootA] ∧
    invalidate liveForest [rootA]=[slot55,rootB,otherTree,child] := by
  refine ⟨?_,rfl⟩
  change Gather [rootB,child] [rootA,rootB,child] [rootA]
  apply Gather.pick (left:=[rootA]) (right:=[child])
  apply Gather.pick (left:=[rootA]) (right:=[])
  exact .stop _

theorem empty_active_commit_rejected :
    Gather [] (scopeSlots [rootB,child] 0 0 0) [rootB,child] ∧
    ¬ commitAuthorized .activeCommit [] := by
  refine ⟨.stop _,?_⟩
  rintro ⟨root,tail,h,_⟩
  contradiction

theorem active_commit_preserves_anchor :
    commitAuthorized .activeCommit [rootB,child] ∧
    resolve (invalidate liveForest [rootA]) rootB.slotId = some rootB ∧
    resolve (invalidate liveForest [rootA]) child.slotId = some child := by
  exact ⟨⟨rootB,[child],rfl,rfl⟩,rfl,rfl⟩

theorem explicit_retire_tree_control :
    commitAuthorized .retireTree [] ∧
    Gather [] (scopeSlots liveForest 0 0 0) [rootA,rootB,child] ∧
    invalidate liveForest [rootA,rootB,child] = [slot55,otherTree] := by
  exact ⟨rfl,.stop _,rfl⟩

end MindIESimSpec.Wave5C2
