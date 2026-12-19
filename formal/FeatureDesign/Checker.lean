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

/-!
Kernel replay of a finite structural design. Primitive shapes, non-matrix
work, placement and unconfirmed service premises are inputs. All comparisons
use natural numbers, including the two directions of every finite frontier.
-/
namespace FeatureDesign

def up (n d : Nat) : Nat := (n + (d - 1)) / d

def charge (n rate : Nat) : Nat :=
  if rate = 0 then 0 else up (n * 1000000000) rate

theorem fit_iff (work rate budget : Nat) (pos : 0 < rate) :
    charge work rate ≤ budget ↔ work * 1000000000 ≤ budget * rate := by
  simp only [charge, if_neg (Nat.ne_of_gt pos), up]
  rw [← Nat.lt_succ_iff, Nat.div_lt_iff_lt_mul pos, Nat.succ_mul]
  omega

structure Rates where
  mac : Nat
  hbm : Nat
  net : Nat
  host : Nat
  round : Nat
  tickRate : Nat
  castRate : Nat
  mte1 : Nat
  mte2 : Nat
  mte3 : Nat
  fixpipe : Nat
  egress : Nat
  l0a : Nat
  vectorIn : Nat
  pipeIn : Nat

structure Work where
  mac : Nat
  hbm : Nat
  net : Nat
  host : Nat
  rounds : Nat
  fixed : Nat
  ticks : Nat
  dequant : Nat
  l0 : Nat
  l1 : Nat
  ub : Nat
  output : Nat
  ops : Nat
  store : Nat
  lhs : Nat
  unpack : Nat
  accum : Nat
  deriving BEq

structure Bill where
  work : Work
  ns : Nat
  deriving BEq

def Work.plus (a b : Work) : Work :=
  ⟨a.mac+b.mac,a.hbm+b.hbm,a.net+b.net,a.host+b.host,a.rounds+b.rounds,a.fixed+b.fixed,
   a.ticks+b.ticks,a.dequant+b.dequant,a.l0+b.l0,a.l1+b.l1,a.ub+b.ub,a.output+b.output,a.ops+b.ops,
   a.store+b.store,a.lhs+b.lhs,a.unpack+b.unpack,a.accum+b.accum⟩

def Work.floor (w : Work) (r : Rates) : Nat :=
  let outer := max (max (charge w.mac r.mac) (charge w.hbm r.hbm))
      (max (charge w.net r.net + w.rounds * r.round)
        (max (charge w.host r.host) (charge w.store r.egress)))
  if w.ticks == 0 then outer else
    max outer (max (max (charge w.ticks r.tickRate) (charge w.dequant r.castRate))
      (max (max (max (charge w.l0 r.mte1) (charge w.l1 r.mte2))
           (max (charge w.ub r.mte3) (charge w.output r.fixpipe)))
        (max (charge w.lhs r.l0a) (max (charge w.unpack r.vectorIn) (charge w.accum r.pipeIn)))))

def zero : Work := ⟨0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0⟩
def empty : Bill := ⟨zero,0⟩

def serial (x y : Bill) : Bill := ⟨x.work.plus y.work, x.ns + y.ns⟩

def repeated (x : Bill) (n : Nat) : Bill :=
  let w := x.work
  ⟨⟨w.mac*n,w.hbm*n,w.net*n,w.host*n,w.rounds*n,w.fixed*n,
    w.ticks*n,w.dequant*n,w.l0*n,w.l1*n,w.ub*n,w.output*n,w.ops*n,w.store*n,w.lhs*n,w.unpack*n,w.accum*n⟩,x.ns*n⟩

def branch (r : Rates) (x y : Bill) : Bill :=
  let sum := x.work.plus y.work
  ⟨sum, max (max x.ns y.ns) (sum.floor r)⟩

theorem branch_fits (r : Rates) (x y : Bill) (deadline : Nat) :
    (branch r x y).ns ≤ deadline ↔ x.ns ≤ deadline ∧ y.ns ≤ deadline ∧
      (x.work.plus y.work).floor r ≤ deadline := by
  simp only [branch, Nat.max_le, and_assoc]

theorem dispatch_before_return (a b c : Bill) :
    (serial (serial a b) c).ns = a.ns + b.ns + c.ns := rfl

structure Lane where
  mode : Nat
  k : Nat
  rate : Nat
  width : Nat
  deriving BEq

def allowed (lanes : List Lane) (needed : List Nat) : Bool :=
  needed.all (fun i => lanes.any (fun x => x.mode == i))

def admission (lanes : List Lane) (supported denied : List Nat) (rate : Nat) : Bool :=
  (lanes.map Lane.mode) == supported && supported.eraseDups == supported &&
  supported.all (fun i => !denied.contains i) &&
  (lanes.isEmpty || (rate > 0 && supported.contains 0 &&
    (List.range 11).all (fun i => supported.contains i || denied.contains i))) &&
  lanes.all (fun l => l.k > 0 && l.rate > 0 && rate % l.rate == 0 &&
    [16,16,32,32,8,4,8,8,8,8,4][l.mode]? == some l.width)

theorem supported_issue (lanes : List Lane) (requested : List Nat)
    (admissible : allowed lanes requested = true) (i : Nat) (mem : i ∈ requested) :
    ∃ l ∈ lanes, l.mode = i := by
  simp [allowed] at admissible
  exact admissible i mem

def alignUp (n d : Nat) : Nat := up n d * d

theorem align_cover (n d : Nat) (pos : d > 0) : n ≤ alignUp n d := by
  have h := Nat.mod_lt (n + (d - 1)) pos
  have e := Nat.mod_add_div (n + (d-1)) d
  unfold alignUp up
  rw [Nat.mul_comm]
  omega

structure Pack where
  bits : Nat
  group : Nat
  scale : Nat
  zeroBits : Nat
  align : Nat
  groupRows : Nat
  c0 : Nat
  auxBits : Nat
  aux : Nat
  mode : Nat
  deriving BEq

def Pack.ok (p : Pack) : Bool :=
  p.bits > 0 && p.groupRows > 0 && p.align > 0 && (p.c0 == 1 || p.c0*p.bits == 256) &&
  (p.group != 0 || (p.scale == 0 && p.zeroBits == 0)) && p.mode < 11

def Pack.storage (p : Pack) (rows cols : Nat) : Nat :=
  let n := alignUp rows p.c0
  let k := if p.c0 == 1 then cols else alignUp cols 16
  let groups := if p.group = 0 then 0 else up k p.group
  let planes := up (groups*p.scale) 8 + up (groups*p.zeroBits) 8
  let payload := up (k*p.bits) 8
  let row := payload + if p.groupRows == 1 then planes else 0
  let extra := if p.groupRows == 1 then 0 else up n p.groupRows * planes
  n * alignUp row p.align + extra + up (n*p.auxBits) 8 + p.aux

def paddedM (calls reads : Nat) : Nat :=
  let n := max 1 reads
  let q := calls / n
  let r := calls % n
  (n-r)*alignUp q 16 + r*alignUp (q+1) 16

theorem paddedM_cover (calls reads : Nat) : calls ≤ paddedM calls reads := by
  let n := max 1 reads
  have pos : n > 0 := by omega
  have lt := Nat.mod_lt calls pos
  have h := Nat.mod_add_div calls n
  have le : calls % n ≤ n := Nat.le_of_lt lt
  have eq : calls = (n - calls%n)*(calls/n) + calls%n*(calls/n+1) := by
    rw [Nat.mul_add, Nat.mul_one, ← Nat.add_assoc, ← Nat.add_mul, Nat.sub_add_cancel le]
    omega
  exact Nat.le_trans (Nat.le_of_eq eq) (Nat.add_le_add
    (Nat.mul_le_mul_left _ (align_cover _ 16 (by decide)))
    (Nat.mul_le_mul_left _ (align_cover _ 16 (by decide))))

structure Term where
  rows : Nat
  cols : Nat
  copies : Nat
  bits : Nat
  group : Nat
  scale : Nat
  zero : Nat
  align : Nat
  calls : Nat
  reads : Nat
  bytes : Nat
  groupRows : Nat
  c0 : Nat
  auxBits : Nat
  aux : Nat
  mode : Nat
  ops : Nat
  castBytes : Nat
  tailCalls : Nat
  tailReads : Nat

def Term.padded (x : Term) : Nat :=
  paddedM (x.calls - x.tailCalls) (x.reads - x.tailReads) + paddedM x.tailCalls x.tailReads

theorem chunk_cover (x : Term) : x.calls ≤ x.padded := by
  unfold Term.padded
  have a := paddedM_cover (x.calls - x.tailCalls) (x.reads - x.tailReads)
  have b := paddedM_cover x.tailCalls x.tailReads
  omega

def Term.pack (x : Term) : Pack :=
  ⟨x.bits,x.group,x.scale,x.zero,x.align,x.groupRows,x.c0,x.auxBits,x.aux,x.mode⟩

def Term.ok (x : Term) (lanes : List Lane) : Bool :=
  x.pack.ok && x.rows > 0 && x.cols > 0 && x.copies > 0 &&
  x.bytes == x.copies * x.pack.storage x.rows x.cols &&
  x.tailReads ≤ x.reads && x.tailCalls ≤ x.calls && (x.tailReads != 0 || x.tailCalls == 0) &&
  (if lanes.isEmpty || x.calls == 0 then x.ops == 0 && x.castBytes == 0 else
    lanes.any fun l => x.mode == l.mode &&
      x.ops == 2 * x.padded * alignUp x.rows 16 * alignUp x.cols l.k * x.copies &&
      x.castBytes == (if x.bits < l.width then up (x.rows*x.cols*l.width) 8*x.copies*x.reads else 0))

def issue (r : Rates) (lanes : List Lane) (x : Term) : Work :=
  let raw := x.rows*x.cols*x.copies*x.calls
  let w := {zero with mac := raw, hbm := x.reads*x.bytes}
  if lanes.isEmpty || x.calls == 0 then w else
    let l := (lanes.find? (fun lane => lane.mode == x.mode)).getD ⟨0,0,0,0⟩
    {w with
      ticks := x.ops*(r.tickRate/l.rate), dequant := x.castBytes,
      l0 := up (alignUp x.rows 16*alignUp x.cols l.k*l.width) 8*x.copies*x.reads,
      l1 := if x.castBytes > 0 then x.castBytes else x.bytes*x.reads,
      ub := x.castBytes, output := 2*x.calls*x.rows*x.copies, ops := x.ops,
      lhs := up (x.padded * alignUp x.cols l.k * l.width) 8,
      unpack := if x.castBytes > 0 then x.bytes*x.reads else 0,
      accum := 4 * x.padded * alignUp x.rows 16 * x.copies}

def kernel (r : Rates) (lanes : List Lane) (extra : Work) (ts : List Term) : Bill :=
  let ticks := if extra.mac == 0 then 0 else
    let bf := (lanes.find? (fun l => l.mode == 0)).getD ⟨0,0,0,0⟩
    2*extra.mac*(r.tickRate/bf.rate)
  let ops := if lanes.isEmpty then 0 else 2*extra.mac
  let w := ts.foldl (fun a x => a.plus (issue r lanes x)) {extra with ticks := ticks, ops := ops}
  ⟨w, max (w.floor r) w.fixed⟩

/-- A matrix kernel cannot hide a transport. DMA may use the corresponding
local HBM port, but must never do MACs or occupy a second external port. -/
def atomic (b : Bill) : Bool :=
  let w := b.work
  (w.net == 0 && w.rounds == 0 && w.host == 0 && w.store == 0) ||
    (w.mac == 0 && w.fixed == 0 &&
      ((w.host == 0 && w.store == 0 && (w.hbm == 0 || w.hbm == w.net)) ||
       (w.net == 0 && w.rounds == 0 && w.host+w.store == w.hbm && w.host*w.store == 0)))

def dma (r : Rates) (n : Nat) (handoff : Bool := false) : Bill :=
  kernel r [] {zero with hbm := if handoff then n else 0, net := n} []

structure Mesh where
  tp : Nat
  dp : Nat
  pcp : Nat
  dcp : Nat
  ep : Nat
  etp : Nat
  pp : Nat
  cuts : List Nat
  deriving BEq

def Mesh.size (m : Mesh) := m.tp*m.dp*m.pcp*m.pp

def Mesh.ok (m : Mesh) : Bool :=
  let plane := m.tp*m.dp
  let bank := m.ep*m.etp
  m.size > 0 && m.dcp > 0 && bank > 0 && (m.tp*m.pcp)%m.dcp == 0 &&
    (plane*m.pcp)%bank == 0 && (plane%bank == 0 || bank%plane == 0)

/-- The seven axes are filters over divisors, not lists of handwritten meshes. -/
structure Grid where
  tp : List Nat
  dp : List Nat
  pcp : List Nat
  dcp : List Nat
  ep : List Nat
  etp : List Nat
  pp : List Nat
  cuts : List Nat

def widths (n : Nat) (allow : List Nat) : List Nat :=
  ((List.range n).map Nat.succ).filter fun w =>
    n % w == 0 && (allow.isEmpty || allow.contains w)

def enumerate (devices depth : Nat) (moe : Bool) (g : Grid) : List Mesh :=
  (widths devices g.pp).flatMap fun pp =>
    if pp > depth || (!g.cuts.isEmpty && g.cuts.length+1 != pp) then [] else
    let w := devices / pp
    (widths w g.tp).flatMap fun t =>
      (widths (w / t) g.dp).flatMap fun d =>
        let p := w / (t*d)
        if !g.pcp.isEmpty && !g.pcp.contains p then [] else
        (widths (t*p) g.dcp).flatMap fun c =>
          (widths w g.ep).flatMap fun e =>
            (widths (w/e) g.etp).filterMap fun s =>
              let m : Mesh := ⟨t,d,p,c,e,s,pp,g.cuts⟩
              if m.ok && (if moe then e*s%t == 0 else e*s == 1) then some m else none

def groups (n depth : Nat) (moe : Bool) (modes : List Bool) (splits : List Nat)
    (g p d : Grid) : List (Bool × Mesh × Mesh) :=
  modes.flatMap fun split =>
    if split then
      let counts := if splits.isEmpty then (List.range (n-1)).map Nat.succ else splits
      counts.flatMap fun k =>
        (enumerate k depth moe p).flatMap fun x =>
          (enumerate (n-k) depth moe d).map fun y => (true,x,y)
    else
      (enumerate n depth moe g).map fun x => (false,x,x)

structure Edge where
  src : Nat
  last : Nat
  kind : Nat
  bytes : Nat

def boundary (edges : List Edge) (cut : Nat) (residual : Nat) : Nat :=
  edges.foldl (fun total e =>
    if e.src < cut ∧ cut ≤ e.last then total + e.bytes else total) residual

def uniqueEdges : List Edge → Bool
  | [] => true
  | e :: es => e.src < e.last && es.all (fun x => x.src != e.src || x.kind != e.kind) &&
     uniqueEdges es

structure Cell where
  weight : Nat
  cache : Nat
  hostWeight : Nat
  hostCache : Nat
  scratch : Nat
  state : Nat
  promptState : Nat
  job : Bill

def stored (x : Cell) (tensors : List (Term × Nat)) (replicas draft : Nat) : Bool :=
  let bytes := tensors.foldl (fun total p => total+p.1.bytes*p.2) 0
  x.weight == draft + (if replicas = 0 then bytes else 0) &&
    x.hostWeight == replicas*bytes

/-- Cache layouts are independent of position counts. Static affine planes
    reside once on a producer; dynamic scales belong to a physical row. -/
structure Bank where
  index : Nat
  width : Nat
  bits : Nat
  group : Nat
  scale : Nat
  offset : Nat
  align : Nat
  split : Nat
  row : Nat
  deviceRows : Nat
  hostRows : Nat
  stateRows : Nat
  promptRows : Nat
  readRows : Nat
  writeRows : Nat
  metadata : Nat
  staticBits : Nat
  owner : Nat

def Bank.ok (b : Bank) : Bool :=
  let p : Pack := ⟨b.bits,b.group,b.scale,b.offset,b.align,1,1,0,0,0⟩
  let v := if b.split == 1 then b.width/2 else 0
  p.ok && b.width > 0 && b.split ≤ 1 && b.index ≤ 1 && b.owner ≤ 1 &&
    b.row == p.storage 1 (b.width-v)+v &&
    b.metadata == b.owner * up ((if b.split == 1 then v else b.width)*b.staticBits) 8 &&
    b.promptRows ≤ b.stateRows && (b.deviceRows == 0 || b.hostRows == 0)

structure Lookup where
  width : Nat
  rows : Nat
  row : Nat
  localRows : Nat
  hostRows : Nat
  lookups : Nat
  shards : Nat

def Lookup.ok (t : Lookup) : Bool :=
  t.width > 0 && t.row > 0 && t.shards > 0 &&
    (t.localRows == 0 || t.hostRows == 0) &&
    t.localRows + t.hostRows == up t.rows t.shards

def checkBanks (x : Cell) (banks : List Bank) (draft : List Cell) (tables : List Lookup)
    (device host state prompt activations selectors : Nat) (attention selection : List Bill) : Bool :=
  let amount := fun f => (banks.map fun b => b.row * f b).sum
  let traffic := fun channel => amount (fun b =>
    if b.index == channel then b.readRows+b.writeRows else 0)
  let table := fun f => (tables.map fun t => t.row * f t).sum
  banks.all Bank.ok && tables.all Lookup.ok &&
    table Lookup.localRows ≤ device && table Lookup.hostRows ≤ host &&
    table Lookup.lookups ≤ activations &&
    x.cache == device + amount Bank.deviceRows + (banks.map Bank.metadata).sum +
      (draft.map Cell.cache).sum &&
    x.hostCache == host + amount Bank.hostRows &&
    x.state == state + amount Bank.stateRows + (draft.map Cell.state).sum &&
    x.promptState == prompt + amount Bank.promptRows + (draft.map Cell.promptState).sum &&
    activations + traffic 0 == (attention.map fun j => j.work.hbm).sum &&
    selectors + traffic 1 == (selection.map fun j => j.work.hbm).sum

def checkPrediction (cell : Cell) (draft : List Cell) (order : List Nat)
    (main extract step feedback : Bill) (size : Nat) : Bool :=
  let paid := order.filterMap (fun i => draft[i]?)
  let bill := paid.foldl (fun a b => serial a b.job) empty
  order.length == paid.length && !paid.isEmpty && step == bill &&
    size == (draft.map Cell.weight).sum &&
    cell.job == serial (serial main extract) (serial step feedback) &&
    draft.all (fun d => d.scratch ≤ cell.scratch && d.hostWeight == 0 && d.hostCache == 0)

def standalone (parts : List (Nat × Cell)) (summary : List Nat) (positions : Nat) : Bool :=
  summary == [positions, 1, (parts.map fun p => p.1 * p.2.weight).sum,
    (parts.map fun p => p.1 * p.2.cache).sum]

def iterationWire (r : Rates) (m : Mesh) (batch images width act steps : Nat) (feedback : Bill) : Bool :=
  let volume := up batch m.dp * up images m.pcp * width * act
  let packet := {zero with net := volume, rounds := 1}
  let hop : Bill := ⟨packet, packet.floor r⟩
  feedback == (if m.pp > 1 then repeated hop (steps-1) else empty)

/-- Counterfactual precision edits are local to the appropriate role. -/
def binding (t : Term) (p : Pack) (bits : Nat) : Bool :=
  t.pack == (if bits == 0 then p else {p with bits := bits})

def region (b : Bank) (p : Pack) (staticBits split : Nat) : Bool :=
  b.bits == p.bits && b.group == p.group && b.scale == p.scale &&
  b.offset == p.zeroBits && b.align == p.align &&
  b.staticBits == staticBits && b.split == split

structure Routing where
  slots : Nat
  peak : Nat
  active : Nat
  packet : Nat
  tokens : Nat
  hot : Nat
  source : Nat
  tailPeak : Nat
  tailActive : Nat

def routed (x : Routing) (experts fanout ep copies balance width batch len chunk banks hotNum hotDen : Nat) : Bool :=
  let jobs := x.tokens*fanout
  let peak := fun (n h : Nat) =>
    if balance = 1 then max (up (n*fanout) ep) (up h copies)
    else up h copies + up (n*fanout-h) ep
  let active := fun (k : Nat) =>
    let n := up (batch*k) banks
    let h := up (n*x.hot) x.tokens
    min x.slots (peak n h - (up h copies - 1))
  ep > 0 && copies > 0 && banks > 0 && chunk > 0 && hotDen > 0 &&
    x.tokens == (if experts = 0 then 0 else up (batch*len) banks) &&
    x.hot == min jobs (up (x.tokens*hotNum) hotDen) && x.hot ≤ x.tokens &&
    x.peak == peak x.tokens x.hot && x.source == up x.tokens ep * fanout &&
    x.slots == (if experts = 0 then 0 else up (experts+copies-1) ep) &&
    x.tailActive == active (len%chunk) &&
    x.tailPeak == peak (up (batch*(len%chunk)) banks) (up (up (batch*(len%chunk)) banks*x.hot) x.tokens) &&
    x.active == len/chunk*active chunk + x.tailActive &&
    x.packet == up (max x.peak x.source * (ep-1)) ep * width

/-- For each microbatch the dispatch and combine conserve the same remote
jobs. All matrices of a routed tile use its peak count and touched blocks. -/
def conserveExperts (xs : List Routing) (outbound inbound : List Bill)
    (tiles : List (List Term)) : Bool :=
  let traffic := (xs.map Routing.packet).sum
  let counts := tiles.filterMap List.head?
  (outbound.map fun b => b.work.net).sum == traffic &&
    (inbound.map fun b => b.work.net).sum == traffic &&
    (counts.map Term.calls).sum == (xs.map Routing.peak).sum &&
    (counts.map Term.reads).sum == (xs.map Routing.active).sum &&
    (counts.map Term.tailCalls).sum == (xs.map Routing.tailPeak).sum &&
    (counts.map Term.tailReads).sum == (xs.map Routing.tailActive).sum &&
    tiles.all (fun terms => match terms with
      | [] => false
      | x :: more => more.all fun y => x.calls == y.calls && x.reads == y.reads &&
          x.tailCalls == y.tailCalls && x.tailReads == y.tailReads)

/-- A run of identical layers. The second placement is the other colocated
phase, or the same phase when the pools are independent. -/
structure Run where
  x : Cell
  y : Cell
  count : Nat

structure Totals where
  length : Nat
  resident : Nat
  scratch : Nat
  host : Nat
  state : Nat
  promptState : Nat
  bill : Bill

def accumulate (a : Totals) (s : Run) : Totals :=
  let x := s.x
  let y := s.y
  let n := s.count
  let cost := repeated x.job n
  ⟨a.length+n, a.resident+n*max (x.weight+x.cache) (y.weight+y.cache),
    max a.scratch (max x.scratch y.scratch),
    a.host+n*max (x.hostWeight+x.hostCache) (y.hostWeight+y.hostCache),
    a.state+n*x.state, a.promptState+n*x.promptState, serial a.bill cost⟩

structure Stage where
  first : Nat
  stop : Nat
  hbm : Nat
  host : Nat
  state : Nat
  promptState : Nat
  wire : Nat
  bill : Bill
  ns : Nat

def checkStage (r : Rates) (s : Stage) (runs : List Run) : Bool :=
  let t := runs.foldl accumulate ⟨0,0,0,0,0,0,empty⟩
  s.first < s.stop && s.first + t.length == s.stop &&
    s.hbm == t.resident+t.scratch && s.host == t.host && s.state == t.state &&
    s.promptState == t.promptState && s.promptState ≤ s.state &&
    s.bill == serial t.bill (dma r s.wire) && s.ns == s.bill.ns

structure Phase where
  hbm : Nat
  host : Nat
  wire : Nat
  handoff : Nat
  endpoint : Nat
  job : Bill
  tokens : Nat
  limit : Nat

def checkCuts (edges : List Edge) (residual n : Nat) :
    List Stage → List Nat → Nat → Bool
  | [], [], start => start == n
  | [s], [], start => s.first == start && s.stop == n && s.wire == 0
  | s :: ss, c :: cs, start => s.first == start && s.stop == c &&
      s.wire == boundary edges c residual && checkCuts edges residual n ss cs c
  | _, _, _ => false

def checkPhase (r : Rates) (n pp : Nat) (p : Phase) (stages : List Stage)
    (cuts : List Nat) (edges : List Edge) (residual : Nat) (work : Work)
    (time top bottom : Nat) : Bool :=
  let bill := stages.foldl (fun a s => serial a s.bill) empty
  let peak := stages.foldl (fun a s => max a s.hbm) 0
  uniqueEdges edges && edges.all (fun e => e.last < n) &&
    stages.length == pp && checkCuts edges residual n stages cuts 0 &&
    p.hbm == peak && p.host == (stages.map Stage.host).sum &&
    p.wire == (stages.map Stage.wire).sum &&
    p.endpoint == stages.foldl (fun a s => max a s.promptState) 0 &&
    p.job == serial bill (dma r p.handoff true) && time == p.job.ns && work == p.job.work &&
    (if time == 0 then top == 0 && bottom == 0 else top == p.tokens*1000000 && bottom == time)

/-!
Independent Bellman replay for an unlocked continuous pipeline. A position
represents the start of a new segment, and its distance already pays that cut.
A backwards scan enumerates all fitting predecessors. Nonnegative resident
and workspace costs permit stopping at the first capacity violation.
-/
structure Position where
  weight : Nat
  scratch : Nat
  cut : Nat
  distance : Nat

def segment (cap : Nat) : List Position → Nat → Nat → Nat → Nat
  | [], _, _, best => best
  | x :: xs, used, scratch, best =>
    let live := used + x.weight
    let temp := max scratch x.scratch
    if live + temp > cap then best
    else segment cap xs live temp (min best x.distance)

/-- One completed stage, prefix sum and peak. The first layer cannot be a cut. -/
def seed (cap infinity : Nat) : List Position → Nat → Nat → Bool → List Position
  | [], _, _, _ => []
  | x :: xs, used, scratch, first =>
    let d := if first || used + scratch > cap then infinity else x.cut
    {x with distance := d} :: seed cap infinity xs (used+x.weight) (max scratch x.scratch) false

def advance (cap infinity : Nat) : List Position → List Position → List Position
  | [], _ => []
  | x :: xs, rev =>
    let d := segment cap rev 0 0 infinity
    {x with distance := min infinity (x.cut+d)} :: advance cap infinity xs (x :: rev)

def minimumWire (slots : List Position) (pp cap infinity : Nat) : Nat :=
  let first := seed cap infinity slots 0 0 true
  let prev := Nat.repeat (fun xs => advance cap infinity xs []) (pp-2) first
  segment cap prev.reverse 0 0 infinity

def optimal (runs : List Run) (edges : List Edge) (residual pp cap peak wire : Nat) : Bool :=
  let cells := runs.flatMap fun run =>
    let x := run.x
    let y := run.y
    List.replicate run.count (max (x.weight+x.cache) (y.weight+y.cache), max x.scratch y.scratch)
  let slots := cells.zipIdx.map fun ((weight,scratch),i) =>
    (⟨weight, scratch, boundary edges i residual, 0⟩ : Position)
  let infinity := 1 + cells.length * (residual + (edges.map Edge.bytes).sum)
  let lower := minimumWire slots pp (peak-1) infinity
  pp ≥ 2 && pp ≤ cells.length && wire < infinity &&
    minimumWire slots pp (max cap peak) infinity == wire &&
    (peak == 0 || if peak > cap then lower == infinity else lower > wire)

structure Ratio where
  num : Nat
  den : Nat
  deriving BEq

def Ratio.le (a b : Ratio) : Bool := a.num*b.den ≤ b.num*a.den
def Ratio.lt (a b : Ratio) : Bool := a.num*b.den < b.num*a.den

structure Gap where
  lane : Nat
  demand : Nat
  limit : Nat
  cut : Ratio
  deriving BEq

def Gap.ok (g : Gap) : Bool :=
  g.cut.den > 0 && g.limit < g.demand &&
    g.cut.num*g.demand == (g.demand-g.limit)*g.cut.den

theorem gap_excludes (g : Gap) (ok : g.ok = true) : ¬ (g.demand ≤ g.limit) := by
  simp [Gap.ok] at ok
  omega

structure Case where
  devices : Nat
  batch : Nat
  prompt : Nat
  output : Nat
  ttft : Nat
  tpot : Nat
  ptps : Nat
  dtps : Nat
  simultaneous : Bool
  hbm : Nat
  host : Option Nat
  acceptance : Nat
  roundKnown : Bool
  acceptanceKnown : Bool
  draftSizeKnown : Bool
  draftTimeKnown : Bool
  proposals : Nat

def deadline (time tokens tps : Nat) :=
  if tps = 0 then time else min time (tokens*1000000/tps)

def windowCapacity (simultaneous : Bool) (p d : Phase) (dtps : Nat) : Nat :=
  if simultaneous && d.job.ns > 0 then
    p.tokens * (d.tokens*1000000 - d.job.ns*dtps) / (p.job.ns*d.tokens)
  else p.tokens*1000000 / p.job.ns

def inequality (lane demand limit : Nat) : List (Nat × Nat × Nat) :=
  if demand > limit then [(lane,demand,limit)] else []

def lanes (r : Rates) (p : Phase) (base : Nat) : List (Nat × Nat × Nat) :=
  let test := fun (k w rate : Nat) =>
    if rate == 0 then [] else inequality (base+k) w (p.limit*rate/1000000000)
  test 0 p.job.work.mac r.mac ++ test 1 p.job.work.hbm r.hbm ++
  test 2 p.job.work.net r.net ++ test 3 p.job.work.host r.host

structure Row where
  id : Nat
  status : Nat  -- excluded, open, witness
  legal : Bool
  pending : Bool
  hbm : Nat
  host : Nat
  ttft : Nat
  tpot : Ratio
  gaps : List Gap
  edits : List (Nat × Nat)
  settings : List (Nat × Nat)

/-- Missing rates use optimistic time only for exclusion, never as a
service witness. The seven bits correspond to named report obligations. -/
def required (r : Rates) (q : Case) (row : Row) (p d : Phase) (drafts : Nat) : List Bool :=
  let work := p.job.work.plus d.job.work
  [row.host > 0 && q.host.isNone, work.net > 0 && r.net == 0,
   work.host > 0 && r.host == 0, work.rounds > 0 && !q.roundKnown,
   drafts > 0 && !q.acceptanceKnown, drafts > 0 && !q.draftSizeKnown,
   drafts > 0 && !q.draftTimeKnown]

def complete (r : Rates) (q : Case) (row : Row) (p d : Phase) (drafts : Nat)
    (missing : List Bool) (structural : Bool) : Bool :=
  missing == required r q row p d drafts &&
    row.pending == (structural || missing.any id)

theorem witness_services (r : Rates) (q : Case) (row : Row) (p d : Phase) (drafts : Nat)
    (missing : List Bool) (structural : Bool)
    (ok : complete r q row p d drafts missing structural = true)
    (resolved : row.pending = false) : (required r q row p d drafts).any id = false := by
  simp [complete, resolved] at ok
  rw [← ok.1]
  simpa using ok.2.2

def checkRow (r : Rates) (q : Case) (m d : Mesh) (split : Bool)
    (p v : Phase) (row : Row) (drafts commits : Nat) : Bool :=
  let gen := q.output > 1
  let load := p.job.ns*q.ptps*v.tokens + v.job.ns*q.dtps*p.tokens
  let bad := inequality 0 row.hbm q.hbm ++
    inequality 1 row.host (q.host.getD row.host) ++
    inequality 2 p.job.ns p.limit ++ inequality 3 v.job.ns v.limit ++
    (if !split && q.simultaneous && gen then inequality 4 load (p.tokens*v.tokens*1000000) else []) ++
    lanes r p 5 ++ lanes r v 9
  m.ok && d.ok && (if split then m.size + d.size == q.devices else m.size == q.devices && d.size == q.devices) &&
    p.handoff == (if split then max p.endpoint v.endpoint else 0) && v.handoff == 0 &&
    q.proposals > 0 && commits == 1000*q.proposals + drafts*q.acceptance && p.tokens == q.batch*q.prompt*1000 &&
    p.limit == deadline q.ttft p.tokens q.ptps &&
    v.tokens == (if gen then q.batch*commits else 0) &&
    v.limit == (if gen then deadline (q.tpot*commits/1000) v.tokens q.dtps else 0) &&
    row.hbm == max p.hbm v.hbm && row.host == (if split then p.host+v.host else max p.host v.host) &&
    row.ttft == p.job.ns && row.tpot.den > 0 && row.tpot.num*commits == v.job.ns*1000*row.tpot.den &&
    row.gaps.all Gap.ok && (row.gaps.map fun g => (g.lane,g.demand,g.limit)) == bad &&
    row.legal && row.status == (if bad.isEmpty then (if row.pending then 1 else 2) else 0)

def checkDraft (base step drafts accepted rate : Nat) (possible : Bool) : Bool :=
  let good := fun (k : Nat) => 1000*step < (1000+drafts*k)*base
  base > 0 && drafts > 0 && accepted*base ≤ step && step < (accepted+1)*base &&
    good rate && (rate == 0 || !good (rate-1)) && possible == good 1000

def service (q : Case) (split : Bool) (p d : Phase) (x y : Nat) : Bool :=
  x ≤ p.limit && y ≤ d.limit &&
    (split || !q.simultaneous || q.output == 1 ||
       x*q.ptps*d.tokens + y*q.dtps*p.tokens ≤ p.tokens*d.tokens*1000000)

def change (r : Rates) (lane v : Nat) : Rates :=
  match lane with
  | 1 => {r with hbm := v}
  | 2 => {r with net := v}
  | 3 => {r with host := v}
  | _ => {r with round := v}

/-- Adjacent integer witnesses. For bandwidth, an impossible bound uses a
rate high enough for even the full phase to take only one transfer tick. -/
def switchAt (r : Rates) (q : Case) (split : Bool) (p d : Phase)
    (x y : Rates → Nat) (lane : Nat) (target : Option Nat) : Bool :=
  let fits := fun v =>
    let alt := change r lane v
    service q split p d (x alt) (y alt)
  let total := fun (w : Work) =>
    match lane with
    | 1 => w.hbm
    | 2 => w.net
    | 3 => w.host
    | _ => w.rounds
  let amount := total p.job.work + total d.job.work
  amount > 0 && x r == p.job.ns && y r == d.job.ns &&
    match target with
    | none => !(fits (if lane == 4 then 0 else amount*1000000000))
    | some v => fits v && (if lane == 4 then !fits (v+1)
                          else v > 0 && (v == 1 || !fits (v-1)))

def protectedCuts (x y : List Nat) (split : Bool) : Bool := split || x == y

theorem strict_gain (base step drafts rate : Nat)
    (hit : 1000*step < (1000+drafts*rate)*base)
    (prev : rate = 0 ∨ (1000+drafts*(rate-1))*base ≤ 1000*step) (k : Nat) :
    1000*step < (1000+drafts*k)*base ↔ rate ≤ k := by
  constructor
  · intro h
    apply Classical.byContradiction
    intro small
    have hk : k ≤ rate-1 := by omega
    have bound := Nat.mul_le_mul_right base (Nat.add_le_add_left (Nat.mul_le_mul_left drafts hk) 1000)
    omega
  · intro h
    exact Nat.lt_of_lt_of_le hit (Nat.mul_le_mul_right base
      (Nat.add_le_add_left (Nat.mul_le_mul_left drafts h) 1000))

def positive (r : Row) := r.status != 0
def known (r : Row) := r.status == 2

def dominates (x y : Row) : Bool :=
  x.hbm ≤ y.hbm && x.host ≤ y.host && x.ttft ≤ y.ttft && x.tpot.le y.tpot &&
    (x.hbm < y.hbm || x.host < y.host || x.ttft < y.ttft || x.tpot.lt y.tpot)

def frontier (rows : List Row) :=
  let ws := rows.filter known
  ws.filter (fun x => !(ws.any fun y => dominates y x))

theorem frontier_sound (rows : List Row) (x : Row) (h : x ∈ frontier rows) :
    known x = true ∧ ∀ y ∈ rows, known y = true → dominates y x = false := by
  simp [frontier] at h
  exact ⟨h.2.2, h.2.1⟩

/-- A strict Pareto comparison can be composed even when TPOT is stored
    as an unreduced fraction. No floating-point tie break enters the proof. -/
theorem dominates_trans (a b c : Row) (pa : 0 < a.tpot.den) (pb : 0 < b.tpot.den)
    (pc : 0 < c.tpot.den) (ab : dominates a b = true) (bc : dominates b c = true) :
    dominates a c = true := by
  simp only [dominates, Ratio.le, Ratio.lt, Bool.and_eq_true, Bool.or_eq_true,
    decide_eq_true_eq] at ab bc ⊢
  have chain (x y z : Ratio) (px : 0 < x.den) (py : 0 < y.den) (pz : 0 < z.den)
      (xy : x.num*y.den ≤ y.num*x.den) (yz : y.num*z.den ≤ z.num*y.den) :
      x.num*z.den ≤ z.num*x.den ∧
      (x.num*y.den < y.num*x.den ∨ y.num*z.den < z.num*y.den → x.num*z.den < z.num*x.den) := by
    have u := Nat.mul_le_mul_left z.den xy
    have v := Nat.mul_le_mul_left x.den yz
    simp only [Nat.mul_comm, Nat.mul_left_comm, Nat.mul_assoc] at u v
    constructor
    · apply Nat.le_of_mul_le_mul_left _ py
      simp only [Nat.mul_comm, Nat.mul_left_comm, Nat.mul_assoc]
      omega
    · intro lt
      apply Nat.lt_of_mul_lt_mul_left (a := y.den)
      simp only [Nat.mul_comm, Nat.mul_left_comm, Nat.mul_assoc]
      rcases lt with h|h
      · have w := Nat.mul_lt_mul_of_pos_left h pz
        simp only [Nat.mul_comm, Nat.mul_left_comm, Nat.mul_assoc] at w
        omega
      · have w := Nat.mul_lt_mul_of_pos_left h px
        simp only [Nat.mul_comm, Nat.mul_left_comm, Nat.mul_assoc] at w
        omega
  have h := chain a.tpot b.tpot c.tpot pa pb pc ab.1.2 bc.1.2
  omega

def ValidRatios (xs : List Row) := ∀ x ∈ xs, 0 < x.tpot.den

theorem local_cover (xs : List Row) (valid : ValidRatios xs) (x : Row)
    (member : x ∈ xs) (live : known x = true) :
    ∃ z ∈ frontier xs, z = x ∨ dominates z x = true := by
  have advance (ys : List Row) (sub : ∀ a ∈ ys, a ∈ xs) :
      ∃ z ∈ xs, known z = true ∧ (z = x ∨ dominates z x = true) ∧
        ∀ a ∈ ys, known a = true → dominates a z = false := by
    induction ys with
    | nil => exact ⟨x, member, live, Or.inl rfl, by simp⟩
    | cons a ys ih =>
      have ax := sub a (by simp)
      obtain ⟨z,zx,kz,better,best⟩ := ih (fun b h => sub b (List.mem_cons_of_mem _ h))
      by_cases h : known a = true ∧ dominates a z = true
      · refine ⟨a,ax,h.1,Or.inr ?_,?_⟩
        · rcases better with rfl|lt
          · exact h.2
          · exact dominates_trans a z x (valid _ ax) (valid _ zx) (valid _ member) h.2 lt
        · intro b inside kb
          rcases List.mem_cons.mp inside with rfl|tail
          · simp [dominates, Ratio.lt]
          · apply Classical.byContradiction
            intro ne
            have lt := dominates_trans b a z (valid _ (sub b inside)) (valid _ ax)
              (valid _ zx) (by simpa using ne) h.2
            simp [best b tail kb] at lt
      · refine ⟨z,zx,kz,better,?_⟩
        intro b inside kb
        rcases List.mem_cons.mp inside with rfl|tail
        · simpa [kb] using h
        · exact best b tail kb
  obtain ⟨z,hz,kz,lt,best⟩ := advance xs (fun _ h => h)
  exact ⟨z,by simpa [frontier,hz,kz] using best,lt⟩

/-- Parallel workers may return only their own frontier for the Worth
    calculation. Must and conditional candidates are collected separately. -/
theorem frontier_merge (groups : List (List Row)) (valid : ValidRatios groups.flatten)
    (x : Row) : x ∈ frontier groups.flatten ↔ x ∈ frontier (groups.flatMap frontier) := by
  have incl : ∀ z ∈ groups.flatMap frontier, z ∈ groups.flatten := by
    intro z h
    obtain ⟨g,hg,hz⟩ := List.mem_flatMap.mp h
    exact List.mem_flatten.mpr ⟨g,hg,(List.mem_filter.mp (List.mem_filter.mp hz).1).1⟩
  have mem (ys : List Row) : x ∈ frontier ys ↔ x ∈ ys ∧ known x = true ∧
      ∀ y ∈ ys, known y = true → dominates y x = false := by
    simp [frontier]
    exact fun _ => and_comm
  rw [mem,mem]
  constructor
  · rintro ⟨hx,kx,best⟩
    refine ⟨?_,kx,fun y h => best y (incl y h)⟩
    obtain ⟨g,hg,hx⟩ := List.mem_flatten.mp hx
    exact List.mem_flatMap.mpr ⟨g,hg,(mem g).mpr ⟨hx,kx,
      fun y hy => best y (List.mem_flatten.mpr ⟨g,hg,hy⟩)⟩⟩
  · rintro ⟨hx,kx,best⟩
    refine ⟨incl _ hx,kx,?_⟩
    intro y hy ky
    obtain ⟨g,hg,yg⟩ := List.mem_flatten.mp hy
    have vg : ValidRatios g := fun z hz => valid z (List.mem_flatten.mpr ⟨g,hg,hz⟩)
    obtain ⟨z,hz,lt⟩ := local_cover g vg y yg ky
    have take : z ∈ groups.flatMap frontier := List.mem_flatMap.mpr ⟨g,hg,hz⟩
    have h := best z take (frontier_sound _ _ hz).1
    rcases lt with rfl|lt
    · exact h
    · apply Classical.byContradiction
      intro bad
      have contra := dominates_trans z y x (valid _ (incl _ take)) (valid _ hy)
        (valid _ (incl _ hx)) lt (by simpa using bad)
      simp [h] at contra

/-- Mixed-radix digits identify every member of the Cartesian product once. -/
def covered (axes : List (Nat × List Nat)) (rows : List Row) (base : List (Nat × Nat)) : Bool :=
  axes.all (fun (k,vs) => !vs.isEmpty && vs.eraseDups == vs && vs.head? == base.lookup k) &&
  rows.length == axes.foldl (fun n axis => n*axis.2.length) 1 &&
  rows.zipIdx.all fun (x,i) =>
    let digit := axes.foldr (fun (k,vs) (j,ok) =>
      (j/vs.length, ok && x.settings.lookup k == vs[j%vs.length]?)) (i,true)
    digit.2 && x.edits == (x.settings.filter fun p =>
      (base.lookup p.1).any (fun v => v != p.2))

/-- Unexpanded suffixes occupy consecutive, aligned ranges of the radix product. -/
def cardinality (axes : List (Nat × List Nat)) : Nat :=
  axes.foldl (fun n a => n * a.2.length) 1

def coveredBlocks (axes : List (Nat × List Nat)) (rows : List (Row × Nat × Nat))
    (base : List (Nat × Nat)) : Bool :=
  let ends := rows.foldl (fun (acc : Nat × Bool) (x,depth,mult) =>
    let digit := axes.foldr (fun (k,vs) (j,ok) =>
        (j/vs.length, ok && x.settings.lookup k == vs[j%vs.length]?)) (acc.1,true)
    (acc.1+mult,acc.2 && digit.2 && depth ≤ axes.length &&
      mult == cardinality (axes.drop depth) && acc.1%mult == 0 &&
      (mult == 1 || (!x.legal && x.status == 0)) &&
      x.edits == (x.settings.filter fun p => (base.lookup p.1).any (fun v => v != p.2)))) (0,true)
  axes.all (fun (k,vs) => !vs.isEmpty && vs.eraseDups == vs && vs.head? == base.lookup k) &&
  ends.1 == cardinality axes && ends.2

structure Mass where
  kind : Nat
  param : Nat
  bytes : Nat
  reads : Nat
  deriving BEq

structure Basis where
  tensors : List Mass
  dense : Nat
  output : Nat
  routed : Nat
  history : Nat
  batch : Nat
  steps : Nat
  deriving BEq

/-- Group weights by their physical owners. Discarding fractional bytes,
    block scales, padding and workspace gives an optimistic cost. -/
structure TensorFloor where
  rows : Nat
  cols : Nat
  copies : Nat
  bits : Nat
  mandatory : Bool
  occurrences : Nat

def TensorFloor.raw (t : TensorFloor) : Nat :=
  (t.rows*t.cols*t.copies*t.bits / 8) * t.occurrences

def aggregate (kind param : Nat) (ts : List TensorFloor) : Mass :=
  ⟨kind,param,(ts.map TensorFloor.raw).sum,((ts.filter TensorFloor.mandatory).map TensorFloor.raw).sum⟩

theorem drop_padding (t : TensorFloor) (allocated : Nat)
    (contains : t.rows*t.cols*t.copies*t.bits ≤ allocated*8) :
    t.raw ≤ allocated*t.occurrences := by
  apply Nat.mul_le_mul_right
  omega

structure Limits where
  localTP : Nat
  outputTP : Nat
  sharedTP : Nat
  vocabTP : Nat
  smallestOutput : Nat
  skipWeights : Nat
  skipKV : Nat
  skipLookup : Nat
  shardLookup : Nat
  drafts : Nat
  deriving BEq

structure AxisKeys where
  iproj : Nat
  oproj : Nat
  shared : Nat
  vocab : Nat
  offload : Nat
  kv : Nat
  lookup : Nat
  drafts : Nat
  lookupTP : Nat
  quant : Nat
  mega : Nat
  overlap : Nat
  fused : Nat
  concurrent : Nat
  enabled : Nat
  resident : Nat
  host : Nat
  shard : Nat

/-- A prefix can reject every suffix only using fixed choices. In
    particular an unsupported draft by itself says nothing about draft-free runs. -/
def fixedRecipe (axes : List (Nat × List Nat)) (keys : AxisKeys)
    (depth : Nat) : Bool :=
  (axes.lookup keys.quant).isNone || ((axes.take depth).lookup keys.quant).isSome

def rejectedBlock (lanes : List Lane) (needed : List Nat) (p d : Mesh) (keys : AxisKeys)
    (axes : List (Nat × List Nat)) (x : Row) (depth : Nat) : Bool :=
  let chosen := fun k => ((axes.take depth).lookup k).isSome
  let badWidth := [keys.iproj,keys.oproj,keys.shared,keys.vocab,keys.lookupTP].any fun k =>
    chosen k && (x.settings.lookup k).any fun w =>
      w > 0 && (p.tp*p.pcp*p.dp % w != 0 || d.tp*d.pcp*d.dp % w != 0)
  let badLookup := chosen keys.lookup && x.settings.lookup keys.lookup == some keys.shard &&
    min p.dp d.dp == 1
  let noShard := (axes.lookup keys.lookup).isNone ||
    (chosen keys.lookup && x.settings.lookup keys.lookup != some keys.shard)
  let noGroup := noShard && chosen keys.lookupTP && ((x.settings.lookup keys.lookupTP).getD 1 > 1)
  let conflict := chosen keys.mega && chosen keys.overlap &&
    x.settings.lookup keys.mega == some keys.fused &&
    x.settings.lookup keys.overlap == some keys.concurrent
  !x.legal && x.status == 0 && fixedRecipe axes keys depth &&
    (badWidth || badLookup || noGroup || conflict || (!lanes.isEmpty && !allowed lanes needed))

def relax (m : Mesh) (keys : AxisKeys) (axes : List (Nat × List Nat)) (x : Row)
    (depth : Nat) : Limits :=
  let vals := fun k =>
    if ((axes.take depth).lookup k).isSome then (x.settings.lookup k).toList
    else (axes.lookup k).getD []
  let widths := fun k defaultVal =>
    let xs := vals k
    if xs.isEmpty then [defaultVal] else xs.map (fun v => if v == 0 then m.tp else v)
  let largest := fun k d => ((widths k d).max?).getD d
  ⟨largest keys.iproj m.tp,largest keys.oproj m.tp,largest keys.shared 1,
   largest keys.vocab m.tp,((widths keys.oproj m.tp).min?).getD m.tp,
   ((vals keys.offload).contains keys.enabled).toNat,
   ((vals keys.kv).any (fun v => v != keys.resident)).toNat,
   ((vals keys.lookup).contains keys.host).toNat,((vals keys.lookup).contains keys.shard).toNat,
   ((vals keys.drafts).max?).getD 0⟩

structure Minimum where
  weights : Nat
  state : Nat
  reads : Nat
  rounds : Nat
  deriving BEq

/-- A completion can use only the cut widths, placements and proposal
    counts available in the relaxed suffix. -/
structure Refines (l t : Limits) : Prop where
  localTP : 0 < t.localTP ∧ t.localTP ≤ l.localTP
  outputTP : 0 < t.outputTP ∧ t.outputTP ≤ l.outputTP
  sharedTP : 0 < t.sharedTP ∧ t.sharedTP ≤ l.sharedTP
  vocabTP : 0 < t.vocabTP ∧ t.vocabTP ≤ l.vocabTP
  lower : l.smallestOutput ≤ t.smallestOutput
  weights : t.skipWeights = 1 → l.skipWeights = 1
  kv : l.skipKV = 0 → t.skipKV = 0
  lookup : t.skipLookup = 1 → l.skipLookup = 1
  shard : t.shardLookup = 1 → l.shardLookup = 1
  proposals : t.drafts ≤ l.drafts

def splitWidth (m : Mesh) (l : Limits) (k : Nat) : Nat :=
  if k = 1 then m.tp else if k = 2 then l.localTP else if k = 3 then l.outputTP
  else if k = 4 then l.sharedTP else if k = 5 then l.vocabTP else if k = 6 then m.etp else 1

theorem division_floor (small large u v : Nat) (size : small ≤ large)
    (split : 0 < v ∧ v ≤ u) : small/u ≤ large/v := by
  apply (Nat.le_div_iff_mul_le split.1).mpr
  exact Nat.le_trans (Nat.mul_le_mul_left _ split.2)
    (Nat.le_trans (Nat.div_mul_le_self _ _) size)

theorem width_floor (m : Mesh) (l t : Limits) (h : Refines l t) (k n : Nat) :
    n/splitWidth m l k ≤ n/splitWidth m t k := by
  unfold splitWidth
  split
  · exact Nat.le_refl _
  split
  · exact division_floor _ _ _ _ (Nat.le_refl _) h.localTP
  split
  · exact division_floor _ _ _ _ (Nat.le_refl _) h.outputTP
  split
  · exact division_floor _ _ _ _ (Nat.le_refl _) h.sharedTP
  split
  · exact division_floor _ _ _ _ (Nat.le_refl _) h.vocabTP
  exact Nat.le_refl _

def stateFloor (m : Mesh) (batch : Nat) (l : Limits) (x : Mass) : Nat :=
  if x.kind = 7 then batch*(x.bytes/m.tp)
  else if x.kind = 8 ∨ x.kind = 9 then
    let heads := m.tp / Nat.gcd m.tp m.dcp
    if x.kind = 9 ∨ l.skipKV = 0 then batch*(x.bytes/(m.dcp*min x.param heads)) else 0
  else if x.kind = 10 then
    if l.skipLookup = 1 then 0 else x.bytes/(if l.shardLookup = 1 then m.dp else 1)
  else x.bytes

theorem state_floor (m : Mesh) (batch : Nat) (l t : Limits) (h : Refines l t) (x : Mass) :
    stateFloor m batch l x ≤ stateFloor m batch t x := by
  unfold stateFloor
  split
  · exact Nat.le_refl _
  split
  · split
    · split
      · exact Nat.le_refl _
      · have := h.kv
        omega
    · exact Nat.zero_le _
  split
  · split
    · exact Nat.zero_le _
    · have active : t.skipLookup ≠ 1 := by
        have := h.lookup
        omega
      rw [if_neg active]
      by_cases off : t.shardLookup = 1
      · simp [off,h.shard off]
      · simp [off,Nat.div_le_self]
  exact Nat.le_refl _

def addMass (m : Mesh) (batch steps : Nat) (l : Limits) (a : Minimum) (x : Mass) : Minimum :=
  if x.kind ≤ 6 then
    let slots := if x.kind == 6 then up x.param m.ep else 1
    let s := splitWidth m l x.kind
    let weight := if l.skipWeights = 1 then 0 else x.bytes*slots/s
    {a with weights := a.weights+weight, reads := a.reads+(x.reads/s)*steps}
  else {a with state := a.state+stateFloor m batch l x}

def floorMass (m : Mesh) (b : Basis) (l : Limits) : Minimum :=
  let rounds := 2*b.steps*(b.dense*(m.tp-1)+b.output*(l.smallestOutput-1)+
      b.routed*(m.ep-1)+b.history*(m.dcp-1))
  b.tensors.foldl (addMass m (up b.batch m.dp) b.steps l) ⟨0,0,0,rounds⟩

structure Below (a b : Minimum) : Prop where
  weights : a.weights ≤ b.weights
  state : a.state ≤ b.state
  reads : a.reads ≤ b.reads
  rounds : a.rounds ≤ b.rounds

/-- Folding the relaxed costs over all matrix and state groups preserves
    the lower bound in every dimension, including the ordered collectives. -/
theorem suffix_floor (m : Mesh) (b : Basis) (l t : Limits) (h : Refines l t) :
    Below (floorMass m b l) (floorMass m b t) := by
  let sum := fun xs init w => List.foldl (addMass m (up b.batch m.dp) b.steps w) init xs
  have aux (xs : List Mass) (a c : Minimum) (prev : Below a c) :
      Below (sum xs a l) (sum xs c t) := by
    induction xs generalizing a c with
    | nil => exact prev
    | cons x xs ih =>
      apply ih
      unfold addMass
      split
      · refine ⟨Nat.add_le_add prev.weights ?_,prev.state,
          Nat.add_le_add prev.reads (Nat.mul_le_mul_right _ (width_floor m l t h _ _)),prev.rounds⟩
        split
        · exact Nat.zero_le _
        · have active : t.skipWeights ≠ 1 := by
            have := h.weights
            omega
          rw [if_neg active]
          exact width_floor m l t h _ _
      · exact ⟨prev.weights,Nat.add_le_add prev.state (state_floor m _ l t h x),prev.reads,prev.rounds⟩
  apply aux
  refine ⟨Nat.le_refl _,Nat.le_refl _,Nat.le_refl _,Nat.mul_le_mul_left _ ?_⟩
  have := Nat.mul_le_mul_left b.output (Nat.sub_le_sub_right h.lower 1)
  omega

def violates (x : Minimum) (cap rate latency time reason : Nat) : Bool :=
  match reason with
  | 1 => x.weights + x.state > cap
  | 2 => x.reads*1000000000 > time*rate
  | 3 => x.rounds*latency > time
  | _ => false

/-- A necessary bound that fails at the relaxed corner excludes every
    completion whose resources dominate it, even if its deadline is tighter. -/
theorem exclusion_monotone (x y : Minimum) (cap rate latency time actual why : Nat)
    (storage : x.weights+x.state ≤ y.weights+y.state)
    (traffic : x.reads ≤ y.reads) (rounds : x.rounds ≤ y.rounds)
    (deadline_le : actual ≤ time)
    (bad : violates x cap rate latency time why = true) :
    violates y cap rate latency actual why = true := by
  have h := Nat.mul_le_mul_right rate deadline_le
  have h' := Nat.mul_le_mul_right latency rounds
  unfold violates at *
  split at bad <;> simp_all <;> omega

def relaxedTime (q : Case) (dec : Bool) (l : Limits) : Nat :=
  let commits := 1000*q.proposals + l.drafts*q.acceptance
  if dec then deadline (q.tpot*commits/1000) (q.batch*commits) q.dtps
  else deadline q.ttft (q.batch*q.prompt*1000) q.ptps

theorem suffix_exclusion (q : Case) (r : Rates) (m : Mesh) (b : Basis)
    (l t : Limits) (dec : Bool) (why : Nat) (h : Refines l t)
    (bad : violates (floorMass m b l) (m.pp*q.hbm) r.hbm r.round (relaxedTime q dec l) why = true) :
    violates (floorMass m b t) (m.pp*q.hbm) r.hbm r.round (relaxedTime q dec t) why = true := by
  have f := suffix_floor m b l t h
  have commits := Nat.add_le_add_left (Nat.mul_le_mul_right q.acceptance h.proposals)
    (1000*q.proposals)
  refine exclusion_monotone _ _ _ _ _ _ _ _ (Nat.add_le_add f.weights f.state)
    f.reads f.rounds ?_ bad
  cases dec
  · exact Nat.le_refl _
  · have delay := division_floor _ _ 1000 1000 (Nat.mul_le_mul_left q.tpot commits) (by decide)
    simp only [relaxedTime,deadline,if_true]
    split
    · exact delay
    · have throughput := division_floor _ _ q.dtps q.dtps
        (Nat.mul_le_mul_right 1000000 (Nat.mul_le_mul_left q.batch commits)) (by omega)
      omega

def screened (q : Case) (r : Rates) (m : Mesh) (b : Basis) (keys : AxisKeys)
    (axes : List (Nat × List Nat)) (x : Row) (depth reason : Nat)
    (dec : Bool) (cost : Minimum) (time : Nat) (l : Limits) : Bool :=
  let limit := relaxedTime q dec l
  !x.legal && x.status == 0 && fixedRecipe axes keys depth && (!dec || q.output > 1) &&
    l == relax m keys axes x depth && cost == floorMass m b l && time == limit &&
    violates cost (m.pp*q.hbm) r.hbm r.round time reason

def alternatives (rows live : List Row) (choices : List (Nat × List Nat)) : Bool :=
  match rows with
  | [] => false
  | first :: _ =>
    let vals := fun (xs : List Row) (k : Nat) => (xs.filterMap fun x => x.settings.lookup k).eraseDups
    choices.all (fun (k,vs) => vs.eraseDups == vs && vs.length > 1 &&
      vs.length < (vals rows k).length && vs.length == (vals live k).length &&
      vs.all (fun v => (vals live k).contains v)) &&
    first.settings.all (fun (k,_) =>
      let n := (vals live k).length
      (n ≤ 1 || n == (vals rows k).length || (choices.lookup k).isSome))

def subset (x y : List (Nat × Nat)) : Bool := x.all (fun k => y.contains k)

def minimal (live selected : List Row) : Bool :=
  selected.all (fun x => live.any (fun y => x.id == y.id) &&
    selected.all (fun y => x.id == y.id || !subset y.edits x.edits)) &&
  live.all (fun y => selected.any (fun x => subset x.edits y.edits))

def varies (rows : List Row) (p : Nat × Nat) : Bool :=
  rows.any (fun x => !x.settings.contains p)

def forced (rows live : List Row) : List (Nat × Nat) :=
  match live with
  | [] => []
  | x::_ => x.settings.filter (fun p => varies rows p && !varies live p)

def minimums (rows live : List Row) (numeric : List Nat) : List (Nat × Nat) :=
  match live with
  | [] => []
  | _ => numeric.filterMap fun k =>
    let vals := fun (xs : List Row) => xs.filterMap (fun x => x.settings.lookup k)
    match (vals rows).min?, (vals live).min? with
    | some a, some b => if a < b then some (k,b) else none
    | _, _ => none

def worst (g : Gap) (row : Row) : Bool :=
  row.gaps.contains g && row.gaps.all (fun h => h.cut.le g.cut)

def repair (rows : List Row) (recommendation : Option (Nat × Gap)) (common : List Gap) : Bool :=
  let xs := rows.filter (fun x => x.legal)
  if (rows.any positive) || xs.isEmpty then recommendation.isNone && common.isEmpty
  else
    let lanes := (xs.flatMap Row.gaps).map Gap.lane
    let all := lanes.eraseDups.filter (fun k => xs.all (fun x => x.gaps.any (fun g => g.lane == k)))
    (match recommendation with
    | none => false
    | some (i,g) => xs.any (fun x => x.id == i && worst g x) &&
          xs.all (fun x => x.gaps.any (fun h => g.cut.le h.cut))) &&
    all.all (fun k => common.any (fun g => g.lane == k)) &&
    common.all (fun g => all.contains g.lane && xs.any (fun x => x.gaps.contains g) &&
      xs.all (fun x => x.gaps.any (fun h => h.lane == g.lane && g.cut.le h.cut)))

structure Switch where
  cap : Nat
  time : Ratio
  ids : List Nat

def monotone : List Switch → Bool
  | a :: b :: tail => a.cap < b.cap && b.time.lt a.time && monotone (b :: tail)
  | _ => true

def switches (gen : Bool) (rows : List Row) (steps : List Switch) : Bool :=
  let eligible := rows.filter fun x => x.legal && !x.pending && x.gaps.all (fun g => g.lane == 0)
  let time := fun (x : Row) => if gen then x.tpot else ⟨x.ttft,1⟩
  monotone steps &&
    steps.all (fun b => b.time.den > 0 && !b.ids.isEmpty &&
      b.ids == ((eligible.filter fun x => x.hbm == b.cap && time x == b.time).map Row.id)) &&
    eligible.all (fun x => steps.any (fun b => b.cap ≤ x.hbm && b.time.le (time x)))

def domain (gen : Bool) (rows : List Row) (status : Nat) (ws pending excluded : List Nat)
    (numeric : List Nat) (must mins : List (Nat × Nat)) (witnesses : List Row)
    (best : Option (Nat × Gap)) (common : List Gap) (pareto : List Nat)
    (steps : List Switch) : Bool :=
  let live := rows.filter positive
  status == (if rows.any known then 2 else if live.isEmpty then 0 else 1) &&
    ws == (rows.filter known).map Row.id &&
    pending == (rows.filter (fun x => x.status == 1)).map Row.id &&
    excluded == (rows.filter (fun x => x.status == 0)).map Row.id &&
    must == forced rows live && mins == minimums rows live numeric &&
    minimal live witnesses && repair rows best common &&
    pareto == (frontier rows).map Row.id && switches gen rows steps

#print axioms drop_padding
#print axioms division_floor
#print axioms width_floor
#print axioms state_floor
#print axioms suffix_floor
#print axioms suffix_exclusion
#print axioms exclusion_monotone
#print axioms align_cover
#print axioms paddedM_cover
#print axioms chunk_cover
#print axioms supported_issue
#print axioms fit_iff
#print axioms branch_fits
#print axioms dispatch_before_return
#print axioms gap_excludes
#print axioms strict_gain
#print axioms dominates_trans
#print axioms local_cover
#print axioms frontier_merge
#print axioms frontier_sound
#print axioms witness_services

end FeatureDesign
