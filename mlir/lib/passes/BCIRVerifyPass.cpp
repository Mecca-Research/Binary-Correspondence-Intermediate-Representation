//===- BCIRVerifyPass.cpp - the -bcir-verify semantic laws R1-R24 -*- C++ -*-===//
//
// The law-rail twin of bcir/verify/, the oracle's runnable laws.
//
// Part of the modular BCIR MLIR pass library (split out of the former monolithic
// BCIRPasses.cpp). Shared helpers live in BCIRPassSupport.h; registration in
// BCIRPasses.cpp. C++23.
//
//===----------------------------------------------------------------------===//

#include "BCIR/BCIRDialect.h"
#include "BCIR/BCIROps.h"
#include "BCIR/BCIRPasses.h"
#include "BCIRCostModel.h"
#include "BCIRPassSupport.h"

#include "mlir/Conversion/LLVMCommon/ConversionTarget.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <string>

using namespace mlir;

namespace bcir {
namespace {

// FNV-1a over a canonical item sequence, byte-identical to provenance._fnv: each item's
// UTF-8 string is folded in byte by byte, then a 0xFF field separator, and the result is
// masked into signed-i63 range. The uint64 multiply wraps mod 2^64 exactly as the Python
// `& _MASK`. Used to recompute the R13 provenance digest (provenance._digest).
static constexpr uint64_t kFnvOffset = 14695981039346656037ULL;
static constexpr uint64_t kFnvPrime = 1099511628211ULL;

static uint64_t fnvItem(uint64_t h, llvm::StringRef s) {
  for (unsigned char c : s)
    h = (h ^ static_cast<uint64_t>(c)) * kFnvPrime;
  h = (h ^ 0xFFULL) * kFnvPrime; // field separator
  return h;
}
static int64_t fnvMask(uint64_t h) {
  return static_cast<int64_t>(h & 0x7FFFFFFFFFFFFFFFULL);
}
static uint64_t fnvInt(uint64_t h, int64_t v) {
  return fnvItem(h, std::to_string(v));
}

// provenance.hash_theta recomputed from a kbcir.theta op: FNV-1a over the eight 0..100
// pressures (str(int) each, byte-identical to the oracle).
static int64_t hashThetaFromIR(KBCIRThetaOp t) {
  uint64_t h = kFnvOffset;
  for (int64_t v :
       {static_cast<int64_t>(t.getThermal()), static_cast<int64_t>(t.getPower()),
        static_cast<int64_t>(t.getMemPressure()), static_cast<int64_t>(t.getContention()),
        static_cast<int64_t>(t.getNoise()), static_cast<int64_t>(t.getWear()),
        static_cast<int64_t>(t.getUtilization()), static_cast<int64_t>(t.getVoltage())})
    h = fnvInt(h, v);
  return fnvMask(h);
}

// provenance.hash_policy: _fnv(policy.name, tuple(policy.base)). The name is the mode
// spelling (Policy.name == the mode, e.g. "latency"); base is the UNFOLDED base_weights.
static int64_t hashPolicyFromIR(KBCIRPolicyOp pol) {
  uint64_t h = kFnvOffset;
  h = fnvItem(h, stringifyPolicyMode(pol.getMode()));
  if (auto base = pol.getBaseWeights())
    for (int64_t w : *base)
      h = fnvInt(h, w);
  return fnvMask(h);
}

// MemoryHierarchy.default() -- the tier names and, per tier, (latency_cyc, bw_factor,
// lat_factor, capacity) -- the hierarchy a capability without `mem_tier_names` /
// `mem_tier_values` carries (every shipped TargetProfile's). Pinned here because the hash
// must reproduce the oracle's for IR written before the attributes existed.
static constexpr const char *kDefaultMemTierNames[] = {"L1",  "L2",  "L3", "DRAM",
                                                       "HBM", "CXL", "SSD"};
static constexpr int64_t kDefaultMemTierValues[] = {
    4,    16,   16,   0, // L1
    12,   32,   48,   0, // L2
    40,   96,   96,   0, // L3
    200,  256,  256,  0, // DRAM (the x1.0 baseline)
    160,  64,   192,  0, // HBM
    350,  384,  512,  0, // CXL
    5000, 1024, 4096, 0, // SSD
};

// provenance.hash_target: _fnv over the TargetProfile fields, flattened (sorted lane widths
// expand to scalars; scalable is a Python bool -> "True"/"False"), then the memory hierarchy
// (S0-1 / S0-D): each tier as (name, latency_cyc, bw_factor, lat_factor, capacity) in
// declared order, from `mem_tier_names` / `mem_tier_values` when present and from
// MemoryHierarchy.default() when not.
static int64_t hashTargetFromIR(TargetCapabilityOp cap) {
  uint64_t h = kFnvOffset;
  h = fnvItem(h, cap.getTargetName());
  h = fnvItem(h, cap.getTriple());
  h = fnvInt(h, cap.getCacheline());
  h = fnvInt(h, cap.getElemBytes());
  SmallVector<int64_t> widths(cap.getLaneWidths().begin(), cap.getLaneWidths().end());
  std::sort(widths.begin(), widths.end());
  for (int64_t w : widths)
    h = fnvInt(h, w);
  h = fnvInt(h, cap.getWarp());
  h = fnvItem(h, cap.getScalable() ? StringRef("True") : StringRef("False"));
  h = fnvInt(h, cap.getGatherPenalty());
  h = fnvInt(h, cap.getMemUnit());
  h = fnvInt(h, cap.getBaseOverhead());
  h = fnvInt(h, cap.getThermalDensity());
  h = fnvInt(h, cap.getPowerDensity());
  h = fnvInt(h, cap.getPerOpHeat());
  h = fnvInt(h, cap.getAffinityDomains());
  h = fnvInt(h, cap.getMemChannels());
  h = fnvInt(h, cap.getCalGen());
  if (auto names = cap.getMemTierNames()) {
    ArrayRef<int64_t> values =
        cap.getMemTierValues() ? *cap.getMemTierValues() : ArrayRef<int64_t>();
    for (size_t i = 0; i < names->size() && 4 * i + 3 < values.size(); ++i) {
      h = fnvItem(h, cast<StringAttr>((*names)[i]).getValue());
      for (size_t k = 0; k < 4; ++k)
        h = fnvInt(h, values[4 * i + k]);
    }
  } else {
    for (size_t i = 0; i < 7; ++i) {
      h = fnvItem(h, kDefaultMemTierNames[i]);
      for (size_t k = 0; k < 4; ++k)
        h = fnvInt(h, kDefaultMemTierValues[4 * i + k]);
    }
  }
  // PX-3b-2: the measured table after the tiers -- "measured", its generation, then each entry's
  // (op, count, alternative, q8) in the table's order (provenance.hash_target's tail); a
  // capability without one hashes as it always did.
  if (auto gen = cap->getAttrOfType<IntegerAttr>("measured_gen")) {
    auto ops = cap.getMeasuredOps();
    auto alts = cap.getMeasuredAlternatives();
    auto values = cap.getMeasuredValues();
    h = fnvItem(h, "measured");
    h = fnvInt(h, gen.getInt());
    if (ops && alts && values)
      for (size_t i = 0; i < ops->size() && i < alts->size() && 2 * i + 1 < values->size(); ++i) {
        h = fnvItem(h, cast<StringAttr>((*ops)[i]).getValue());
        h = fnvInt(h, (*values)[2 * i]);
        h = fnvItem(h, cast<StringAttr>((*alts)[i]).getValue());
        h = fnvInt(h, (*values)[2 * i + 1]);
      }
  }
  return fnvMask(h);
}

// provenance.hash_module recomputed from the bcir.module IR: the goal-graph name/cacheline/
// align, then each resource (sorted by rid) and each phase's claims in DECLARED order --
// textual order, which is the order the emitter writes them (S0-1 / S0-D: the old sort by
// claim id erased an order that moves the plan) -- every field flattened to a scalar exactly
// as _flatten yields it. Reads/writes are the resolved RIDs (the oracle hashes c.rd / c.wr,
// the integer RIDs).
static int64_t hashModuleFromIR(Operation *modOp) {
  uint64_t h = kFnvOffset;
  StringRef name;
  if (auto a = modOp->getAttrOfType<StringAttr>("sym_name"))
    name = a.getValue();
  auto attrI = [&](StringRef k, int64_t def) -> int64_t {
    if (auto a = modOp->getAttrOfType<IntegerAttr>(k))
      return a.getInt();
    return def;
  };
  h = fnvItem(h, name);
  h = fnvInt(h, attrI("cacheline", 64));
  h = fnvInt(h, attrI("align", 64));

  SmallVector<ResourceOp> resources;
  llvm::DenseMap<StringRef, int64_t> ridOf;
  modOp->walk([&](ResourceOp r) {
    resources.push_back(r);
    ridOf[r.getSymName()] = static_cast<int64_t>(r.getRid());
  });
  std::sort(resources.begin(), resources.end(),
            [](ResourceOp a, ResourceOp b) { return a.getRid() < b.getRid(); });
  for (ResourceOp r : resources) {
    h = fnvInt(h, static_cast<int64_t>(r.getRid()));
    h = fnvInt(h, static_cast<int64_t>(static_cast<int>(r.getDomainKind())));
    for (int64_t d : r.getShape())
      h = fnvInt(h, d);
    h = fnvItem(h, stringifyLayout(r.getLayout()));
    h = fnvInt(h, static_cast<int64_t>(r.getAlign()));
    h = fnvItem(h, r.getAccess() ? stringifyAccess(*r.getAccess()) : StringRef("flat"));
    h = fnvInt(h, static_cast<int64_t>(r.getPriority()));
    h = fnvInt(h, static_cast<int64_t>(r.getMapGen()));
    h = fnvInt(h, static_cast<int64_t>(r.getDataGen()));
  }

  SmallVector<PhaseOp> phases;
  llvm::DenseMap<StringRef, int64_t> phaseIdOf;
  modOp->walk([&](PhaseOp p) {
    phases.push_back(p);
    phaseIdOf[p.getSymName()] = static_cast<int64_t>(p.getId());
  });
  for (PhaseOp ph : phases) {
    h = fnvInt(h, static_cast<int64_t>(ph.getId()));
    SmallVector<int64_t> deps;
    for (Attribute a : ph.getDeps())
      if (auto ref = dyn_cast<FlatSymbolRefAttr>(a))
        deps.push_back(phaseIdOf.lookup(ref.getValue()));
    std::sort(deps.begin(), deps.end());
    for (int64_t d : deps)
      h = fnvInt(h, d);
    SmallVector<ClaimOp> claims; // declared (textual) order, never re-sorted
    modOp->walk([&](ClaimOp c) {
      if (c.getPhase() == ph.getSymName())
        claims.push_back(c);
    });
    for (ClaimOp c : claims) {
      h = fnvInt(h, static_cast<int64_t>(c.getClaimId()));
      h = fnvInt(h, static_cast<int64_t>(c.getOpcode()));
      h = fnvInt(h, static_cast<int64_t>(static_cast<int>(c.getLane())));
      h = fnvInt(h, static_cast<int64_t>(static_cast<int>(c.getStrideClass())));
      h = fnvInt(h, static_cast<int64_t>(c.getCount()));
      h = fnvInt(h, static_cast<int64_t>(c.getStrideK()));
      for (Attribute a : c.getReads())
        if (auto ref = dyn_cast<FlatSymbolRefAttr>(a))
          h = fnvInt(h, ridOf.lookup(ref.getValue()));
      for (Attribute a : c.getWrites())
        if (auto ref = dyn_cast<FlatSymbolRefAttr>(a))
          h = fnvInt(h, ridOf.lookup(ref.getValue()));
      h = fnvItem(h, stringifyHazardMode(c.getHazard()));
      h = fnvInt(h, static_cast<int64_t>(static_cast<int>(c.getDomain())));
      h = fnvItem(h, stringifyVerify(c.getVerify()));
      h = fnvItem(h, stringifyBounds(c.getBounds()));
      h = fnvItem(h, c.getOp());
      h = fnvInt(h, static_cast<int64_t>(c.getOffset()));
      h = fnvItem(h, c.getCostClass() ? stringifyCostClass(*c.getCostClass())
                                      : StringRef("bandwidth"));
    }
  }
  return fnvMask(h);
}

struct VerifyPass : public PassWrapper<VerifyPass, OperationPass<>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VerifyPass)

  StringRef getArgument() const final { return "bcir-verify"; }
  StringRef getDescription() const final {
    return "Verify the BCIR semantic laws R1-R24: registry, domain, phase DAG, "
           "hazard, lane, bounds, cost, plan, provenance, generation, lowering, "
           "policy provenance, CIM/PIM dispatch, DVFS clock, allocator placement, "
           "accuracy contract, compositional call graph, synchronous timing, "
           "clock-domain crossing, pointer lifetime, gem shape/dtype seams.";
  }

  void runOnOperation() override {
    // S0-5 (module scope): every walk of the laws below is anchored at ONE scope -- a
    // `bcir.module`, the symbol table the laws quantify over -- never at whatever root the
    // pass was handed. A file carrying several modules (the widened corpus) verifies each
    // in its own registry; operations outside any module form the one outer scope, so a
    // module-free file verifies exactly as before. See BCIRPassSupport.h.
    bool ok = true;
    forEachScope(getOperation(), [&](Operation *scope) { ok &= verifyScope(scope); });
    if (!ok)
      signalPassFailure();
  }

  // R1-R25 over one scope: `root` is the scope, and `walkScope` never leaves it.
  bool verifyScope(Operation *root) {
    bool ok = true;

    // R1: registry uniqueness -- every RID unique.
    llvm::DenseMap<uint32_t, ResourceOp> rids;
    llvm::DenseMap<StringRef, ResourceOp> resourceByName;
    walkScope(root, [&](ResourceOp r) {
      resourceByName[r.getSymName()] = r;
      uint32_t rid = r.getRid();
      if (rids.count(rid)) {
        r.emitError("R1: duplicate RID ") << rid;
        ok = false;
      } else {
        rids[rid] = r;
      }
    });

    // R2: registry resolution -- claim reads/writes resolve to declared resources.
    auto checkRefs = [&](ClaimOp c, ArrayAttr refs, StringRef which) {
      for (Attribute a : refs) {
        auto ref = dyn_cast<FlatSymbolRefAttr>(a);
        if (ref && !resourceByName.count(ref.getValue())) {
          c.emitError("R2: claim ")
              << c.getSymName() << " " << which << " undeclared resource @" << ref.getValue();
          ok = false;
        }
      }
    };
    walkScope(root, [&](ClaimOp c) {
      checkRefs(c, c.getReads(), "reads");
      checkRefs(c, c.getWrites(), "writes");
    });

    // R3: domain legality -- claim domain contracts correspond to registry
    // placement; MMIO writes need an ordered hazard; HAM is illegal on MMIO.
    walkScope(root, [&](ResourceOp r) {
      if (r.getAccess() && *r.getAccess() == Access::HAM && r.getDomainKind() == Domain::MMIO) {
        r.emitError("R3: resource ")
            << r.getSymName() << " HAM access is illegal in the MMIO domain";
        ok = false;
      }
    });
    // A device-ISOLATED domain: an MMIO register is a distinct address space the host
    // cannot transparently substitute for a memory tier (RAM/HBM/VRAM/CXL/NVM are
    // mutually addressable tiers a compute claim may legitimately stage across -- a
    // matmul reading RAM tiles and accumulating in HBM, the HAM fabric reading NVM into
    // VRAM). A claim that declares a host domain but TOUCHES an MMIO resource is the
    // data-redirection / MMIO-as-RAM gap: an isolated resource silently treated as the
    // wrong address space. Such a touch must MATCH the claim's declared domain.
    // S0-6 (one rule, both rails: model.ISOLATED_DOMAINS / verify R3 / isIsolatedDomain):
    // only the RESOURCE side of the pair is held to it. A claim that declares an isolated
    // domain may carry host operands -- the RAM value an MMIO write stores, the index a
    // register read uses, the shape of every cfront MMIO access (38 of 38 in the corpus).
    walkScope(root, [&](ClaimOp c) {
      bool anyResolved = false, domainBacked = false;
      // Tighten the FIRST-MATCH weakness: the old check set domainBacked on the FIRST
      // same-domain resource and accepted the claim even when OTHER touched resources
      // were cross-domain. We keep that "at least one backs it" check (host domains may
      // legitimately mix) BUT additionally require every touched ISOLATED-domain resource
      // to match the claim's declared domain -- so a claim cannot reach a device register
      // (MMIO) while declaring itself RAM/HBM, the redirection gap.
      auto touch = [&](ArrayAttr refs, StringRef which) {
        for (Attribute a : refs) {
          auto ref = dyn_cast<FlatSymbolRefAttr>(a);
          if (!ref)
            continue;
          auto it = resourceByName.find(ref.getValue());
          if (it == resourceByName.end())
            continue;
          anyResolved = true;
          Domain rd = it->second.getDomainKind();
          if (rd == c.getDomain())
            domainBacked = true;
          else if (isIsolatedDomain(rd)) {
            const char *which_isolated = "the resource is in a device-isolated domain";
            c.emitError("R3: claim ")
                << c.getSymName() << " " << which << " @" << ref.getValue() << " (domain "
                << stringifyDomain(rd) << ") does not match the claim domain "
                << stringifyDomain(c.getDomain()) << " -- " << which_isolated
                << ", so an isolated resource may not be reached as another address space";
            ok = false;
          }
        }
      };
      touch(c.getReads(), "reads");
      touch(c.getWrites(), "writes");
      if (anyResolved && !domainBacked) {
        c.emitError("R3: claim ") << c.getSymName()
                                  << " declares a domain not backed by any touched resource";
        ok = false;
      }
      for (Attribute a : c.getWrites()) {
        auto ref = dyn_cast<FlatSymbolRefAttr>(a);
        if (!ref)
          continue;
        auto it = resourceByName.find(ref.getValue());
        if (it != resourceByName.end() && it->second.getDomainKind() == Domain::MMIO &&
            !hazardOrdered(c.getHazard())) {
          c.emitError("R3: claim ") << c.getSymName() << " MMIO write to @" << ref.getValue()
                                    << " requires an atomic/barriered hazard";
          ok = false;
        }
      }
    });
    walkScope(root, [&](LoadOp l) {
      auto it = resourceByName.find(l.getSrc());
      if (it != resourceByName.end() && it->second.getDomainKind() != l.getDomain()) {
        l.emitError("R3: load domain contract does not match the resource domain of @")
            << l.getSrc();
        ok = false;
      }
    });
    walkScope(root, [&](StoreOp s) {
      auto it = resourceByName.find(s.getDst());
      if (it != resourceByName.end() && it->second.getDomainKind() != s.getDomain()) {
        s.emitError("R3: store domain contract does not match the resource domain of @")
            << s.getDst();
        ok = false;
      }
    });

    // R4: phase DAG legality -- dependencies form an acyclic graph.
    llvm::DenseMap<StringRef, SmallVector<StringRef, 2>> deps;
    llvm::DenseMap<StringRef, PhaseOp> phaseOps;
    SmallVector<StringRef> phases;
    walkScope(root, [&](PhaseOp p) {
      phases.push_back(p.getSymName());
      phaseOps[p.getSymName()] = p;
      for (Attribute a : p.getDeps())
        if (auto ref = dyn_cast<FlatSymbolRefAttr>(a))
          deps[p.getSymName()].push_back(ref.getValue());
    });
    // R4 (phase identity, S0-6 / row 9): a phase id names ONE phase and every dependency
    // names a declared phase. The passes key their per-phase state by id, so a duplicate id
    // merged two phases, and every order derivation skipped a dangling dep -- the canonical
    // order was computed over a DAG the module never declared. Mirrors verify R4.
    {
      llvm::DenseMap<int32_t, PhaseOp> byId;
      walkScope(root, [&](PhaseOp p) {
        auto [it, inserted] = byId.try_emplace(p.getId(), p);
        if (!inserted) {
          p.emitError("R4: phase @") << p.getSymName() << " duplicates phase id " << p.getId()
                                     << " of @" << it->second.getSymName();
          ok = false;
        }
        for (Attribute a : p.getDeps())
          if (auto ref = dyn_cast<FlatSymbolRefAttr>(a))
            if (!phaseOps.count(ref.getValue())) {
              p.emitError("R4: phase @")
                  << p.getSymName() << " depends on undeclared phase @" << ref.getValue();
              ok = false;
            }
      });
    }
    // 0 = unvisited, 1 = on stack, 2 = done.
    llvm::DenseMap<StringRef, int> color;
    std::function<bool(StringRef)> hasCycle = [&](StringRef n) -> bool {
      color[n] = 1;
      for (StringRef d : deps.lookup(n)) {
        int c = color.lookup(d);
        if (c == 1)
          return true;
        if (c == 0 && hasCycle(d))
          return true;
      }
      color[n] = 2;
      return false;
    };
    for (StringRef p : phases) {
      if (color.lookup(p) == 0 && hasCycle(p)) {
        phaseOps[p].emitError("R4: phase dependency cycle through @") << p;
        ok = false;
        break;
      }
    }

    // R5: hazard legality -- atomic semantics carry an ordered hazard contract,
    // and same-phase conflicts through the decoupled GGG tail are ordered.
    llvm::DenseMap<StringRef, SmallVector<ClaimOp, 4>> claimsByPhase;
    llvm::DenseMap<StringRef, ClaimOp> claimByName;
    walkScope(root, [&](ClaimOp c) {
      claimByName[c.getSymName()] = c;
      claimsByPhase[c.getPhase()].push_back(c);
      StringRef op = c.getOp();
      bool atomicSemantics =
          c.getLane() == Lane::A || op.starts_with("atomic") || op.contains("cmpxchg");
      if (atomicSemantics && !hazardOrdered(c.getHazard())) {
        c.emitError("R5: claim ") << c.getSymName()
                                  << " atomic semantics require an atomic/barriered hazard";
        ok = false;
      }
      // §5.14 Phase 2 (indirect-call effect): a dispatch claim's DECLARED callee signature,
      // when carried, must be well-formed "ret(params)" -- a malformed record would poison the
      // R18/commutation consumers silently. Vacuous when absent (the opaque-edge default).
      if (auto sig = c.getCalleeSig()) {
        if (!sig->contains("(")) {
          c.emitError("R18: claim ") << c.getSymName() << " malformed indirect-callee signature '"
                                     << *sig << "' (expected 'ret(params)')";
          ok = false;
        }
      }
      // §5.14 Phase 2: a VOLATILE access (MMIO) must carry an ordered hazard -- volatility is
      // an ordering/legality signal, never cosmetic. Mirrors verify.verify() R5 on the oracle;
      // vacuous unless a claim opts into `is_volatile` (non-disturbance).
      if (c.getIsVolatile() && !hazardOrdered(c.getHazard())) {
        c.emitError("R5: claim ") << c.getSymName()
                                  << " volatile access requires an atomic/barriered hazard";
        ok = false;
      }
    });
    for (auto &entry : claimsByPhase) {
      auto &group = entry.second;
      for (size_t i = 0; i < group.size(); ++i) {
        for (size_t j = i + 1; j < group.size(); ++j) {
          ClaimOp a = group[i], b = group[j];
          if (!(claimSparse(a) || claimSparse(b)) || !claimsConflict(a, b))
            continue;
          for (ClaimOp c : {a, b}) {
            if (!hazardOrdered(c.getHazard())) {
              c.emitError("R5: claim ")
                  << c.getSymName() << " conflicts across the decoupled GGG tail in phase @"
                  << entry.first << " without an atomic/barriered hazard";
              ok = false;
            }
          }
        }
      }
    }

    // R3/EV (driver roadmap Part VII A1+B1): EVENT PHASES -- first-class asynchronous
    // entry. EV1: an event phase (non-empty `event` source) declares no phase deps --
    // its trigger is the event, never program order. EV2: every named source is ARMED
    // by an explicit irq.unmask:<src> claim in a program phase (enablement is a claim
    // over the controller resource, never implicit). EV3 (the interrupt-context
    // ordering seam): a resource WRITTEN by an event phase may be touched by program
    // claims only inside a masked window (irq.mask:<src> .. irq.unmask:<src>; program
    // phases walked in id order, claims in textual order -- the same first-slice bound
    // as the oracle) or by a Lane::A atomic claim. Mirrors kbcir/events.py
    // check_event_phases; vacuous when no phase carries an event source.
    {
      constexpr StringLiteral kMask("irq.mask:"), kUnmask("irq.unmask:");
      SmallVector<PhaseOp> eventPhases, programPhases;
      for (StringRef name : phases) {
        PhaseOp p = phaseOps[name];
        if (!p.getEvent().empty())
          eventPhases.push_back(p);
        else
          programPhases.push_back(p);
      }
      if (!eventPhases.empty()) {
        for (PhaseOp p : eventPhases) {
          if (!p.getDeps().empty()) {
            p.emitError("R3: EV1: event phase @")
                << p.getSymName() << " (source '" << p.getEvent()
                << "') declares phase deps -- asynchronous entry has no program-order "
                   "predecessor (hazards + masking order it)";
            ok = false;
          }
        }
        llvm::sort(programPhases, [](PhaseOp a, PhaseOp b) { return a.getId() < b.getId(); });
        std::set<std::string> armed;
        for (PhaseOp p : programPhases)
          for (ClaimOp c : claimsByPhase.lookup(p.getSymName()))
            if (c.getOp().starts_with(kUnmask))
              armed.insert(c.getOp().drop_front(kUnmask.size()).str());
        std::set<std::string> seenSources;
        for (PhaseOp p : eventPhases) {
          std::string src = p.getEvent().str();
          if (seenSources.insert(src).second && !armed.count(src)) {
            p.emitError("R3: EV2: event source '")
                << src << "' is never armed -- enablement must be an explicit " << kUnmask << src
                << " claim in the program flow, never implicit";
            ok = false;
          }
        }
        std::map<std::string, std::set<std::string>> handlerWrites;
        for (PhaseOp p : eventPhases)
          for (ClaimOp c : claimsByPhase.lookup(p.getSymName()))
            for (Attribute a : c.getWrites())
              if (auto ref = dyn_cast<FlatSymbolRefAttr>(a))
                handlerWrites[ref.getValue().str()].insert(p.getEvent().str());
        std::set<std::string> masked;
        for (PhaseOp p : programPhases) {
          for (ClaimOp c : claimsByPhase.lookup(p.getSymName())) {
            StringRef opName = c.getOp();
            if (opName.starts_with(kMask)) {
              masked.insert(opName.drop_front(kMask.size()).str());
              continue;
            }
            if (opName.starts_with(kUnmask)) {
              masked.erase(opName.drop_front(kUnmask.size()).str());
              continue;
            }
            if (c.getLane() == Lane::A) // single-claim atomicity: the other legal shape
              continue;
            auto touch = [&](ArrayAttr refs) {
              for (Attribute a : refs) {
                auto ref = dyn_cast<FlatSymbolRefAttr>(a);
                if (!ref)
                  continue;
                auto it = handlerWrites.find(ref.getValue().str());
                if (it == handlerWrites.end())
                  continue;
                for (const std::string &src : it->second) {
                  if (!masked.count(src)) {
                    c.emitError("R3: EV3: claim ")
                        << c.getSymName() << " touches @" << ref.getValue() << ", which the '"
                        << src
                        << "' handler writes, outside a masked window -- mask the "
                           "source around it or make the touch a Lane.A atomic (the "
                           "interrupted flow must order against the handler)";
                    ok = false;
                  }
                }
              }
            };
            touch(c.getReads());
            touch(c.getWrites());
          }
        }
      }
    }

    // R6: lane legality -- lane matches the declared access pattern.
    walkScope(root, [&](ClaimOp c) {
      if (!laneLegalForStride(c.getLane(), c.getStrideClass())) {
        c.emitError("R6: claim ") << c.getSymName() << " lane illegal for its stride class";
        ok = false;
      }
    });

    // R7: bounds legality -- strict bounds discharge statically for affine
    // patterns; data-dependent patterns need a runtime verify contract.
    auto resourceCount = [&](ResourceOp r) -> std::optional<int64_t> {
      ArrayRef<int64_t> shape = r.getShape();
      if (shape.empty())
        return 0; // unknown extent: not statically checkable
      int64_t n = 1;
      for (int64_t d : shape) {
        if (!checkedMulNonnegative(n, d, n)) {
          r.emitError("R7: resource shape element count exceeds signed 64-bit range");
          ok = false;
          return std::nullopt;
        }
      }
      return n;
    };
    walkScope(root, [&](ClaimOp c) {
      // §5.12 item 4, dual-railed (previously oracle-only) + the §5.14 Phase 2 extent-provenance
      // signal: a masked (runtime-bounds-checked) access must DECLARE the bounds verify contract
      // -- a promotion the backend would emit without a guard is a silent loss of the check. The
      // provenance (WHY the access is checked) is surfaced in the diagnostic when carried.
      if (c.getBounds() == Bounds::Masked && c.getVerify() != Verify::Bounds) {
        auto err = c.emitError("R7: claim ");
        err << c.getSymName()
            << " masked (runtime-bounds-checked) access must carry a 'bounds' verify contract";
        if (auto bp = c.getBoundsProvenance())
          err << " (extent provenance: " << *bp << ")";
        ok = false;
      }
      if (c.getBounds() != Bounds::Strict)
        return;
      StrideClass sc = c.getStrideClass();
      bool dataDependent = sc == StrideClass::Cacheline || sc == StrideClass::Random;
      if (dataDependent) {
        if (c.getVerify() == Verify::None) {
          c.emitError("R7: claim ") << c.getSymName()
                                    << " data-dependent access with strict bounds requires a "
                                       "runtime verify contract";
          ok = false;
        }
        return;
      }
      // Affine: the stride applies to the streamed read source; writes land
      // unit-stride (a conservative under-approximation, never a false
      // positive). A reduction (op "reduce.*") accumulates count reads into a
      // single location, so its write extent is one element, not count (mirrors
      // bcir/verify R7).
      int64_t count = static_cast<int64_t>(c.getCount());
      int64_t offset = static_cast<int64_t>(c.getOffset());
      int64_t k = std::max<int64_t>(1, c.getStrideK());
      int64_t readExtent = 0;
      int64_t writeExtent = 0;
      bool isReduction = c.getOp().starts_with("reduce.");
      int64_t lastOffset;
      if (offset < 0 || count < 0 ||
          (count > 0 && (!checkedMulNonnegative(count - 1, k, lastOffset) ||
                         !checkedAddNonnegative(offset, lastOffset, readExtent) ||
                         !checkedAddNonnegative(readExtent, 1, readExtent))) ||
          !checkedAddNonnegative(offset, isReduction ? 1 : count, writeExtent)) {
        c.emitError("R7: affine access extent exceeds signed 64-bit range");
        ok = false;
        return;
      }
      auto checkExtent = [&](ArrayAttr refs, int64_t extent, StringRef kind) {
        for (Attribute a : refs) {
          auto ref = dyn_cast<FlatSymbolRefAttr>(a);
          if (!ref)
            continue;
          auto it = resourceByName.find(ref.getValue());
          if (it == resourceByName.end())
            continue;
          std::optional<int64_t> n = resourceCount(it->second);
          if (n && *n > 0 && extent > *n) {
            c.emitError("R7: claim ")
                << c.getSymName() << " " << kind << " of @" << ref.getValue()
                << " overruns the resource (extent " << extent << " > " << *n << ")";
            ok = false;
          }
        }
      };
      checkExtent(c.getReads(), readExtent, "read");
      checkExtent(c.getWrites(), writeExtent, "write");
    });

    // R8/R9: K_BCIR plan laws -- every candidate carries a declared cost path
    // (R8); the selection is drawn from its candidate set and realizes the
    // claim it plans (R9).
    llvm::DenseMap<StringRef, KBCIRPathOp> pathByName;
    llvm::DenseMap<StringRef, KBCIRPlanOp> planByName;
    llvm::DenseMap<StringRef, KBCIRBudgetOp> budgetByName;
    walkScope(root, [&](KBCIRPathOp p) {
      pathByName[p.getSymName()] = p;
      int64_t values[12];
      costToArray(p.getCost(), values);
      for (int64_t value : values) {
        if (value < 0) {
          p.emitError("R8: path cost dimensions must be non-negative");
          ok = false;
          break;
        }
      }
    });
    walkScope(root, [&](KBCIRPlanOp p) { planByName[p.getSymName()] = p; });
    walkScope(root, [&](KBCIRPolicyOp p) {
      auto validateWeights = [&](ArrayRef<int64_t> weights, StringRef which) {
        if (weights.size() != 12 ||
            std::any_of(weights.begin(), weights.end(), [](int64_t value) { return value < 0; })) {
          p.emitError("R8: ") << which << " must contain exactly 12 non-negative weights";
          ok = false;
        }
      };
      validateWeights(p.getWeights(), "policy weights");
      if (auto base = p.getBaseWeights())
        validateWeights(*base, "policy base_weights");
    });
    static const llvm::DenseSet<StringRef> kCostDims = {
        "compute", "memory",      "fabric",   "sync",     "compile",    "thermal",
        "power",   "reliability", "security", "accuracy", "contention", "verification"};
    walkScope(root, [&](KBCIRBudgetOp b) {
      budgetByName[b.getSymName()] = b;
      if (b.getDims().size() != static_cast<size_t>(b.getCaps().size())) {
        b.emitError("R8: budget ") << b.getSymName() << " dims/caps arity mismatch";
        ok = false;
      }
      for (int64_t cap : b.getCaps()) {
        if (cap < 0) {
          b.emitError("R8: budget caps must be non-negative");
          ok = false;
          break;
        }
      }
      for (Attribute a : b.getDims()) {
        auto name = dyn_cast<StringAttr>(a);
        if (!name || !kCostDims.count(name.getValue())) {
          b.emitError("R8: budget ") << b.getSymName() << " names an unknown cost dimension";
          ok = false;
        }
      }
    });
    walkScope(root, [&](KBCIRSelectOp s) {
      if (s.getFrom().empty()) {
        s.emitError("R8: empty candidate set for claim @") << s.getClaim();
        ok = false;
      }
      bool selectedInFrom = false;
      for (Attribute a : s.getFrom()) {
        auto ref = dyn_cast<FlatSymbolRefAttr>(a);
        if (!ref)
          continue;
        if (ref.getValue() == s.getSelected())
          selectedInFrom = true;
        if (!pathByName.count(ref.getValue())) {
          s.emitError("R8: candidate path @")
              << ref.getValue() << " does not resolve to a declared cost path";
          ok = false;
        }
      }
      if (!selectedInFrom) {
        s.emitError("R9: selected path @") << s.getSelected() << " is not among the candidate set";
        ok = false;
      }
      if (auto p = pathByName.lookup(s.getSelected())) {
        if (p.getClaim() != s.getClaim()) {
          s.emitError("R9: selected path @") << s.getSelected() << " realizes claim @"
                                             << p.getClaim() << ", not @" << s.getClaim();
          ok = false;
        }
      }
      if (static_cast<int64_t>(s.getScore()) < 0) {
        s.emitError("R9: negative plan score");
        ok = false;
      }
      // Constrained rail (RCSP): a selection under a budget must pick a path
      // whose cost satisfies every cap -- R(pi) <= B (LangRef Sec. 2).
      if (auto bref = s.getBudgetAttr()) {
        auto b = budgetByName.lookup(bref.getValue());
        if (!b) {
          s.emitError("R8: budget @") << bref.getValue() << " does not resolve";
          ok = false;
        } else if (auto p = pathByName.lookup(s.getSelected())) {
          ArrayAttr dims = b.getDims();
          ArrayRef<int64_t> caps = b.getCaps();
          for (size_t i = 0; i < dims.size() && i < caps.size(); ++i) {
            auto name = dyn_cast<StringAttr>(dims[i]);
            if (!name)
              continue;
            auto v = costDim(p.getCost(), name.getValue());
            if (v && *v > caps[i]) {
              s.emitError("R9: selected path @")
                  << s.getSelected() << " violates budget @" << bref.getValue() << " ("
                  << name.getValue() << " " << *v << " > " << caps[i] << ")";
              ok = false;
            }
          }
        }
      }
    });

    // R9: the (max,+) scheduled price is consistent with its serial bound --
    // makespan + overlap_gain == serial -- and references a declared plan.
    walkScope(root, [&](KBCIRScheduledPriceOp sp) {
      if (!planByName.count(sp.getPlan())) {
        sp.emitError("R9: scheduled price references unknown plan @") << sp.getPlan();
        ok = false;
      }
      int64_t makespan = static_cast<int64_t>(sp.getMakespan());
      int64_t serial = static_cast<int64_t>(sp.getSerial());
      int64_t gain = static_cast<int64_t>(sp.getOverlapGain());
      int64_t reconstructed;
      if (makespan < 0 || gain < 0 || !checkedAddNonnegative(makespan, gain, reconstructed) ||
          reconstructed != serial) {
        sp.emitError("R9: inconsistent scheduled price (makespan ")
            << makespan << " + overlap_gain " << gain << " != serial " << serial << ")";
        ok = false;
      }
    });

    // R9: the finite-temperature soft select is consistent with its tropical
    // twin -- the Gibbs free energy never exceeds the hard minimum (softmin <=
    // min), and at temperature 0 it recovers it exactly.
    walkScope(root, [&](KBCIRSoftSelectOp ss) {
      int64_t T = static_cast<int64_t>(ss.getTemperatureMilli());
      int64_t F = static_cast<int64_t>(ss.getFreeEnergy());
      int64_t score = static_cast<int64_t>(ss.getScore());
      if (T < 0) {
        ss.emitError("R9: soft_select temperature must be >= 0");
        ok = false;
      }
      if (F > score) {
        ss.emitError("R9: soft_select free_energy ") << F << " exceeds the hard minimum " << score;
        ok = false;
      }
      if (T == 0 && F != score) {
        ss.emitError("R9: at temperature 0 soft_select free_energy ")
            << F << " must equal the tropical score " << score;
        ok = false;
      }
    });

    // R9: the equality-saturation building-blocks engine never raises the
    // selected cost -- a rewrite is legal only if optimized_cost <= original_cost
    // (the bound on the "abundance of unliked pairs"; LangRef Sec. 11).
    walkScope(root, [&](EGraphExtractOp eg) {
      int64_t orig = static_cast<int64_t>(eg.getOriginalCost());
      int64_t opt = static_cast<int64_t>(eg.getOptimizedCost());
      if (orig < 0 || opt < 0 || static_cast<int64_t>(eg.getIterations()) < 0) {
        eg.emitError("R9: egraph.extract costs/iterations out of range");
        ok = false;
      }
      if (opt > orig) {
        eg.emitError("R9: egraph rewrite raised the cost (optimized ")
            << opt << " > original " << orig << ")";
        ok = false;
      }
    });

    // R8: an L1 calibration table is well-formed -- the streaming baseline is
    // the Q8 unit by definition, ratios floor at it, the table is
    // generation-tagged, and its target resolves.
    llvm::DenseMap<StringRef, TargetCapabilityOp> capabilityByName;
    walkScope(root, [&](TargetCapabilityOp t) { capabilityByName[t.getSymName()] = t; });
    walkScope(root, [&](KBCIRCalibrationOp cal) {
      if (!capabilityByName.count(cal.getTarget())) {
        cal.emitError("R8: calibration target @") << cal.getTarget() << " does not resolve";
        ok = false;
      }
      if (static_cast<int64_t>(cal.getStreamQ8()) != 256) {
        cal.emitError("R8: calibration stream_q8 must be 256 (the Q8 baseline)");
        ok = false;
      }
      if (static_cast<int64_t>(cal.getCalGen()) < 1 ||
          static_cast<int64_t>(cal.getStridedQ8()) < 256 ||
          static_cast<int64_t>(cal.getRandomQ8()) < 256 ||
          static_cast<int64_t>(cal.getComputeQ8()) < 256) {
        cal.emitError("R8: calibration cal_gen/ratios out of range");
        ok = false;
      }
      // Conformal guarantee (Bayesian table): a claimed coverage must be a real
      // probability and the certified +/- delta non-negative. coverage 0 = a
      // plain point table (no guarantee), which is always well-formed.
      int64_t cov = static_cast<int64_t>(cal.getCoverageMilli());
      if (cov != 0 && !(cov > 0 && cov < 1000)) {
        cal.emitError("R8: conformal coverage ") << cov << "/1000 out of range (0,1000)";
        ok = false;
      }
      if (static_cast<int64_t>(cal.getRandomDeltaQ8()) < 0) {
        cal.emitError("R8: conformal delta must be >= 0");
        ok = false;
      }
    });

    // R9 (the emitted plan; S0-3 / #761 review): -bcir-plan annotates each claim with
    // kbcir.plan_width + kbcir.plan_cost and the module with kbcir.plan_score, and the
    // checkpointed pipelines verify the module AFTER planning -- so the checkpoint has to read
    // the plan, or a corrupt annotation verifies exactly as a sound one does (the trailing
    // verifier repeated the entry checks over unchanged inputs). The oracle's verify_plan R9,
    // in C++: every claim of a planned module is realized (both annotations, together); each
    // realized width is one this target admits for the claim (the planner's own offer --
    // fusedColumns / candidatesFor); each realized cost re-derives from the scope -- the
    // candidate coupled by the context factor of the realized predecessor, scalarized under
    // the policy weights, BCIRPlanPass's edge exactly; and the score is the sum of the
    // realized costs. Consistency, not optimality: another candidate of the same offer,
    // consistently priced, is a different legal plan, as it is on the oracle.
    {
      auto planScore = root->getAttrOfType<IntegerAttr>("kbcir.plan_score");
      bool annotated = static_cast<bool>(planScore);
      walkScope(root, [&](ClaimOp c) {
        if (c->getAttr("kbcir.plan_width") || c->getAttr("kbcir.plan_cost"))
          annotated = true;
      });
      if (annotated) {
        cm::PlanAnalysis pa(root);
        const bool weighted =
            pa.weights.size() == 12 && llvm::all_of(pa.weights, [](int64_t w) { return w >= 0; });
        auto joined = [](ArrayRef<int64_t> values) {
          std::string out;
          for (int64_t v : values)
            out += (out.empty() ? "" : ", ") + std::to_string(v);
          return out;
        };
        if (!pa.hasCap) {
          root->emitError(
              "R9: plan annotations without a target.capability and claims to re-derive them from");
          ok = false;
        } else if (!weighted) {
          root->emitError("R9: plan annotations without a 12-d non-negative kbcir.policy to "
                          "re-derive the scalarization under");
          ok = false;
        } else {
          int64_t sum = 0;
          bool complete = true;
          int64_t prevWidth = 0;
          ArrayRef<StringRef> prevReads;
          for (const cm::Column &col : pa.cols) {
            ClaimOp claim = col.claim; // a value handle: the accessors are non-const
            auto widthAttr = claim->getAttrOfType<IntegerAttr>("kbcir.plan_width");
            auto costAttr = claim->getAttrOfType<IntegerAttr>("kbcir.plan_cost");
            if (!widthAttr || !costAttr) {
              claim.emitError("R9: plan does not realize claim @")
                  << claim.getSymName()
                  << " (a planned module annotates every claim with kbcir.plan_width and "
                     "kbcir.plan_cost together)";
              ok = false;
              complete = false;
              prevWidth = 0;
              prevReads = {};
              continue;
            }
            const int64_t width = widthAttr.getInt(), cost = costAttr.getInt();
            if (cost < 0) {
              claim.emitError("R8: claim @")
                  << claim.getSymName() << " negative realized cost " << cost;
              ok = false;
            }
            // PX-3b-2: the realization the plan names -- its own at that width, or with
            // kbcir.plan_alternative the measured one running that alternative
            auto altAttr = claim->getAttrOfType<StringAttr>("kbcir.plan_alternative");
            SmallVector<int64_t> offered, prices;
            bool widthOffered = false;
            for (const cm::Cand &cand : col.cands) {
              if (!llvm::is_contained(offered, cand.width))
                offered.push_back(cand.width);
              if (cand.width != width)
                continue;
              widthOffered = true;
              const bool measured = cand.measured >= 0;
              if (measured != static_cast<bool>(altAttr) ||
                  (measured && pa.h.measured[cand.measured].alternative != altAttr.getValue()))
                continue;
              cm::Cost e = cand.cost;
              cm::applyFactor(
                  e, cm::contextFactor(pa.thetaThermal, prevReads, prevWidth, col.reads, width));
              prices.push_back(cm::scalarize(e, pa.weights));
            }
            if (prices.empty() && widthOffered && altAttr) {
              claim.emitError("R9: claim @")
                  << claim.getSymName() << " realized at width " << width << " running '"
                  << altAttr.getValue()
                  << "', not among the measured alternatives this target admits for it";
              ok = false;
            } else if (prices.empty()) {
              claim.emitError("R9: claim @")
                  << claim.getSymName() << " realized at width " << width << ", not among the "
                  << offered.size()
                  << " candidate width(s) this target admits: " << joined(offered);
              ok = false;
            } else if (!llvm::is_contained(prices, cost)) {
              claim.emitError("R9: claim @") << claim.getSymName() << " realized cost " << cost
                                             << " does not re-derive from the scope (expected "
                                             << joined(prices) << " for width " << width << ")";
              ok = false;
            }
            sum = saturatingAddNonnegative(sum, std::max<int64_t>(0, cost));
            prevWidth = width;
            prevReads = col.reads;
          }
          if (!planScore) {
            root->emitError(
                "R9: claims carry plan annotations but the module declares no kbcir.plan_score");
            ok = false;
          } else if (complete && planScore.getInt() != sum) {
            root->emitError("R9: plan score ")
                << planScore.getInt() << " != sum of realized costs " << sum;
            ok = false;
          }
        }
      }
    }

    // R9: L2 learning placement -- portfolios carry parallel generation/
    // certification state over declared policies; a replay certificate admits
    // only on zero regressions over at least one episode.
    llvm::DenseMap<StringRef, KBCIRPolicyOp> policyByName;
    walkScope(root, [&](KBCIRPolicyOp p) { policyByName[p.getSymName()] = p; });
    walkScope(root, [&](KBCIRPortfolioOp pf) {
      size_t n = pf.getPolicies().size();
      if (n != static_cast<size_t>(pf.getGens().size()) ||
          n != static_cast<size_t>(pf.getCertified().size())) {
        pf.emitError("R9: portfolio policies/gens/certified arity mismatch");
        ok = false;
      }
      for (Attribute a : pf.getPolicies()) {
        auto ref = dyn_cast<FlatSymbolRefAttr>(a);
        if (ref && !policyByName.count(ref.getValue())) {
          pf.emitError("R9: portfolio references unknown policy @") << ref.getValue();
          ok = false;
        }
      }
      // R13 (not R9): "every decision rule in force carries a generation tag" -- the
      // provenance law, the number the oracle's verify_provenance reports (S0-6).
      for (int64_t g : pf.getGens())
        if (g < 1) {
          pf.emitError("R13: portfolio generation tags must be >= 1");
          ok = false;
          break;
        }
      for (int64_t c : pf.getCertified())
        if (c != 0 && c != 1) {
          pf.emitError("R9: portfolio certification flags must be 0 or 1");
          ok = false;
          break;
        }
    });
    walkScope(root, [&](KBCIRReplayCertificateOp rc) {
      if (!policyByName.count(rc.getCandidate()) || !policyByName.count(rc.getIncumbent())) {
        rc.emitError("R9: replay certificate references an unknown policy");
        ok = false;
      }
      int64_t episodes = static_cast<int64_t>(rc.getEpisodes());
      int64_t regressions = static_cast<int64_t>(rc.getRegressions());
      if (episodes < 1 || regressions < 0) {
        rc.emitError("R9: replay certificate episodes/regressions out of range");
        ok = false;
      }
      if (rc.getAdmitted() && regressions != 0) {
        rc.emitError("R9: admitted replay certificate carries ") << regressions << " regression(s)";
        ok = false;
      }
    });

    // R13: policy provenance -- every decision rule in force is generation-
    // tagged and witnessed. A promoted portfolio entry (gen > 1) requires an
    // admitting replay certificate for that policy; a calibrated capability
    // (cal_gen >= 1) requires its matching frozen-table certificate; a regret
    // ledger's books must balance. Rule swaps are never silent.
    llvm::DenseSet<StringRef> admittedCandidates;
    walkScope(root, [&](KBCIRReplayCertificateOp rc) {
      if (rc.getAdmitted())
        admittedCandidates.insert(rc.getCandidate());
    });
    walkScope(root, [&](KBCIRPortfolioOp pf) {
      ArrayAttr policies = pf.getPolicies();
      ArrayRef<int64_t> gens = pf.getGens();
      for (size_t i = 0; i < policies.size() && i < gens.size(); ++i) {
        auto ref = dyn_cast<FlatSymbolRefAttr>(policies[i]);
        if (ref && gens[i] > 1 && !admittedCandidates.count(ref.getValue())) {
          pf.emitError("R13: promoted policy @")
              << ref.getValue() << " (gen " << gens[i] << ") has no admitting replay certificate";
          ok = false;
        }
      }
    });
    llvm::DenseMap<StringRef, KBCIRCalibrationOp> calibrationByTarget;
    walkScope(root, [&](KBCIRCalibrationOp cal) { calibrationByTarget[cal.getTarget()] = cal; });
    walkScope(root, [&](TargetCapabilityOp t) {
      int64_t gen = static_cast<int64_t>(t.getCalGen());
      if (gen < 1)
        return; // seeded constants: nothing to certify
      auto cal = calibrationByTarget.lookup(t.getSymName());
      if (!cal || static_cast<int64_t>(cal.getCalGen()) != gen) {
        t.emitError("R13: capability @") << t.getSymName() << " claims cal_gen " << gen
                                         << " without a matching calibration certificate";
        ok = false;
        return;
      }
      // R13 (certified constants, S0-6 / row 12): the constants the capability prices with
      // are the ones its certificate froze -- gather_penalty = max(1, random_q8/256),
      // base_overhead = max(1, 4*strided_q8/256), mem_unit = 1 (CalibratedProfile.apply). A
      // matching generation with drifted constants is a table the rule in force never used.
      int64_t gather = std::max<int64_t>(1, static_cast<int64_t>(cal.getRandomQ8()) / 256);
      // 4*strided_q8 is checked: a ratio above INT64_MAX/4 passes R8's lower bound, and the
      // signed overflow was undefined behaviour (a wrap prices the derivation at 1) where the
      // law owes a deterministic refusal.
      int64_t strided = static_cast<int64_t>(cal.getStridedQ8());
      int64_t strided4 = 0;
      if (strided < 0 || !checkedMulNonnegative(4, strided, strided4)) {
        t.emitError("R13: capability @")
            << t.getSymName() << " certificate @" << cal.getSymName() << " strided_q8 " << strided
            << " overflows the base_overhead derivation (4*strided_q8 exceeds signed 64-bit "
               "range)";
        ok = false;
        return;
      }
      int64_t base = std::max<int64_t>(1, strided4 / 256);
      int64_t haveGather = static_cast<int64_t>(t.getGatherPenalty());
      int64_t haveBase = static_cast<int64_t>(t.getBaseOverhead());
      int64_t haveUnit = static_cast<int64_t>(t.getMemUnit());
      if (haveGather != gather || haveBase != base || haveUnit != 1) {
        t.emitError("R13: capability @")
            << t.getSymName() << " constants drifted from calibration certificate @"
            << cal.getSymName() << " (gather_penalty " << haveGather << " vs certified " << gather
            << ", base_overhead " << haveBase << " vs certified " << base << ", mem_unit "
            << haveUnit << " vs 1)";
        ok = false;
      }
    });
    walkScope(root, [&](KBCIRRegretLedgerOp rl) {
      if (!policyByName.count(rl.getRule())) {
        rl.emitError("R13: regret ledger references unknown rule @") << rl.getRule();
        ok = false;
      }
      int64_t episodes = static_cast<int64_t>(rl.getEpisodes());
      int64_t total = static_cast<int64_t>(rl.getTotalRegret());
      int64_t worst = static_cast<int64_t>(rl.getWorstRegret());
      if (episodes < 0 || worst < 0 || total < worst || static_cast<int64_t>(rl.getGen()) < 1) {
        rl.emitError("R13: regret ledger books do not balance");
        ok = false;
      }
      // The MDL / Bayesian-evidence retune trigger: a "retune" verdict must be
      // backed by description-length evidence (data_fit > complexity); a "keep"
      // must not sit on regret that has already outgrown the complexity cost.
      int64_t fit = static_cast<int64_t>(rl.getDataFitMilli());
      int64_t cx = static_cast<int64_t>(rl.getComplexityMilli());
      StringRef verdict = rl.getVerdict();
      if (verdict != "keep" && verdict != "retune") {
        rl.emitError("R13: regret ledger verdict must be keep or retune");
        ok = false;
      } else if ((verdict == "retune") != (fit > cx)) {
        rl.emitError("R13: regret verdict '")
            << verdict << "' inconsistent with the MDL evidence (data_fit " << fit
            << " vs complexity " << cx << ")";
        ok = false;
      }
    });

    // R13: learned-gate provenance -- a deployed MoE gate (kbcir.moegate) routes
    // among certified portfolio experts and may deploy only behind an admitting
    // replay certificate (zero regressions vs the incumbent classify router). The
    // network proposes a route; the verifier disposes.
    llvm::DenseSet<StringRef> portfolioNames;
    walkScope(root, [&](KBCIRPortfolioOp pf) { portfolioNames.insert(pf.getSymName()); });
    walkScope(root, [&](KBCIRMoEGateOp gate) {
      if (!portfolioNames.count(gate.getPortfolio())) {
        gate.emitError("R13: MoE gate routes to unknown portfolio @") << gate.getPortfolio();
        ok = false;
      }
      if (static_cast<int64_t>(gate.getNumExperts()) < 1 ||
          static_cast<int64_t>(gate.getHidden()) < 1 ||
          static_cast<int64_t>(gate.getGateGen()) < 1 ||
          static_cast<int64_t>(gate.getEpisodes()) < 1 ||
          static_cast<int64_t>(gate.getRegressions()) < 0) {
        gate.emitError("R13: MoE gate dimensions/books out of range");
        ok = false;
      }
      int64_t regressions = static_cast<int64_t>(gate.getRegressions());
      if (gate.getAdmitted() && regressions != 0) {
        gate.emitError("R13: admitted MoE gate carries ") << regressions << " regression(s)";
        ok = false;
      }
      if (!gate.getAdmitted()) {
        gate.emitError("R13: deployed MoE gate did not pass its replay gate");
        ok = false;
      }
    });

    // R13: search-accelerator provenance -- a learned candidate ordering
    // (kbcir.accel) speeds the exact search but must reproduce the exact optimum.
    // A deployed accelerator carries an equivalence certificate with zero
    // mismatches; ordering changes work, never the result.
    walkScope(root, [&](KBCIRSearchAccelOp acc) {
      int64_t checked = static_cast<int64_t>(acc.getChecked());
      int64_t mism = static_cast<int64_t>(acc.getMismatches());
      if (checked < 1 || mism < 0) {
        acc.emitError("R13: search accelerator checked/mismatches out of range");
        ok = false;
      }
      if (acc.getAdmitted() && mism != 0) {
        acc.emitError("R13: admitted search accelerator changed the optimum (")
            << mism << " mismatch(es))";
        ok = false;
      }
      if (!acc.getAdmitted()) {
        acc.emitError("R13: deployed search accelerator is not certified exact");
        ok = false;
      }
    });

    // R13: amortization provenance (the L1 cost throttle) -- a deployed learned
    // component must belong at its tier: L0 carries no inference, and elsewhere
    // it pays for itself (gain >= inference_cost) within the tier's budget.
    walkScope(root, [&](KBCIRAmortizationOp am) {
      int64_t cost = static_cast<int64_t>(am.getInferenceCost());
      int64_t gain = static_cast<int64_t>(am.getGain());
      int64_t budget = static_cast<int64_t>(am.getBudget());
      if (am.getTier() == "L0" && cost != 0) {
        am.emitError("R13: component ")
            << am.getComponent() << " at L0 runs learned inference (cost " << cost
            << "); the hot path carries decisions, not models";
        ok = false;
      } else if (cost < 0 || gain < cost || cost > budget) {
        am.emitError("R13: component ") << am.getComponent() << " fails amortization (gain " << gain
                                        << " vs cost " << cost << ", budget " << budget << ")";
        ok = false;
      }
    });

    // R13: memory-module admissibility -- a frozen a = Lim(Res(U)) is memory only when it
    // is a *saturated* fixpoint AND generation-tagged (gen >= 1); a budget cutoff or an
    // untagged artifact is not admissible. Mirrors bcir/kbcir/memory.py MemoryModule.admissible.
    walkScope(root, [&](KBCIRMemoryModuleOp mm) {
      if (!mm.getSaturated() || mm.getGeneration() < 1) {
        mm.emitError("R13: memory module ")
            << mm.getSymName()
            << " is not admissible (saturated=" << (mm.getSaturated() ? "true" : "false")
            << ", generation=" << mm.getGeneration() << "); a = Lim(Res(U)) must be a saturated, "
            << "generation-tagged fixpoint";
        ok = false;
      }
    });

    // R13: provenance-manifest reproducibility -- a deployed plan's manifest (the
    // commit hash of its inputs + in-force decision-rule generations) must have
    // reproduced its recorded score/shape on replay. Manifest equality => the
    // identical plan; a plan that cannot be reproduced from its provenance is not
    // a closed branch.
    walkScope(root, [&](KBCIRProvenanceManifestOp pm) {
      if (static_cast<int64_t>(pm.getScore()) < 0 || static_cast<int64_t>(pm.getNArtifacts()) < 0) {
        pm.emitError("R13: manifest score/n_artifacts out of range");
        ok = false;
      }
      if (!pm.getReproduced()) {
        pm.emitError("R13: deployed plan manifest did not reproduce on replay");
        ok = false;
      }
      // R13 (artifact record shape, S0-6 / row 12): the artifact names and generations are
      // parallel arrays of one arity, the names are sorted and unique, and n_artifacts counts
      // them -- so the digest below folds the SAME (name, generation) sequence the oracle
      // folded (provenance._norm_artifacts; ProvenanceManifest.from_json refuses anything
      // else). The old recompute tolerated a missing name and folded the declared order, so a
      // manifest the oracle refuses was accepted here with a digest of its own.
      ArrayAttr names = pm.getArtifactNamesAttr();
      std::optional<ArrayRef<int64_t>> gens = pm.getArtifactGens();
      size_t nNames = names ? names.size() : 0, nGens = gens ? gens->size() : 0;
      bool artifactsWellFormed = true;
      if (nNames != nGens) {
        pm.emitError("R13: manifest artifact_names/artifact_gens arity mismatch (")
            << nNames << " names, " << nGens << " generations)";
        ok = false;
        artifactsWellFormed = false;
      }
      if (names) {
        StringRef prev;
        bool havePrev = false;
        for (Attribute a : names) {
          auto sname = dyn_cast<StringAttr>(a);
          if (!sname || sname.getValue().empty()) {
            pm.emitError("R13: manifest artifact names must be non-empty strings");
            ok = false;
            artifactsWellFormed = false;
            break;
          }
          if (havePrev && !(prev < sname.getValue())) {
            pm.emitError("R13: manifest artifact names must be sorted and unique ('")
                << prev << "' precedes '" << sname.getValue() << "')";
            ok = false;
            artifactsWellFormed = false;
            break;
          }
          prev = sname.getValue();
          havePrev = true;
        }
      }
      if (artifactsWellFormed && (names || gens) &&
          static_cast<int64_t>(pm.getNArtifacts()) != static_cast<int64_t>(nNames)) {
        pm.emitError("R13: manifest n_artifacts ")
            << static_cast<int64_t>(pm.getNArtifacts()) << " != the " << nNames
            << " artifact(s) it declares";
        ok = false;
      }
      // R13 digest recompute: when the manifest carries the four component hashes
      // (the FNV content hashes of module/target/theta/policy), recompute the digest
      // from first principles (provenance._digest = _fnv(m_module, m_target, m_theta,
      // m_policy, artifacts)) and reject a tampered one -- the law no longer trusts the
      // declared `digest`. The artifacts (sorted (name, generation) pairs) fold in after
      // the components. Absent components (all zero) => back-compat range/reproduced only.
      int64_t mm = static_cast<int64_t>(pm.getMModule());
      int64_t mt = static_cast<int64_t>(pm.getMTarget());
      int64_t mth = static_cast<int64_t>(pm.getMTheta());
      int64_t mp = static_cast<int64_t>(pm.getMPolicy());
      if ((mm || mt || mth || mp) && artifactsWellFormed) {
        uint64_t h = kFnvOffset;
        for (int64_t comp : {mm, mt, mth, mp})
          h = fnvItem(h, std::to_string(comp));
        if (gens) {
          for (size_t i = 0; i < gens->size(); ++i) {
            h = fnvItem(h, cast<StringAttr>(names[i]).getValue());
            h = fnvItem(h, std::to_string((*gens)[i]));
          }
        }
        int64_t recomputed = static_cast<int64_t>(h & 0x7FFFFFFFFFFFFFFFULL);
        if (recomputed != static_cast<int64_t>(pm.getDigest())) {
          pm.emitError("R13: provenance digest ")
              << static_cast<int64_t>(pm.getDigest())
              << " does not match the digest recomputed from its component hashes " << recomputed
              << " (tampered or stale manifest)";
          ok = false;
        }
      }
      // R13 component cross-check against the IR: each component hash the manifest declares
      // (m_theta / m_policy / m_target / m_module) is recomputed from the actual IR of the
      // manifest's enclosing bcir.module -- byte-identical to provenance.hash_* -- and must
      // agree. So a manifest cannot be re-pointed at a different runtime state, policy,
      // target, or goal graph than the one it is attached to. Each check fires only when the
      // component is declared (non-zero) AND the IR carries the thing to hash (so a manifest
      // recorded alone -- digest only -- is unaffected; back-compatible).
      Operation *modOp = pm->getParentOp();
      while (modOp && modOp->getName().getStringRef() != "bcir.module")
        modOp = modOp->getParentOp();
      if (!modOp)
        return;
      KBCIRThetaOp theta;
      TargetCapabilityOp cap;
      KBCIRPolicyOp pol;
      // The goal graph hash_module folds: the module's resources, phases and claims. A module
      // with resources or phases and no claim is hashable (provenance.hash_module and
      // hashModuleFromIR both fold its metadata, resources and phases), so its manifest's
      // m_module recomputes; presence keyed on a claim refused such a manifest as "no claim
      // graph" (#762 review).
      bool hasGraph = false;
      modOp->walk([&](Operation *op) {
        if (auto t = dyn_cast<KBCIRThetaOp>(op)) {
          if (!theta)
            theta = t;
        } else if (auto cp = dyn_cast<TargetCapabilityOp>(op)) {
          if (!cap)
            cap = cp;
        } else if (auto p = dyn_cast<KBCIRPolicyOp>(op)) {
          if (!pol && p.getBaseWeights())
            pol = p;
        } else if (isa<ClaimOp, ResourceOp, PhaseOp>(op)) {
          hasGraph = true;
        }
      });
      auto crossCheck = [&](StringRef field, int64_t declared, int64_t recomputed) {
        if (declared && recomputed != declared) {
          pm.emitError("R13: manifest ")
              << field << " " << declared << " does not match the value recomputed from the IR "
              << recomputed << " (manifest attached to different inputs)";
          ok = false;
        }
      };
      // S0-6 (row 12, "skips absent IR objects"): inside a module that carries ANY of the four
      // hashable objects, a manifest declares only components the IR can recompute -- a hash
      // for an object the module does not carry was taken on trust, and a manifest could be
      // attached to a module missing the very input it claims to have been planned from. A
      // bare manifest record (a module holding nothing but manifests) stays a digest-only
      // artifact, back-compatible.
      const bool realModule = theta || cap || pol || hasGraph;
      auto absent = [&](StringRef field, int64_t declared, bool present, StringRef what) {
        if (realModule && declared && !present) {
          pm.emitError("R13: manifest declares ")
              << field << " but the module carries no " << what << " to recompute it from";
          ok = false;
        }
      };
      absent("m_theta", mth, static_cast<bool>(theta), "kbcir.theta");
      absent("m_policy", mp, static_cast<bool>(pol), "kbcir.policy with base_weights");
      absent("m_target", mt, static_cast<bool>(cap), "target.capability");
      absent("m_module", mm, hasGraph, "resource, phase or claim graph");
      if (mth && theta)
        crossCheck("m_theta", mth, hashThetaFromIR(theta));
      if (mp && pol)
        crossCheck("m_policy", mp, hashPolicyFromIR(pol));
      if (mt && cap)
        crossCheck("m_target", mt, hashTargetFromIR(cap));
      if (mm && hasGraph)
        crossCheck("m_module", mm, hashModuleFromIR(modOp));
    });

    // R9: a duration-aware schedule certificate is well-formed -- known mode,
    // non-negative makespan, knee/pipeline >= 1, and a declared plan.
    walkScope(root, [&](GEMScheduleOp sc) {
      StringRef mode = sc.getMode();
      if (mode != "waves" && mode != "eft" && mode != "tokens") {
        sc.emitError("R9: unknown schedule mode '") << mode << "'";
        ok = false;
      }
      if (!planByName.count(sc.getPlan())) {
        sc.emitError("R9: schedule references unknown plan @") << sc.getPlan();
        ok = false;
      }
      if (static_cast<int64_t>(sc.getMakespan()) < 0 || sc.getKnee() < 1 ||
          sc.getPipelineDepth() < 1) {
        sc.emitError("R9: schedule makespan/knee/pipeline_depth out of range");
        ok = false;
      }
    });

    // R10: stream provenance -- segments map back to live claims/phases/
    // prefetches/resources; packs hydrate from a declared plan -- and the v2
    // pipeline/double-buffer contracts are well-formed.
    llvm::DenseMap<StringRef, GEMPrefetchOp> prefetchByName;
    walkScope(root, [&](GEMPrefetchOp p) {
      prefetchByName[p.getSymName()] = p;
      if (p.getBuffers() != 1 && p.getBuffers() != 2) {
        p.emitError("R10: prefetch ") << p.getSymName() << " invalid buffer count (1 or 2)";
        ok = false;
      }
    });
    walkScope(root, [&](GEMLaneSegmentOp seg) {
      if (!claimByName.count(seg.getClaim())) {
        seg.emitError("R10: segment ")
            << seg.getSymName() << " references unknown claim @" << seg.getClaim();
        ok = false;
      }
      if (!phaseOps.count(seg.getPhase())) {
        seg.emitError("R10: segment ")
            << seg.getSymName() << " references unknown phase @" << seg.getPhase();
        ok = false;
      }
      if (auto pf = seg.getPrefetchAttr()) {
        if (!prefetchByName.count(pf.getValue())) {
          seg.emitError("R10: segment ")
              << seg.getSymName() << " references undeclared prefetch @" << pf.getValue();
          ok = false;
        }
      }
      for (ArrayAttr refs : {seg.getReads(), seg.getWrites()}) {
        for (Attribute a : refs) {
          auto ref = dyn_cast<FlatSymbolRefAttr>(a);
          if (ref && !resourceByName.count(ref.getValue())) {
            seg.emitError("R10: segment ")
                << seg.getSymName() << " references undeclared resource @" << ref.getValue();
            ok = false;
          }
        }
      }
      // R14 (CIM/PIM dispatch legality): a segment dispatched to processing-in-memory
      // must be a reduction -- PIM does element-local reduce work, not general SIMD.
      // First-class here in -bcir-verify (dual-rail with verify.verify_cim and the
      // -bcir-lower-to-llvm checkpoint); mirrors gem.cim (only reduce.* is offloaded).
      if (seg.getDispatch() == "pim" && !seg.getOpcode().starts_with("reduce.")) {
        seg.emitError("R14: pim dispatch illegal for non-reduction op '")
            << seg.getOpcode() << "' (claim @" << seg.getClaim() << ")";
        ok = false;
      }
      // R15 (DVFS clock legality): clock_q8 must be a legal step in [64, 512]
      // (0.25x..2x), and a pim (memory-bound) segment must not overclock (clock_q8
      // <= 256) -- more core frequency does not help bandwidth-bound work. Dual-rail
      // with verify.verify_dvfs; mirrors gem.dvfs.
      int64_t clk = seg.getClockQ8();
      if (clk < 64 || clk > 512) {
        seg.emitError("R15: clock_q8 ") << clk << " out of legal range [64, 512]";
        ok = false;
      } else if (seg.getDispatch() == "pim" && clk > 256) {
        seg.emitError("R15: pim (memory-bound) segment must not overclock (clock_q8 ")
            << clk << " > 256)";
        ok = false;
      }
    });

    // R10 (cross-segment alias isolation): GEMLaneSegmentOp::verify is per-op and cannot
    // see siblings, so a write-write / write-read alias BETWEEN two concurrently-runnable
    // segments slips past parse-time verification. The verify pass DOES see all segments,
    // so do the cross-segment check here. Two segments in the SAME PHASE on DIFFERENT LANES
    // that alias on a write -- one writes a resource the other writes (WAW) or reads (RAW/
    // WAR) -- run concurrently (distinct lanes have no implicit wave serialization between
    // them, mirroring the R5 same-phase reasoning), so an unsynchronized write alias is a
    // data race / isolation violation. It is legal ONLY if an explicit fence on the aliased
    // resource orders the two: the resource appears in one segment's fence_after or the
    // other's fence_before. SAME-LANE aliases (the legitimate accumulator chain -- a tiled
    // matmul's C += A*B over K-tiles writes the same accumulator from successive same-lane
    // segments) ARE wave-serialized and not flagged, so the pretty corpus stays clean.
    llvm::DenseMap<StringRef, SmallVector<GEMLaneSegmentOp, 8>> segsByPhase;
    walkScope(root, [&](GEMLaneSegmentOp seg) { segsByPhase[seg.getPhase()].push_back(seg); });
    for (auto &entry : segsByPhase) {
      auto &group = entry.second;
      for (size_t i = 0; i < group.size(); ++i) {
        for (size_t j = i + 1; j < group.size(); ++j) {
          GEMLaneSegmentOp a = group[i], b = group[j];
          if (a.getLane() == b.getLane())
            continue; // same lane: wave-serialized, the accumulator chain is legal
          auto aw = symbolSet(a.getWrites()), ar = symbolSet(a.getReads());
          auto bw = symbolSet(b.getWrites()), br = symbolSet(b.getReads());
          // the aliased resources: WAW + WAR + RAW between the two segments.
          llvm::DenseSet<StringRef> aliased;
          for (StringRef w : aw)
            if (bw.count(w) || br.count(w))
              aliased.insert(w);
          for (StringRef w : bw)
            if (ar.count(w))
              aliased.insert(w);
          if (aliased.empty())
            continue;
          // A fence ORDERS the alias only as a release/acquire PAIR: one segment must PUBLISH the
          // resource with `fence_after` (a release after its access) AND the other must ACQUIRE it
          // with `fence_before` (gate its access behind that publish). A LONE fence on one side does
          // not order the two -- a `fence_before` on the writer gates the writer behind something
          // else, not the reader behind the writer (pooling all four lists wrongly accepts that). So
          // require the full pair in EITHER direction: (a.after & b.before) OR (b.after & a.before).
          auto aAfter = symbolSet(a.getFenceAfter()), aBefore = symbolSet(a.getFenceBefore());
          auto bAfter = symbolSet(b.getFenceAfter()), bBefore = symbolSet(b.getFenceBefore());
          for (StringRef r : aliased) {
            bool aPubBAcq = aAfter.count(r) && bBefore.count(r);
            bool bPubAAcq = bAfter.count(r) && aBefore.count(r);
            if (aPubBAcq || bPubAAcq)
              continue; // a release/acquire fence pair orders the cross-lane access to @r
            a.emitError("R10: segment ")
                << a.getSymName() << " (lane " << laneSpelling(a.getLane()) << ") and segment @"
                << b.getSymName() << " (lane " << laneSpelling(b.getLane())
                << ") have a cross-lane write alias on @" << r << " in phase @" << entry.first
                << " without an ordering fence (a fence_after on one naming @" << r
                << " paired with a fence_before on the other) -- an isolation violation";
            ok = false;
          }
        }
      }
    }

    // R16 (allocator placement legality): an on-chip placement must fit -- a resource
    // placed in L1 must be <= 64 KiB, in L2 <= 4 MiB (static caps; size =
    // product(shape) * 4 B); L3/DRAM/HBM have no cap. First-class here in -bcir-verify
    // (dual-rail with verify.verify_allocator); mirrors kbcir.allocator's capacity gate.
    walkScope(root, [&](ResourceOp r) {
      auto pl = r.getPlacement();
      if (!pl)
        return;
      ArrayRef<int64_t> shape = r.getShape();
      if (shape.empty())
        return; // dynamic extent: not statically checkable
      int64_t bytes = 4;
      for (int64_t d : shape) {
        if (!checkedMulNonnegative(bytes, d > 0 ? d : 1, bytes)) {
          r.emitError("R16: resource byte extent exceeds signed 64-bit range");
          ok = false;
          return;
        }
      }
      int64_t cap = (*pl == MemTier::L1)   ? (64 * 1024)
                    : (*pl == MemTier::L2) ? (4 * 1024 * 1024)
                                           : 0;
      if (cap && bytes > cap) {
        r.emitError("R16: placement ")
            << stringifyMemTier(*pl) << " does not fit @" << r.getSymName() << " (" << bytes
            << " B > " << cap << " B)";
        ok = false;
      }
    });

    // R17 (accuracy-contract legality): a claim that declares an accuracy tolerance
    // (precision contract with tol > 0) must realize within it -- its static worst-case
    // Q8-ULP error bound must not exceed the tolerance. A reduce.* over `count` terms
    // drifts up to `count` ULP with the naive accumulator but only 1 ULP when exact
    // (compensated, the residual-carry MAC); any other op truncates at most 1 ULP. So a
    // tight tolerance on a long reduction is the law that FORCES the compensated
    // realization. First-class here in -bcir-verify (dual-rail with verify.verify_accuracy).
    walkScope(root, [&](ClaimOp c) {
      auto prec = c.getPrecision(); // std::optional<PrecisionAttr>
      if (!prec)
        return;
      int64_t tol = prec->getToleranceQ16();
      if (tol <= 0)
        return; // no declared tolerance: unconstrained
      int64_t count = std::max<int64_t>(1, static_cast<int64_t>(c.getCount()));
      int64_t bound = c.getOp().starts_with("reduce.") ? (prec->getExact() ? 1 : count) : 1;
      if (bound > tol) {
        c.emitError("R17: accuracy bound ")
            << bound << " ULP exceeds tolerance " << tol << " ULP @" << c.getSymName()
            << " (a compensated reduction would bound it at 1)";
        ok = false;
      }
    });

    // R18 (compositional call-graph integrity): every kbcir.call resolves to a kbcir.func,
    // and the call graph is acyclic -- no recursion. The oracle's compose.plan_composite
    // raises on an undefined callee (KeyError) and on a recursive call (RecursionError, for
    // bounded compile time); this is that law on the law rail for the kbcir.func/call/cond
    // op family.
    {
      llvm::DenseMap<StringRef, Operation *> funcByName;
      walkScope(root, [&](KBCIRFuncOp f) { funcByName[f.getSymName()] = f.getOperation(); });
      // call-graph edges: a func -> the callees of the kbcir.call ops in its body (attributed
      // to the nearest enclosing kbcir.func, so calls inside a kbcir.cond branch still count).
      llvm::DenseMap<StringRef, SmallVector<StringRef>> edges;
      walkScope(root, [&](KBCIRCallOp c) {
        StringRef callee = c.getCallee();
        if (!funcByName.count(callee)) {
          c.emitError("R18: call to undefined function @") << callee;
          ok = false;
        }
        Operation *p = c->getParentOp();
        while (p && p->getName().getStringRef() != "bcir.kbcir.func")
          p = p->getParentOp();
        if (p)
          edges[cast<KBCIRFuncOp>(p).getSymName()].push_back(callee);
      });
      // DFS over the func graph (white 0 / gray 1 / black 2): a back edge to a gray node is
      // a recursive cycle. Roots in sorted name order for a deterministic verdict.
      SmallVector<StringRef> names;
      for (auto &kv : funcByName)
        names.push_back(kv.first);
      std::sort(names.begin(), names.end());
      llvm::DenseMap<StringRef, int> color;
      std::function<bool(StringRef)> visit = [&](StringRef n) -> bool {
        color[n] = 1;
        for (StringRef m : edges.lookup(n)) {
          if (!funcByName.count(m))
            continue; // unresolved callee already reported above
          int cm = color.lookup(m);
          if (cm == 1) {
            funcByName[m]->emitError("R18: recursive call cycle through @") << m;
            ok = false;
            return true;
          }
          if (cm == 0 && visit(m))
            return true;
        }
        color[n] = 2;
        return false;
      };
      for (StringRef n : names)
        if (color.lookup(n) == 0)
          visit(n);
    }

    // R19 (synchronous-timing legality) + R20 (clock-domain-crossing) over the OPTIONAL
    // claim.timing metadata -- the RTL/synchronous-timing track (§5.11) -- and R21
    // (pointer-lifetime: use-after-free / double-free) over the OPTIONAL claim.lifetime (§5.12).
    // A claim with no timing/lifetime is unconstrained, so the whole scalar/C subset verifies
    // identically (the non-disturbance invariant, exactly like R14-R17). Dual-rail with the
    // oracle's verify.verify_timing / verify.verify_lifetime. Claims are walked in claim_id order
    // so the writer->clock-domain map (R20) and the freed set (R21) accumulate deterministically.
    {
      SmallVector<ClaimOp> ordered;
      walkScope(root, [&](ClaimOp c) { ordered.push_back(c); });
      std::sort(ordered.begin(), ordered.end(),
                [](ClaimOp a, ClaimOp b) { return a.getClaimId() < b.getClaimId(); });
      llvm::DenseMap<StringRef, std::string>
          writerDomain;                // resource -> clock_domain of last writer
      llvm::DenseSet<StringRef> freed; // resources freed and not re-allocated
      for (ClaimOp c : ordered) {
        // --- R19 / R20 (timing) ---
        auto tm = c.getTiming(); // std::optional<TimingAttr>
        if (tm) {
          StringRef sync = tm->getSyncType();
          if (!(sync.empty() || sync == "synchronous" || sync == "asynchronous" ||
                sync == "mixed")) {
            c.emitError("R19: claim ") << c.getSymName() << " unknown sync_type '" << sync << "'";
            ok = false;
          }
          if (tm->getLatencyCycles() < 0) {
            c.emitError("R19: claim ") << c.getSymName() << " negative latency_cycles";
            ok = false;
          }
          if (tm->getSetupHoldMargin() < 0) {
            c.emitError("R19: claim ") << c.getSymName() << " negative setup_hold_margin";
            ok = false;
          }
          if (tm->getClockFrequencyMhz() < 0) {
            c.emitError("R19: claim ") << c.getSymName() << " negative clock_frequency_mhz";
            ok = false;
          }
          if (sync == "synchronous" && tm->getClockFrequencyMhz() <= 0) {
            c.emitError("R19: claim ")
                << c.getSymName() << " a synchronous claim needs a positive clock_frequency_mhz";
            ok = false;
          }
          if (tm->getLatencyCycles() > 0 && tm->getSetupHoldMargin() > tm->getLatencyCycles()) {
            c.emitError("R19: claim ")
                << c.getSymName() << " setup_hold_margin " << tm->getSetupHoldMargin()
                << " exceeds the stage latency_cycles " << tm->getLatencyCycles();
            ok = false;
          }
          // R20: a RAW dependency that crosses clock domains must be synchronized -- the consumer
          // declares sync_type='mixed' OR a barriered hazard (the synchronizer / handshake).
          bool synchronized = (sync == "mixed") || (c.getHazard() == HazardMode::Barriered);
          StringRef dom = tm->getClockDomain();
          if (!dom.empty() && !synchronized) {
            for (Attribute a : c.getReads()) {
              auto ref = dyn_cast<FlatSymbolRefAttr>(a);
              if (!ref)
                continue;
              auto it = writerDomain.find(ref.getValue());
              if (it != writerDomain.end() && !it->second.empty() && it->second != dom) {
                c.emitError("R20: claim ")
                    << c.getSymName() << " reads @" << ref.getValue() << " from clock domain '"
                    << it->second << "' into '" << dom
                    << "' without a synchronizer (declare sync_type='mixed' or a barriered "
                       "hazard) -- an unguarded clock-domain crossing";
                ok = false;
              }
            }
          }
        }
        // every claim's writes set the clock domain of the resource they produce (dom = "" when
        // the writer carries no timing) -- so a later cross-domain read is detectable.
        std::string wdom = tm ? tm->getClockDomain().str() : std::string();
        for (Attribute a : c.getWrites())
          if (auto ref = dyn_cast<FlatSymbolRefAttr>(a))
            writerDomain[ref.getValue()] = wdom;

        // --- R21 (lifetime) ---
        auto lt = c.getLifetime(); // std::optional<LifetimeAttr>
        StringRef event = lt ? lt->getEvent() : StringRef("use");
        if (lt && event != "use" && event != "alloc" && event != "free") {
          c.emitError("R21: claim ")
              << c.getSymName() << " unknown lifetime event '" << event << "'";
          ok = false;
          event = "use";
        }
        for (Attribute a : c.getReads()) { // a READ of a freed resource is the dangling deref
          auto ref = dyn_cast<FlatSymbolRefAttr>(a);
          if (ref && freed.contains(ref.getValue())) {
            c.emitError("R21: claim ")
                << c.getSymName()
                << (event == "free" ? " double-free of @" : " use-after-free of @")
                << ref.getValue() << " (freed and not re-allocated)";
            ok = false;
          }
        }
        if (event == "free") // the read resources die after this claim
          for (Attribute a : c.getReads())
            if (auto ref = dyn_cast<FlatSymbolRefAttr>(a))
              freed.insert(ref.getValue());
        for (Attribute a : c.getWrites()) // a WRITE (reassignment / alloc) re-validates
          if (auto ref = dyn_cast<FlatSymbolRefAttr>(a))
            freed.erase(ref.getValue());
      }
    }

    // R12 (call-ABI contract, §5.14 Phase 2 -- the last area): a bcir.abi_contract must name a
    // target from the NORMATIVE data-model matrix and declare that target's pointer/long sizes
    // truthfully -- the same lowering-contract discipline R12 applies to ISA/packet lowering,
    // extended to the call ABI. Mirrors the oracle's verify_abi_contract; vacuous when no
    // contract op is present (the whole existing corpus).
    {
      struct DM {
        const char *name;
        uint32_t ptr;
        uint32_t lng;
      };
      static const DM kMatrix[] = {{"x86_64-linux", 8, 8},
                                   {"aarch64-linux", 8, 8},
                                   {"riscv64-linux", 8, 8},
                                   {"x86_64-windows", 8, 4},
                                   {"i386-linux", 4, 4}};
      walkScope(root, [&](AbiContractOp a) {
        const DM *hit = nullptr;
        for (const DM &d : kMatrix)
          if (a.getTarget() == d.name)
            hit = &d;
        if (!hit) {
          a.emitError("R12: abi_contract ")
              << a.getSymName() << " names an unknown target '" << a.getTarget()
              << "' (the normative matrix: x86_64-linux, aarch64-linux, riscv64-linux, "
                 "x86_64-windows, i386-linux)";
          ok = false;
          return;
        }
        if (a.getPointerSize() != hit->ptr || a.getLongSize() != hit->lng) {
          a.emitError("R12: abi_contract ")
              << a.getSymName() << " declares pointer_size=" << a.getPointerSize()
              << "/long_size=" << a.getLongSize() << " but target '" << a.getTarget()
              << "' has pointer_size=" << hit->ptr << "/long_size=" << hit->lng;
          ok = false;
        }
      });
    }

    // R3-uart (the UART blueprint's U0, the RegMap contract): a bcir.regmap_contract must name a
    // placement of the U0 registry and lay the normative register table out as that placement does --
    // its stride, base offset, FCR reset and baud reference clock the placement's, and each register at
    // base_offset + slot * stride (hazard H-A). The registry is read from BCIRUartPlacements.inc, which
    // bcir/frontends/devices/uart_model.py generates (`--check` holds it current), so the two rails
    // cannot disagree about a placement. The oracle's uart_model.verify_regmap_contract and uart_laws'
    // literal attestation hold the same facts in the same order (a register is named by its offset
    // here, where the oracle's contract carries its slot); vacuous when no contract op is present.
    {
      struct UP {
        const char *name;
        uint32_t stride;
        int64_t base;
        uint32_t fcrReset;
        int64_t refClkHz;
      };
      static const UP kPlacements[] = {
#define UART_PLACEMENT(n, s, b, f, r) {n, s, b, f, r},
#include "BCIRUartPlacements.inc"
#undef UART_PLACEMENT
      };
      struct UR {
        const char *name;
        int64_t slot;
      };
      static const UR kRegs[] = {
#define UART_REG(n, s) {n, s},
#include "BCIRUartPlacements.inc"
#undef UART_REG
      };
      auto hex = [](int64_t v, unsigned width) {
        std::string s;
        llvm::raw_string_ostream os(s);
        os << llvm::format_hex(static_cast<uint64_t>(v), width);
        return os.str();
      };
      walkScope(root, [&](RegMapContractOp a) {
        const UP *hit = nullptr;
        for (const UP &p : kPlacements)
          if (a.getPlacement() == p.name)
            hit = &p;
        if (!hit) {
          std::string registry;
          for (const UP &p : kPlacements)
            registry += (registry.empty() ? "" : ", ") + std::string(p.name);
          a.emitError("R3-uart: regmap_contract ")
              << a.getSymName() << " names an unknown placement '" << a.getPlacement()
              << "' (registry: " << registry << ")";
          ok = false;
          return;
        }
        auto lie = [&](const std::string &what) {
          a.emitError("R3-uart: regmap_contract ") << a.getSymName() << ": " << what;
          ok = false;
        };
        // The oracle's order: the RegMap law (stride, base offset, the registers), then the
        // attestation's FCR reset and reference clock. The I64 attributes are read signed.
        int64_t base = static_cast<int64_t>(a.getBaseOffset());
        int64_t refClk = static_cast<int64_t>(a.getRefClkHz());
        if (a.getStride() != hit->stride)
          lie("stride: contract " + hex(a.getStride(), 3) + " != placement " + hex(hit->stride, 3));
        if (base != hit->base)
          lie("base offset: contract " + hex(base, 3) + " != placement " + hex(hit->base, 3));
        auto offsets = a.getRegOffsets();
        size_t model = sizeof kRegs / sizeof kRegs[0];
        if (offsets.size() != model) {
          lie("registers: contract lays out " + std::to_string(offsets.size()) +
              "; the model has " + std::to_string(model));
        } else {
          for (size_t i = 0; i < model; ++i) {
            int64_t want = hit->base + kRegs[i].slot * static_cast<int64_t>(hit->stride);
            if (offsets[i] != want)
              lie(std::string("register ") + kRegs[i].name + ": contract " + hex(offsets[i], 3) +
                  " != laid out " + hex(want, 3));
          }
        }
        if (a.getFcrReset() != hit->fcrReset)
          lie("fcr_reset " + hex(a.getFcrReset(), 4) + " != placement " + hex(hit->fcrReset, 4));
        if (refClk != hit->refClkHz)
          lie("ref_clk_hz " + std::to_string(refClk) + " != placement " +
              std::to_string(hit->refClkHz));
      });
    }

    // R12 (address width, S0-6 / row 19): a first-class integer address -- the operand of a
    // bcir.volatile_load / volatile_store / atomic_rmw / atomic_cas -- is inttoptr'd to the
    // target's pointer, so under a declared target its width must EQUAL the pointer width: a
    // narrower one is zero-extended (an i32 on x86_64 reaches only the low 4 GiB and every
    // register above it aliases a different address), a wider one is truncated. The op
    // verifiers keep the >= 32-bit floor for target-less IR. The triple -> width table is
    // pointerWidthOfTriple (mirror of kbcir.cost.pointer_width; verify.verify_address_width
    // is the oracle twin). Enforced when every capability in scope agrees on the width.
    {
      std::optional<unsigned> ptrBits;
      bool ambiguous = false;
      std::string tripleSpelled;
      walkScope(root, [&](TargetCapabilityOp t) {
        std::optional<unsigned> w = pointerWidthOfTriple(t.getTriple());
        if (!w)
          return;
        if (ptrBits && *ptrBits != *w)
          ambiguous = true;
        if (!ptrBits) {
          ptrBits = w;
          tripleSpelled = t.getTriple().str();
        }
      });
      auto checkAddr = [&](Operation *op, Type addrTy, StringRef what) {
        if (!ptrBits || ambiguous)
          return;
        auto it = dyn_cast<IntegerType>(addrTy);
        if (!it || it.getWidth() == *ptrBits)
          return;
        op->emitError("R12: the ")
            << what << " is " << it.getWidth() << " bits but the target '" << tripleSpelled
            << "' addresses " << *ptrBits << "-bit pointers; the inttoptr lowering would leave it "
            << (it.getWidth() < *ptrBits ? "zero-extended" : "truncated");
        ok = false;
      };
      walkScope(root, [&](VolatileLoadOp l) {
        checkAddr(l, l.getAddr().getType(), "device-register address");
      });
      walkScope(root, [&](VolatileStoreOp st) {
        checkAddr(st, st.getAddr().getType(), "device-register address");
      });
      walkScope(root,
                [&](AtomicRMWOp a) { checkAddr(a, a.getAddr().getType(), "object address"); });
      walkScope(root,
                [&](AtomicCASOp a) { checkAddr(a, a.getAddr().getType(), "object address"); });
    }

    // R22/R23: shape-consistency + dtype-compatibility over the gem.* tensor ops (D2 -- the
    // ML/AI-roadmap promotion, the same six-artifact pattern as R19-R21). The op-level verifiers
    // (BCIRDialect.cpp) reject a malformed SINGLE op at parse time; the LAW checks the
    // producer->consumer SEAM no op verifier can see -- the adjacency contract
    // -bcir-fuse-matmul-activation fuses on (R22: the activation epilogue consumes the matmul's
    // full m*n product) and the dtype handover from a conv/attention producer to its activation
    // epilogue (R23). Vacuous for IR with no adjacent gem pair (the non-disturbance invariant).
    // Oracle twins: verify.verify_shape (R22, the gem count seam) + verify.verify_ml_spec
    // (R22/R23, the E3-E6 spec rules).
    walkScope(root, [&](GEMActivationOp act) {
      Operation *prev = act->getPrevNode();
      if (!prev)
        return;
      int64_t extent = 1;
      for (int64_t d : act.getShape()) {
        if (!checkedMulNonnegative(extent, d, extent)) {
          act.emitError("R22: activation shape element count exceeds signed 64-bit range");
          ok = false;
          return;
        }
      }
      if (auto mm = dyn_cast<GEMMatmulOp>(prev)) {
        int64_t matmulExtent;
        if (!checkedMulNonnegative(mm.getM(), mm.getN(), matmulExtent)) {
          mm.emitError("R22: matmul output element count exceeds signed 64-bit range");
          ok = false;
          return;
        }
        if (extent != matmulExtent) {
          act.emitError("R22: gem.activation ")
              << act.getSymName() << " consumes the adjacent gem.matmul @" << mm.getSymName()
              << " but declares a shape extent of " << extent
              << " elements != the matmul's m*n = " << matmulExtent;
          ok = false;
        }
      } else if (auto cv = dyn_cast<GEMConvOp>(prev)) {
        if (cv.getDtype() != act.getDtype()) {
          act.emitError("R23: gem.activation ")
              << act.getSymName() << " consumes the adjacent gem.conv @" << cv.getSymName()
              << " but declares dtype '" << act.getDtype() << "' != the producer's '"
              << cv.getDtype() << "'";
          ok = false;
        }
      } else if (auto at = dyn_cast<GEMAttentionOp>(prev)) {
        if (at.getDtype() != act.getDtype()) {
          act.emitError("R23: gem.activation ")
              << act.getSymName() << " consumes the adjacent gem.attention @" << at.getSymName()
              << " but declares dtype '" << act.getDtype() << "' != the producer's '"
              << at.getDtype() << "'";
          ok = false;
        }
      }
    });

    // R22/R23 over the rung-5 LLM decode chain (open-weight ladder §7.4) -- the SAME adjacency
    // discipline extended to the decoder's stages. embedding -> rmsnorm: the normalizer's rows*dim
    // extent must equal the gather's n_ids*dim (R22) and the dtype must hand over (R23);
    // rope -> attention: the attention's d_k must equal the rope's rotated dim (R22 -- RoPE is
    // applied per head, so a d_k mismatch means the rotation straddled head boundaries) and the
    // dtype must hand over (R23). Vacuous for IR with no adjacent pair (non-disturbance).
    // Oracle twin: frontends/models/decode.py (decoder_layer_reference composes exactly this chain).
    walkScope(root, [&](GEMRMSNormOp rn) {
      Operation *prev = rn->getPrevNode();
      if (!prev)
        return;
      if (auto emb = dyn_cast<GEMEmbeddingOp>(prev)) {
        int64_t normExtent, embeddingExtent;
        if (!checkedMulNonnegative(rn.getRows(), rn.getDim(), normExtent) ||
            !checkedMulNonnegative(emb.getNIds(), emb.getDim(), embeddingExtent)) {
          rn.emitError("R22: decoder seam extent exceeds signed 64-bit range");
          ok = false;
          return;
        }
        if (normExtent != embeddingExtent) {
          rn.emitError("R22: gem.rmsnorm ")
              << rn.getSymName() << " consumes the adjacent gem.embedding @" << emb.getSymName()
              << " but declares an extent of " << normExtent
              << " elements != the gather's n_ids*dim = " << embeddingExtent;
          ok = false;
        }
        if (emb.getDtype() != rn.getDtype()) {
          rn.emitError("R23: gem.rmsnorm ")
              << rn.getSymName() << " consumes the adjacent gem.embedding @" << emb.getSymName()
              << " but declares dtype '" << rn.getDtype() << "' != the producer's '"
              << emb.getDtype() << "'";
          ok = false;
        }
      }
    });
    walkScope(root, [&](GEMAttentionOp at2) {
      Operation *prev = at2->getPrevNode();
      if (!prev)
        return;
      if (auto rp = dyn_cast<GEMRopeOp>(prev)) {
        if (static_cast<int64_t>(at2.getDK()) != static_cast<int64_t>(rp.getDim())) {
          at2.emitError("R22: gem.attention ")
              << at2.getSymName() << " consumes the adjacent gem.rope @" << rp.getSymName()
              << " but declares d_k = " << at2.getDK() << " != the rotated dim = " << rp.getDim();
          ok = false;
        }
        if (rp.getDtype() != at2.getDtype()) {
          at2.emitError("R23: gem.attention ")
              << at2.getSymName() << " consumes the adjacent gem.rope @" << rp.getSymName()
              << " but declares dtype '" << at2.getDtype() << "' != the producer's '"
              << rp.getDtype() << "'";
          ok = false;
        }
      }
    });

    // R22/R23 over the GQA/KV-cache pair (rung 5's remaining ops): rope -> gqa_attention rides
    // the same d_k handover as plain attention; kv_cache -> gqa_attention must agree on the
    // SHARED head geometry (n_kv_heads and d_k -- a cache sized for different heads is exactly
    // the paged-serving lie the seam exists to catch) and the dtype must hand over (R23).
    // Vacuous with no adjacent pair. Oracle twin: decode.py (KVCache feeds the head loop).
    walkScope(root, [&](GEMGqaAttentionOp gq) {
      Operation *prev = gq->getPrevNode();
      if (!prev)
        return;
      if (auto rp = dyn_cast<GEMRopeOp>(prev)) {
        if (static_cast<int64_t>(gq.getDK()) != static_cast<int64_t>(rp.getDim())) {
          gq.emitError("R22: gem.gqa_attention ")
              << gq.getSymName() << " consumes the adjacent gem.rope @" << rp.getSymName()
              << " but declares d_k = " << gq.getDK() << " != the rotated dim = " << rp.getDim();
          ok = false;
        }
        if (rp.getDtype() != gq.getDtype()) {
          gq.emitError("R23: gem.gqa_attention ")
              << gq.getSymName() << " consumes the adjacent gem.rope @" << rp.getSymName()
              << " but declares dtype '" << gq.getDtype() << "' != the producer's '"
              << rp.getDtype() << "'";
          ok = false;
        }
      }
      if (auto kc = dyn_cast<GEMKvCacheOp>(prev)) {
        if (static_cast<int64_t>(gq.getNKvHeads()) != static_cast<int64_t>(kc.getNKvHeads())) {
          gq.emitError("R22: gem.gqa_attention ")
              << gq.getSymName() << " reads the adjacent gem.kv_cache @" << kc.getSymName()
              << " but declares n_kv_heads = " << gq.getNKvHeads() << " != the cache's "
              << kc.getNKvHeads();
          ok = false;
        }
        if (static_cast<int64_t>(gq.getDK()) != static_cast<int64_t>(kc.getDK())) {
          gq.emitError("R22: gem.gqa_attention ")
              << gq.getSymName() << " reads the adjacent gem.kv_cache @" << kc.getSymName()
              << " but declares d_k = " << gq.getDK() << " != the cache's " << kc.getDK();
          ok = false;
        }
        if (kc.getDtype() != gq.getDtype()) {
          gq.emitError("R23: gem.gqa_attention ")
              << gq.getSymName() << " reads the adjacent gem.kv_cache @" << kc.getSymName()
              << " but declares dtype '" << gq.getDtype() << "' != the cache's '" << kc.getDtype()
              << "'";
          ok = false;
        }
      }
    });

    // R22 over the DEVICE-MANIFEST seam (Phase D hardening, D-R4's tiling law on the law
    // rail): a gem.matmul ADJACENT to a bcir.device_manifest submits tiles the hardware can
    // actually schedule -- every tile extent must be a MULTIPLE of the device's native tile
    // (the max over banks: a tile the widest bank cannot slice fragments somewhere). A 15x15
    // tile against a 16-native device is runtime fragmentation, refused at compile time.
    // Vacuous with no adjacent pair (non-disturbance). Oracle twin: check_strided_view.
    walkScope(root, [&](GEMMatmulOp mm) {
      Operation *prev = mm->getPrevNode();
      if (!prev)
        return;
      if (auto dev = dyn_cast<DeviceManifestOp>(prev)) {
        int64_t native = 1;
        for (int64_t t : dev.getNativeTiles())
          native = std::max(native, t);
        if (native <= 1)
          return;
        const int64_t tiles[3] = {static_cast<int64_t>(mm.getTileM()),
                                  static_cast<int64_t>(mm.getTileN()),
                                  static_cast<int64_t>(mm.getTileK())};
        const char *names[3] = {"tile_m", "tile_n", "tile_k"};
        for (int i = 0; i < 3; ++i)
          if (tiles[i] % native != 0) {
            mm.emitError("R22: gem.matmul ")
                << mm.getSymName() << " submits " << names[i] << " = " << tiles[i]
                << " against the adjacent bcir.device_manifest @" << dev.getSymName()
                << " whose native tile is " << native
                << " (runtime fragmentation is a compile-time refusal)";
            ok = false;
          }
      }
    });

    // R11: generation validity -- the pack's tags match the live registry; a mismatch is a
    // stale pack that must rehydrate (patch/repack/replan). Since S0-2 the tags are the
    // per-resource generation vector (below); the maxima judge only a resource-less scope.
    uint64_t regMapGen = 0, regDataGen = 0;
    bool anyResources = !resourceByName.empty();
    for (auto &it : resourceByName) {
      regMapGen = std::max(regMapGen, it.second.getMapGen());
      regDataGen = std::max(regDataGen, it.second.getDataGen());
    }
    walkScope(root, [&](GEMStreamPackOp sp) {
      if (!planByName.count(sp.getSourcePlan())) {
        sp.emitError("R10: stream pack source plan @") << sp.getSourcePlan() << " does not resolve";
        ok = false;
      }
      if (sp.getPipelineDepth() < 1) {
        sp.emitError("R10: invalid pipeline_depth (must be >= 1)");
        ok = false;
      }
      if (sp.getTopoGen() < 1) {
        sp.emitError("R11: invalid topo_gen (must be >= 1)");
        ok = false;
      }
      // R11 per resource (S0-2, StreamPack v4): the header tags are the registry's MAXIMA
      // and nothing more -- a resource that moved while another still held the maximum,
      // and a resource declared after hydration, were invisible to them. The pack carries
      // the per-resource vector it was hydrated from; every entry must match the scope's
      // registry exactly and every declared resource must have an entry. A pack without a
      // vector in a scope that declares resources is refused, never judged by its maxima
      // (the oracle's verify_pack and the C twin's bcir_sp_check_generation_vector apply
      // the same rule); only a scope with no resources is judged by the maxima (0).
      auto gens = sp.getGenerations();
      if (!anyResources) {
        if (sp.getMapGen() != regMapGen) {
          sp.emitError("R11: stale StreamPack: map_gen ")
              << sp.getMapGen() << " != registry " << regMapGen << " (rehydrate: repack)";
          ok = false;
        }
        if (sp.getDataGen() != regDataGen) {
          sp.emitError("R11: stale StreamPack: data_gen ")
              << sp.getDataGen() << " != registry " << regDataGen << " (rehydrate: replan)";
          ok = false;
        }
        return;
      }
      if (!gens || gens->empty()) {
        sp.emitError("R11: stale StreamPack: no per-resource generation vector for a registry of ")
            << resourceByName.size()
            << " resource(s) (a v1-v3 artifact: the maxima alone cannot see a resource that "
               "moved under them; rehydrate: repack)";
        ok = false;
        return;
      }
      ArrayRef<int64_t> v = *gens;
      llvm::DenseSet<uint32_t> named;
      for (size_t i = 0; i + 2 < v.size(); i += 3) {
        uint32_t rid = static_cast<uint32_t>(v[i]);
        named.insert(rid);
        auto it = rids.find(rid);
        if (it == rids.end()) {
          sp.emitError("R11: stale StreamPack: generation vector names rid ")
              << rid << ", which the registry does not declare (rehydrate: repack)";
          ok = false;
          continue;
        }
        ResourceOp r = it->second;
        if (static_cast<int64_t>(r.getMapGen()) != v[i + 1]) {
          sp.emitError("R11: stale StreamPack: resource @")
              << r.getSymName() << " (rid " << rid << ") map_gen " << v[i + 1] << " != registry "
              << r.getMapGen() << " (rehydrate: repack)";
          ok = false;
        }
        if (static_cast<int64_t>(r.getDataGen()) != v[i + 2]) {
          sp.emitError("R11: stale StreamPack: resource @")
              << r.getSymName() << " (rid " << rid << ") data_gen " << v[i + 2] << " != registry "
              << r.getDataGen() << " (rehydrate: replan)";
          ok = false;
        }
      }
      walkScope(root, [&](ResourceOp r) {
        if (!named.count(r.getRid())) {
          sp.emitError("R11: stale StreamPack: resource @")
              << r.getSymName() << " (rid " << r.getRid()
              << ") was declared after hydration (no generation vector entry; rehydrate: "
                 "repack)";
          ok = false;
        }
      });
    });

    // R12: lowering legality -- a lowering contract preserves the BCIR
    // semantic (lane is the contract's own field; bounds/hazard/precision must
    // be named) or carries an explicit discharge attribute.
    walkScope(root, [&](TargetLowerContractOp lc) {
      StringRef p = lc.getPreserves();
      bool preserved = p.contains("bounds") && p.contains("hazard") && p.contains("precision");
      if (!preserved && !lc->hasAttr("discharge")) {
        lc.emitError("R12: lowering contract ")
            << lc.getSymName()
            << " must preserve bounds/hazard/precision or carry an explicit "
               "discharge";
        ok = false;
      }
      // MOPC objective-support refinement (mapping.py::dropped): under the identity
      // dim-map, every nonzero source objective dimension must remain nonzero in the
      // target (f(Supp(J)) subseteq Supp(J')) unless this contract discharges it. A
      // lowering may rescale/sharpen/fuse a cost dimension but not silently drop one.
      if (auto srcOpt = lc.getSourceSupport()) {
        ArrayRef<int64_t> tgt = lc.getTargetSupport().value_or(ArrayRef<int64_t>{});
        ArrayRef<int64_t> dis = lc.getDischarges().value_or(ArrayRef<int64_t>{});
        auto has = [](ArrayRef<int64_t> s, int64_t d) {
          return std::find(s.begin(), s.end(), d) != s.end();
        };
        for (int64_t d : *srcOpt)
          if (!has(dis, d) && !has(tgt, d)) {
            lc.emitError("R12: lowering contract ")
                << lc.getSymName() << " drops objective dimension " << d
                << " (in Supp(J) but not Supp(J'), with no discharge)";
            ok = false;
          }
      }
    });

    // ------------------------------------------------------------------------
    // R24: ASN.1 / X.690 encoding-rule legality.
    //
    // The law-rail half of the ASN.1 interop profile (LangRef §17,
    // docs/BCIR_ASN1_X690_ABI.md). Oracle twin: bcir/asn1/schema.py + der.py.
    //
    // These are the schema faults that are decidable STATICALLY -- without any value
    // ever being encoded. That is the whole reason they belong here rather than in the
    // oracle: a SET whose components share a tag is undecodable no matter what values
    // it later carries, and X.680 says so about the type, not about an encoding of it.
    //
    // Vacuous for IR with no bcir.asn1.* operation (the non-disturbance invariant that
    // R14-R23 also hold to).
    walkScope(root, [&](Asn1ModuleOp m) {
      // The law is CANONICALITY, not "DER". BCIR digests and replays what it emits, so
      // the octets must be a function of the abstract value; otherwise the sender picks
      // the digest by picking a spelling. DER is the X.690 member of that set, and
      // CANONICAL-PER, COER, CXER and BCIR's canonical JER profile are the others -- so
      // the rule generalizes across every family the repository speaks WITHOUT being
      // weakened, and without R24 having to enumerate anything.
      //
      // `cer` still fails, and its name is the trap: X.690 9.1 makes the indefinite
      // length form mandatory for constructed CER encodings, so a CER artifact is not
      // byte-stable however canonically it chose among BER's options.
      if (!isCanonicalAsn1Rules(m.getRules())) {
        m.emitError("R24: ASN.1 module ")
            << m.getSymName() << " declares encoding rules " << stringifyAsn1Rules(m.getRules())
            << " (" << asn1FamilyOf(m.getRules())
            << "), which is not canonical; BCIR emits only a transfer syntax whose "
               "octets are a function of the abstract value, because it digests what "
               "it emits";
        ok = false;
      }
      // X.690 8.19.4 NOTE: the root has the arcs 0, 1 and 2, and under 0 and 1 the
      // second component is 0..39 (that is what makes the X*40 + Y packing
      // invertible).
      ArrayRef<int64_t> oid = m.getOid();
      if (oid.size() < 2) {
        m.emitError("R24: ASN.1 module ")
            << m.getSymName() << " object identifier needs at least two components";
        ok = false;
      } else {
        if (oid[0] < 0 || oid[0] > 2) {
          m.emitError("R24: ASN.1 module ") << m.getSymName() << " object identifier root arc "
                                            << oid[0] << " is not 0, 1 or 2 (X.690 8.19.4)";
          ok = false;
        } else if (oid[0] < 2 && (oid[1] < 0 || oid[1] >= 40)) {
          m.emitError("R24: ASN.1 module ")
              << m.getSymName() << " object identifier second arc " << oid[1]
              << " must be 0..39 under root arc " << oid[0] << " (X.690 8.19.4)";
          ok = false;
        }
        for (int64_t arc : oid)
          if (arc < 0) {
            m.emitError("R24: ASN.1 module ")
                << m.getSymName() << " object identifier arc " << arc << " is negative";
            ok = false;
            break;
          }
      }
    });

    walkScope(root, [&](Asn1TypeOp t) {
      StringRef kind = t.getKind();
      bool isPrimitive = kind == "primitive";
      bool isOf = kind == "sequence_of" || kind == "set_of";
      bool isStructured = kind == "sequence" || kind == "set" || kind == "choice";
      if (!isPrimitive && !isOf && !isStructured) {
        t.emitError("R24: ASN.1 type ")
            << t.getSymName() << " has unknown kind '" << kind
            << "' (primitive | sequence | sequence_of | set | set_of | choice)";
        ok = false;
        return;
      }
      // A universal tag number is meaningful for exactly one kind, both ways round:
      // a primitive without one is unencodable, and a constructor with one is naming
      // a tag it does not own.
      if (isPrimitive && !t.getUniversal()) {
        t.emitError("R24: ASN.1 type ")
            << t.getSymName() << " is primitive but names no universal tag number";
        ok = false;
      }
      if (!isPrimitive && t.getUniversal()) {
        t.emitError("R24: ASN.1 type ")
            << t.getSymName() << " has kind '" << kind << "' but names a universal tag number";
        ok = false;
      }
      // An X.680 clause 51 constraint whose lower bound exceeds its upper bound permits
      // NO VALUE AT ALL. That is a static fault of the same kind as two components
      // sharing a tag: every use of the type is dead, because nothing can be encoded
      // through it. The bounds here are already EFFECTIVE (X.696 8.2.7/8.2.8), so the
      // set arithmetic has been reduced and an extensible constraint has correctly
      // reported no bounds -- this check never fires on a type that is merely extensible.
      // The bounds are read as SIGNED. ODS `I64Attr` accessors hand back an unsigned
      // value, so a negative bound arrives as a huge positive one: `-1` becomes 2^64-1,
      // a `< 0` test can never fire, and the emptiness comparison reports nonsense. A
      // value constraint is legitimately negative (`INTEGER (-128..127)`), so this is not
      // a theoretical concern.
      const auto lowValue = [](std::optional<uint64_t> raw) { return static_cast<int64_t>(*raw); };
      if (t.getConstraintLow() && t.getConstraintHigh() &&
          lowValue(t.getConstraintLow()) > lowValue(t.getConstraintHigh())) {
        t.emitError("R24: ASN.1 type ")
            << t.getSymName() << " has an empty value constraint ("
            << lowValue(t.getConstraintLow()) << ".." << lowValue(t.getConstraintHigh())
            << "); no value of the type can be encoded (X.680 49)";
        ok = false;
      }
      // A negative SIZE is checked BEFORE emptiness so the diagnostic names the real
      // fault: a length cannot be negative whatever the upper bound says.
      if (t.getSizeLow() && lowValue(t.getSizeLow()) < 0) {
        t.emitError("R24: ASN.1 type ")
            << t.getSymName() << " has a negative SIZE lower bound (" << lowValue(t.getSizeLow())
            << "); a length cannot be negative (X.680 51.5)";
        ok = false;
      } else if (t.getSizeLow() && t.getSizeHigh() &&
                 lowValue(t.getSizeLow()) > lowValue(t.getSizeHigh())) {
        t.emitError("R24: ASN.1 type ")
            << t.getSymName() << " has an empty SIZE constraint (" << lowValue(t.getSizeLow())
            << ".." << lowValue(t.getSizeHigh())
            << "); no value of the type can be encoded (X.680 51.5)";
        ok = false;
      }
      if (t.getUniversal()) {
        int64_t u = *t.getUniversal();
        // X.680 Table 1: 0 is the encoding rules' own (end-of-contents), 15 is
        // reserved for future editions, and 37+ for addenda. A conforming sender
        // never emits one, so accepting one would silently admit garbage.
        if (u < 1 || u == 15 || u > 36) {
          t.emitError("R24: ASN.1 type ")
              << t.getSymName() << " names reserved universal tag number " << u
              << " (X.680 Table 1: 0, 15 and 37+ are reserved)";
          ok = false;
        }
      }
      if (isOf && !t.getElement()) {
        t.emitError("R24: ASN.1 type ")
            << t.getSymName() << " has kind '" << kind << "' but names no element type";
        ok = false;
      }
      if (!isOf && t.getElement()) {
        t.emitError("R24: ASN.1 type ")
            << t.getSymName() << " has kind '" << kind << "' but names an element type";
        ok = false;
      }

      // Component-level laws, and the distinct-tag rule that is the reason this law
      // exists at all.
      llvm::DenseMap<int64_t, StringRef> byTag;
      bool sawUntagged = false;
      t.walk([&](Asn1ComponentOp c) {
        // X.680 25.5: OPTIONAL and DEFAULT are alternatives -- a DEFAULT already makes
        // the component omissible, so carrying both is a contradiction, not a
        // reinforcement.
        if (c.getOptional() && c.getHasDefault()) {
          c.emitError("R24: ASN.1 component ")
              << c.getName() << " is both OPTIONAL and DEFAULT (X.680 25.5)";
          ok = false;
        }
        // X.690 11.5 requires a DER encoder to omit a component equal to its DEFAULT.
        // It cannot do that without the value, so declaring DEFAULT without one makes
        // the type unencodable under DER.
        if (c.getHasDefault() && !c.getDefaultValue()) {
          c.emitError("R24: ASN.1 component ")
              << c.getName()
              << " declares DEFAULT but carries no value; X.690 11.5 requires the "
                 "encoder to compare against it";
          ok = false;
        }
        if (!c.getHasDefault() && c.getDefaultValue()) {
          c.emitError("R24: ASN.1 component ")
              << c.getName() << " carries a DEFAULT value but is not DEFAULT";
          ok = false;
        }
        if (c.getTagging() && !c.getTag()) {
          c.emitError("R24: ASN.1 component ")
              << c.getName() << " states a tagging mode but carries no tag";
          ok = false;
        }
        if (c.getTag()) {
          int64_t tag = *c.getTag();
          if (tag < 0) {
            c.emitError("R24: ASN.1 component ")
                << c.getName() << " has negative tag number " << tag;
            ok = false;
          }
          // X.680 24.4 (SEQUENCE) / 25.3 (SET) / 29.3 (CHOICE): the tags of the
          // components shall be distinct. Without that a decoder cannot tell which
          // component it is looking at -- the type is undecodable as written, for
          // every value it could ever hold.
          auto [it, inserted] = byTag.try_emplace(tag, c.getName());
          if (!inserted) {
            c.emitError("R24: ASN.1 type ")
                << t.getSymName() << " components " << it->second << " and " << c.getName()
                << " share tag [" << tag
                << "] (X.680 24.4/25.3/29.3: component tags shall be distinct)";
            ok = false;
          }
        } else {
          sawUntagged = true;
        }
      });
      // A SET is order-free on the wire (X.690 8.11.2), so its components are told
      // apart by tag alone; an untagged one among tagged siblings is ambiguous in a
      // way the SEQUENCE case (which has position to fall back on) is not.
      if (kind == "set" && sawUntagged && !byTag.empty()) {
        t.emitError("R24: ASN.1 SET ")
            << t.getSymName()
            << " mixes tagged and untagged components; a set is order-free on the "
               "wire (X.690 8.11.2) so every component needs a distinct tag";
        ok = false;
      }
    });

    walkScope(root, [&](Asn1EncodeOp e) {
      if (!isCanonicalAsn1Rules(e.getRules())) {
        e.emitError("R24: ASN.1 encode ")
            << e.getSymName() << " declares encoding rules " << stringifyAsn1Rules(e.getRules())
            << " (" << asn1FamilyOf(e.getRules())
            << "), which is not canonical; BCIR emits only a transfer syntax whose "
               "octets are a function of the abstract value";
        ok = false;
      }
    });

    walkScope(root, [&](Asn1DecodeOp d) {
      // Decoding is the permissive half BY DESIGN -- `ber`, `jer` and `oer` here are
      // correct rather than defects, and that is the whole interoperability half of the
      // profile. Only a self-contradicting declaration is a fault.
      //
      // The old form of this law tested `strict_der && rules == ber` and so had two
      // holes: `strict_der` with `cer` passed, though CER is exactly as un-byte-stable
      // as BER, and `strict_der` with a non-X.690 syntax passed, though "strict DER" is
      // a category error about a PER or JER decoder. Both are closed below.
      bool strict = d.getStrictDer() || d.getStrictCanonical();
      if (strict && !isCanonicalAsn1Rules(d.getRules())) {
        d.emitError("R24: ASN.1 decode ")
            << d.getSymName() << " is marked "
            << (d.getStrictDer() ? "strict_der" : "strict_canonical") << " but declares it accepts "
            << stringifyAsn1Rules(d.getRules()) << ", which is not a canonical transfer syntax";
        ok = false;
      }
      if (d.getStrictDer() && asn1FamilyOf(d.getRules()) != "X.690") {
        d.emitError("R24: ASN.1 decode ")
            << d.getSymName() << " is marked strict_der but declares the "
            << asn1FamilyOf(d.getRules()) << " syntax " << stringifyAsn1Rules(d.getRules())
            << "; strict_der names X.690's own canonical form, so use strict_canonical "
               "for another family";
        ok = false;
      }
    });

    walkScope(root, [&](Asn1TranscodeOp t) {
      // A transcode is the operation the selection harness performs: one abstract value,
      // two transfer syntaxes. Its INPUT may be anything a peer can write -- that is the
      // point of transcoding -- but its OUTPUT is emitted by BCIR and so falls under the
      // same canonicality law as an encode.
      if (!isCanonicalAsn1Rules(t.getTo())) {
        t.emitError("R24: ASN.1 transcode ")
            << t.getSymName() << " targets " << stringifyAsn1Rules(t.getTo()) << " ("
            << asn1FamilyOf(t.getTo()) << "), which is not canonical; a transcode EMITS its target";
        ok = false;
      }
      // Transcoding a syntax to itself is not a transcode. It reads as one in a pass
      // pipeline and does nothing, which is the kind of no-op that hides a wrong
      // attribute rather than announcing it.
      if (t.getFrom() == t.getTo()) {
        t.emitError("R24: ASN.1 transcode ")
            << t.getSymName() << " has the same source and target syntax "
            << stringifyAsn1Rules(t.getFrom());
        ok = false;
      }
      // The abstract values have to be comparable for a transcode to mean anything, and
      // X.697 7.2.2 is why this is not automatic: JER cannot see an integer's value
      // constraint or a string's SIZE, so a JER-to-binary transcode can produce a value
      // the target's constrained encoding has no room for. Naming the source and target
      // type separately would let the IR claim a correspondence it cannot have; one
      // `type` is the honest surface, and R24 enforces that the projection is of ONE
      // named type.
      if (t.getPreserveValue() && !isCanonicalAsn1Rules(t.getFrom())) {
        t.emitError("R24: ASN.1 transcode ")
            << t.getSymName() << " claims preserve_value but reads "
            << stringifyAsn1Rules(t.getFrom())
            << ", which admits more than one encoding of a value; a value-preserving "
               "transcode must read a canonical syntax or it cannot be replayed";
        ok = false;
      }
    });

    walkScope(root, [&](Asn1ProjectionOp p) {
      // A projection that replaced a frozen format would invalidate every digest and
      // provenance manifest taken over the native octets, so the IR refuses to
      // express one at all.
      if (!p.getAdditive()) {
        p.emitError("R24: ASN.1 projection ")
            << p.getSymName() << " of " << p.getNative()
            << " is not marked additive; an ASN.1 projection is a SECOND transfer "
               "syntax, never a replacement for a frozen wire format";
        ok = false;
      }
    });

    // ------------------------------------------------------------------------
    // R25: X.692 ECN encoding-definition legality.
    //
    // Oracle twin: X.692's codec, bcir/asn1/ecn_defined.py over ecn_notation.py, with
    // ecn_spec.py and ecn_plan.py for what is decided of a whole specification. Same posture
    // as R24 and the same reason for it, sharpened by what ECN is: an encoding definition
    // module is written once and applied to many types, so a fault that only fires on the
    // right value can sit in one for a long time. Every check below is a statement about the
    // SPECIFICATION, decidable with no value in hand.
    //
    // Vacuous for IR with no bcir.ecn.* operation.
    walkScope(root, [&](EcnModuleOp m) {
      // 9.5.2: a set has one object of a class at most, and so there is one answer to which
      // object encodes a class. Two objects for one class do not make a stricter
      // specification, they make an undefined one.
      llvm::StringMap<StringRef> objectForClass;
      llvm::StringMap<StringRef> classBase;
      m.walk([&](EcnClassOp c) { classBase[c.getSymName()] = c.getBase(); });
      m.walk([&](EcnObjectOp o) {
        StringRef cls = o.getEncodingClass();
        auto it = objectForClass.find(cls);
        if (it != objectForClass.end()) {
          o.emitError("R25: ECN object ")
              << o.getSymName() << " and " << it->second << " both realize " << cls
              << "; X.692 9.5.2 permits an encoding object set at most one object per "
                 "encoding class. Assign a class per field (clause 11's "
                 "`#Version ::= #INT`) when two fields encode differently";
          ok = false;
        } else {
          objectForClass[cls] = o.getSymName();
        }
      });
      // A class assignment chain that loops names no category, so no object could
      // realize it and nothing downstream could pick an encoder.
      //
      // Reported ONCE per module rather than once per participating class: every member of
      // a cycle is on the same cycle, so N diagnostics would describe one fault N times --
      // and a -verify-diagnostics fixture cannot spell "one error per class in a cycle whose
      // length the test does not control".
      llvm::SmallVector<StringRef, 4> cyclic;
      for (auto &entry : classBase) {
        llvm::StringSet<> seen;
        StringRef current = entry.getKey();
        while (true) {
          auto it = classBase.find(current);
          if (it == classBase.end())
            break; // resolved to a built-in, or to a name this module does not assign
          if (!seen.insert(current).second) {
            cyclic.push_back(entry.getKey());
            break;
          }
          current = it->second;
        }
      }
      if (!cyclic.empty()) {
        std::sort(cyclic.begin(), cyclic.end());
        std::string names;
        for (StringRef name : cyclic) {
          if (!names.empty())
            names += ", ";
          names += name.str();
        }
        m.emitError("R25: the ECN class assignment for ")
            << names << " is circular; a class that is its own base names no encoding "
            << "category, so no object could realize it";
        ok = false;
      }
      // 22.9.2.1 and 22.9.2.3, the two handle rules that are about an ECN SPECIFICATION and
      // not about any one object -- so no object-local check could ever reach them, and the
      // oracle only sees them when two objects meet in one construction.
      //
      // 22.9.2.1: a handle's name stands for one set of bit positions in the whole
      // specification.
      // 22.9.2.3: the objects that exhibit one handle either all align to one unit or do not
      // align at all, since a decoder goes to the aligned position first and reads the handle
      // there. No pre-alignment and an alignment to `bit` are one case here: 22.2.1.1's
      // default unit is `bit`, and aligning to one bit inserts nothing.
      //
      // 22.9.1.9 lives here too, and for a related reason: `tag:any` is for objects of the
      // tag category alone, and which category an object's class belongs to is a fact about
      // the CLASS ASSIGNMENTS, not about the object. A class assigned from a class assigned
      // from #TAG is still a tag class.
      auto resolvesToTag = [&](StringRef cls) {
        llvm::StringSet<> seen;
        StringRef current = cls;
        while (seen.insert(current).second) {
          auto it = classBase.find(current);
          if (it == classBase.end())
            return current == "#TAG"; // a built-in, or a name this module does not assign
          current = it->second;
        }
        return false; // circular; already reported above
      };
      llvm::StringMap<std::pair<llvm::SmallVector<int64_t, 8>, StringRef>> handlePositions;
      llvm::StringMap<std::pair<int64_t, StringRef>> handleAlignment;
      m.walk([&](EcnObjectOp o) {
        if (o.getHandleValueKind().has_value() &&
            *o.getHandleValueKind() == EcnHandleValueKind::TagAny &&
            !resolvesToTag(o.getEncodingClass())) {
          o.emitError("R25: ECN object ")
              << o.getSymName() << " states the handle value set `tag:any` for "
              << o.getEncodingClass() << "; X.692 22.9.1.9 admits it only for an "
              << "encoding object of the #TAG class, whose tag number determines the value";
          ok = false;
        }
        auto named = o.getExhibitedHandle();
        if (!named)
          return;
        llvm::SmallVector<int64_t, 8> positions;
        if (auto stated = o.getHandlePositions())
          positions.assign(stated->begin(), stated->end());
        std::sort(positions.begin(), positions.end());
        auto seen = handlePositions.find(*named);
        if (seen != handlePositions.end() && seen->second.first != positions) {
          o.emitError("R25: ECN object ")
              << o.getSymName() << " gives the identification handle " << *named
              << " different bit positions from " << seen->second.second
              << "; X.692 22.9.2.1 requires all handles of one name to specify the same set";
          ok = false;
        } else if (seen == handlePositions.end()) {
          handlePositions[*named] = {positions, o.getSymName()};
        }
        int64_t unit = o.getAlignUnit().value_or(1);
        if (unit == 0)
          unit = 1;
        auto aligned = handleAlignment.find(*named);
        if (aligned != handleAlignment.end() && aligned->second.first != unit) {
          o.emitError("R25: ECN object ")
              << o.getSymName() << " aligns to " << unit << " where " << aligned->second.second
              << " aligns to " << aligned->second.first << ", and both exhibit " << *named
              << "; X.692 22.9.2.3 requires one pre-alignment unit per handle so a decoder "
              << "can reach the handle's position";
          ok = false;
        } else if (aligned == handleAlignment.end()) {
          handleAlignment[*named] = {unit, o.getSymName()};
        }
      });
    });

    walkScope(root, [&](EcnParameterizedOp p) {
      // Annex C.1 pairs every dummy parameter with the governor its kind requires, and the
      // pairing is a closed table: an encoding class takes none, a value / value set /
      // ordered value list takes an EncodingClassFieldType, an identifier takes a REFERENCE,
      // and an object / ordered object list / object set takes a
      // DefinedOrBuiltinEncodingClass. A dummy governed by anything else names a parameter no
      // actual could ever satisfy, which is decidable from the operation alone.
      static const llvm::StringMap<llvm::StringRef> required = {
          {"encoding-class", ""},
          {"value", "EncodingClassFieldType"},
          {"value-set", "EncodingClassFieldType"},
          {"ordered-value-list", "EncodingClassFieldType"},
          {"identifier", "REFERENCE"},
          {"encoding-object", "DefinedOrBuiltinEncodingClass"},
          {"ordered-encoding-object-list", "DefinedOrBuiltinEncodingClass"},
          // C.1 governs an object SET with the reserved word #ENCODINGS (18.1.2), not with a
          // class: a set is not an object of some class. This row said
          // DefinedOrBuiltinEncodingClass until the parity test read both tables and found
          // them disagreeing on exactly this entry.
          {"encoding-object-set", "#ENCODINGS"},
      };
      auto dummies = p.getDummies();
      auto kinds = p.getParameterKinds();
      auto governors = p.getGovernors();
      // C.1's ParameterList is POSITIONAL -- an actual is matched to a dummy by position --
      // so three lists of different lengths do not describe a parameter list at all.
      if (dummies.size() != kinds.size() || dummies.size() != governors.size()) {
        p.emitError("R25: ")
            << p.getSymName() << " has " << dummies.size() << " dummies, " << kinds.size()
            << " kinds and " << governors.size() << " governors; Annex C.1's ParameterList "
            << "is positional, so the three lists describe one parameter each or nothing";
        ok = false;
        return;
      }
      llvm::StringSet<> seen;
      for (size_t i = 0; i < dummies.size(); ++i) {
        auto dummy = llvm::cast<StringAttr>(dummies[i]).getValue();
        auto kind = llvm::cast<StringAttr>(kinds[i]).getValue();
        auto governor = llvm::cast<StringAttr>(governors[i]).getValue();
        if (!seen.insert(dummy).second) {
          p.emitError("R25: ") << p.getSymName() << " declares the dummy " << dummy
                               << " twice; X.683 9.7 instantiates by substituting for a "
                               << "dummy, and a name that means two of them substitutes "
                               << "unpredictably";
          ok = false;
        }
        auto found = required.find(kind);
        if (found == required.end()) {
          p.emitError("R25: ") << p.getSymName() << "'s dummy " << dummy << " has kind " << kind
                               << ", which is none of Annex C.1's eight";
          ok = false;
          continue;
        }
        if (found->second != governor) {
          p.emitError("R25: ") << p.getSymName() << "'s dummy " << dummy << " is a " << kind
                               << " and Annex C.1 governs that with "
                               << (found->second.empty() ? "nothing" : found->second) << ", not "
                               << (governor.empty() ? "nothing" : governor)
                               << "; no actual parameter could satisfy it";
          ok = false;
        }
      }
    });

    walkScope(root, [&](EcnStructureOp s) {
      // 16.3.1's NamedField identifies a field within its structure, and every clause 22
      // REFERENCE names one. Two fields with one name make every such reference
      // ambiguous, which is the same family of fault as two components sharing a tag.
      llvm::StringSet<> names;
      s.walk([&](EcnFieldOp f) {
        if (!names.insert(f.getName()).second) {
          f.emitError("R25: the ECN structure ")
              << s.getSymName() << " names the field " << f.getName() << " twice; a "
              << "clause 22 REFERENCE to it would name two fields";
          ok = false;
        }
      });
    });

    walkScope(root, [&](EcnObjectOp o) {
      // 22.2.2.2: an ALIGNED TO ANY needs a START-POINTER beside it. Nothing else can tell a
      // decoder how many bits an encoder chose to insert.
      if (o.getAlignAny() && !o.getStartPointer()) {
        o.emitError("R25: ECN object ")
            << o.getSymName() << " specifies ALIGNED TO ANY without a START-POINTER; "
            << "X.692 22.2.2.2 requires one, because the number of inserted bits is the "
            << "encoder's choice and only the start pointer records it";
        ok = false;
      }
      // 21.3.4 and 21.3.5 need a REFERENCE to the field carrying the length; 21.3.6's
      // `container` needs one too, or OUTER. So a determination with no reference names no
      // field at all.
      if (o.getSpaceDetermination().has_value() != o.getSpaceReference().has_value()) {
        o.emitError("R25: ECN object ")
            << o.getSymName()
            << " states an encoding-space determination without a USING reference, or a "
            << "reference with no determination; X.692 21.3.4/21.3.5 require both";
        ok = false;
      }
      // 22.8.2.2: USING stands exactly where DETERMINED BY is not `not-needed`, so each
      // without the other is a fault.
      if (o.getUnusedDetermination().has_value()) {
        bool notNeeded = *o.getUnusedDetermination() == EcnUnusedBits::NotNeeded;
        if (notNeeded == o.getUnusedReference().has_value()) {
          o.emitError("R25: ECN object ")
              << o.getSymName() << " sets UNUSED BITS DETERMINED BY "
              << stringifyEcnUnusedBits(*o.getUnusedDetermination())
              << (notNeeded ? " with a USING reference" : " with no USING reference")
              << "; X.692 22.8.2.2 requires USING if and only if the determination is "
              << "not `not-needed`";
          ok = false;
        }
        // 22.8.2.3 and 22.8.2.5 confine each transform list to one determination. A list
        // on the wrong one never runs, which reads as though it did.
        if (o.getUnusedEncoderTransforms() &&
            *o.getUnusedDetermination() != EcnUnusedBits::FieldToBeSet) {
          o.emitError("R25: ECN object ")
              << o.getSymName() << " gives UNUSED BITS ENCODER-TRANSFORMS to "
              << stringifyEcnUnusedBits(*o.getUnusedDetermination())
              << "; X.692 22.8.2.3 permits them only with `field-to-be-set`";
          ok = false;
        }
        if (o.getUnusedDecoderTransforms() &&
            *o.getUnusedDetermination() != EcnUnusedBits::FieldToBeUsed) {
          o.emitError("R25: ECN object ")
              << o.getSymName() << " gives UNUSED BITS DECODER-TRANSFORMS to "
              << stringifyEcnUnusedBits(*o.getUnusedDetermination())
              << "; X.692 22.8.2.5 permits them only with `field-to-be-used`";
          ok = false;
        }
      }
      // MULTIPLE OF is a number of bits or, of a repetition space, `repetitions`: one of them.
      if (o.getSpaceUnitRepetitions() && o.getSpaceUnit()) {
        o.emitError("R25: ECN object ")
            << o.getSymName() << " gives MULTIPLE OF both a number of bits and "
            << "`repetitions`; X.692 23.13 and 23.14 give a repetition space one or the other";
        ok = false;
      }
      // 22.12.2.2, 22.12.2.3 and 21.14.5, all about the unit the reversal divides the space
      // into: a number of bits, or the repetitions.
      if (o.getReversal().has_value() && *o.getReversal() != EcnReversal::NoReversal) {
        bool repetitions = o.getSpaceUnitRepetitions();
        bool halves = *o.getReversal() == EcnReversal::ReverseHalfUnits ||
                      *o.getReversal() == EcnReversal::ReverseBitsInHalfUnits;
        int64_t unit = o.getSpaceUnit().value_or(1);
        if (!repetitions && unit <= 1) {
          o.emitError("R25: ECN object ")
              << o.getSymName() << " sets BIT-REVERSAL over a " << unit
              << "-bit unit; X.692 22.12.2.3 forbids it unless MULTIPLE OF is `repetitions` "
              << "or greater than one bit, since reversing one bit is the identity";
          ok = false;
        } else if (halves && repetitions) {
          o.emitError("R25: ECN object ")
              << o.getSymName() << " sets " << stringifyEcnReversal(*o.getReversal())
              << " over repetitions; X.692 22.12.2.2 needs MULTIPLE OF an even number of "
              << "bits for it, which `repetitions` is not";
          ok = false;
        } else if (halves && (unit % 2) != 0) {
          o.emitError("R25: ECN object ")
              << o.getSymName() << " sets " << stringifyEcnReversal(*o.getReversal())
              << " over an odd " << unit
              << "-bit unit; X.692 21.14.5 needs an even Unit, because an odd one has no "
              << "half";
          ok = false;
        }
      }
      // 22.1.2.8, which relates the action, the head-end insertion and ENCODED BY.
      if (o.getReplace().has_value()) {
        if (*o.getReplace() == EcnReplace::Structure) {
          if (o.getHeadEnd()) {
            o.emitError("R25: ECN object ")
                << o.getSymName() << " has both REPLACE STRUCTURE and INSERT AT HEAD; "
                << "X.692 22.1.2.8 forbids the combination";
            ok = false;
          }
          if (!o.getReplacementObject()) {
            o.emitError("R25: ECN object ")
                << o.getSymName() << " has REPLACE STRUCTURE with no ENCODED BY; X.692 "
                << "22.1.2.8 requires one";
            ok = false;
          }
        }
        if (!o.getReplacementStructure()) {
          o.emitError("R25: ECN object ")
              << o.getSymName() << " sets REPLACE with no WITH structure";
          ok = false;
        }
        // An object that replaces the whole structure says nothing else. Each category that
        // has REPLACE STRUCTURE states it (23.1.2.2, 23.5.2.2, 23.8.2.2, 23.10.3.2, 23.11.2.2,
        // 23.12.2.3, 23.14.2.3, 23.15.2.2; 23.3.2.2 and 23.7.2.5 of their one REPLACE, which
        // is that one). None says it of the actions that replace components, which leave the
        // structure's own encoding to be specified.
        if (*o.getReplace() == EcnReplace::Structure &&
            (o.getAlignUnit() || o.getStartPointer() || o.getSpaceSize() ||
             o.getUnusedDetermination().has_value() || o.getReversal().has_value())) {
          o.emitError("R25: ECN object ")
              << o.getSymName() << " sets REPLACE STRUCTURE and another encoding property "
              << "group; X.692 states in each category that has it (23.1.2.2, 23.3.2.2, "
              << "23.5.2.2, 23.7.2.5, 23.12.2.3) that no other group shall be set then";
          ok = false;
        }
      }
      // 23.7.2.4: IF, IF-ALL and ELSE exclude one another.
      bool hasConditions = false;
      o.walk([&](EcnConditionOp) { hasConditions = true; });
      if (hasConditions && o.getUnconditional()) {
        o.emitError("R25: ECN object ")
            << o.getSymName() << " has both a condition and ELSE; X.692 23.7.2.4 permits "
            << "at most one of IF, IF-ALL and ELSE";
        ok = false;
      }
      // 23.7.2.7: `subtract:lower-bound` needs a condition that leaves only classes with a
      // lower bound. Four of 21.11.4's five shapes guarantee one, and `test-lower-bound`
      // does by construction -- a bound that does not exist compares against nothing.
      // `unbounded-or-no-lower-bound` is precisely the one that does not.
      if (o.getSubtractsLowerBound()) {
        bool guaranteed = false;
        o.walk([&](EcnConditionOp c) {
          switch (c.getCondition()) {
          case EcnRangeCondition::SemiBoundedWithNegatives:
          case EcnRangeCondition::BoundedWithNegatives:
          case EcnRangeCondition::SemiBoundedWithoutNegatives:
          case EcnRangeCondition::BoundedWithoutNegatives:
          case EcnRangeCondition::TestLowerBound:
            guaranteed = true;
            break;
          default:
            break;
          }
        });
        if (!guaranteed) {
          o.emitError("R25: ECN object ")
              << o.getSymName() << " applies the INT-TO-INT transform "
              << "`subtract:lower-bound` under no condition guaranteeing a lower bound; "
              << "X.692 23.7.2.7 permits it only under an IF or IF-ALL that leaves "
              << "classes with one";
          ok = false;
        }
      }
      // 22.9.1.6: the positions in AT are a SET. A repeated position would put one bit twice
      // into the conceptual handle field, which is not a narrower handle -- it is one whose
      // width does not match any value set that could describe it.
      if (auto positions = o.getHandlePositions()) {
        llvm::SmallVector<int64_t, 8> sorted(positions->begin(), positions->end());
        std::sort(sorted.begin(), sorted.end());
        if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) {
          o.emitError("R25: ECN object ")
              << o.getSymName() << " repeats a handle position; what stands in AT is a set "
              << "(X.692 22.9.1.6), and a bit cannot appear twice in the conceptual handle "
              << "field";
          ok = false;
        }
      }
      // 22.5.2.2/.3/.6/.8 and 22.6.2.2/.3/.5/.7 -- eight rules of one shape. Each is a way
      // to write a property that would never be read, which is worse than an error because
      // the specification reads as though it were.
      if (auto determination = o.getOptionalityDetermination()) {
        bool byHandle = *determination == EcnOptionalityDetermination::Handle;
        bool usesField = *determination == EcnOptionalityDetermination::FieldToBeSet ||
                         *determination == EcnOptionalityDetermination::FieldToBeUsed ||
                         *determination == EcnOptionalityDetermination::Container;
        if (o.getOptionalityHandleSet() && !byHandle) {
          o.emitError("R25: ECN object ")
              << o.getSymName() << " sets PRESENCE HANDLE with DETERMINED BY "
              << stringifyEcnOptionalityDetermination(*determination)
              << "; X.692 22.5.2.2 admits HANDLE only for `handle`";
          ok = false;
        }
        if (o.getOptionalityReference() && !usesField) {
          o.emitError("R25: ECN object ")
              << o.getSymName() << " sets PRESENCE USING with DETERMINED BY "
              << stringifyEcnOptionalityDetermination(*determination)
              << "; X.692 22.5.2.3 forbids USING for `handle` and `pointer`";
          ok = false;
        }
        if (o.getOptionalityEncoderTransforms() &&
            *determination != EcnOptionalityDetermination::FieldToBeSet) {
          o.emitError("R25: ECN object ")
              << o.getSymName() << " sets PRESENCE ENCODER-TRANSFORMS with DETERMINED BY "
              << stringifyEcnOptionalityDetermination(*determination)
              << "; X.692 22.5.2.6 admits them only for `field-to-be-set`";
          ok = false;
        }
        if (o.getOptionalityDecoderTransforms() &&
            *determination != EcnOptionalityDetermination::FieldToBeUsed) {
          o.emitError("R25: ECN object ")
              << o.getSymName() << " sets PRESENCE DECODER-TRANSFORMS with DETERMINED BY "
              << stringifyEcnOptionalityDetermination(*determination)
              << "; X.692 22.5.2.8 admits them only for `field-to-be-used`";
          ok = false;
        }
        // 22.5.2.4: `pointer` needs a START-POINTER in the same object. 21.5.9 reads that
        // field's zero as absence, so without one nothing distinguishes absent from present.
        if (*determination == EcnOptionalityDetermination::Pointer && !o.getStartPointer()) {
          o.emitError("R25: ECN object ")
              << o.getSymName() << " determines presence by `pointer` with no START-POINTER; "
              << "X.692 22.5.2.4 requires one in the same encoding object";
          ok = false;
        }
      }
      if (auto determination = o.getAlternativeDetermination()) {
        bool byHandle = *determination == EcnAlternativeDetermination::Handle;
        if (o.getAlternativeHandleSet() && !byHandle) {
          o.emitError("R25: ECN object ")
              << o.getSymName() << " sets ALTERNATIVE HANDLE with DETERMINED BY "
              << stringifyEcnAlternativeDetermination(*determination)
              << "; X.692 22.6.2.2 admits HANDLE only for `handle`";
          ok = false;
        }
        if (o.getAlternativeReference() && byHandle) {
          o.emitError("R25: ECN object ")
              << o.getSymName() << " sets ALTERNATIVE USING with DETERMINED BY `handle`; "
              << "X.692 22.6.2.3 forbids it";
          ok = false;
        }
        if (o.getAlternativeEncoderTransforms() &&
            *determination != EcnAlternativeDetermination::FieldToBeSet) {
          o.emitError("R25: ECN object ")
              << o.getSymName() << " sets ALTERNATIVE ENCODER-TRANSFORMS with DETERMINED BY "
              << stringifyEcnAlternativeDetermination(*determination)
              << "; X.692 22.6.2.5 admits them only for `field-to-be-set`";
          ok = false;
        }
        if (o.getAlternativeDecoderTransforms() &&
            *determination != EcnAlternativeDetermination::FieldToBeUsed) {
          o.emitError("R25: ECN object ")
              << o.getSymName() << " sets ALTERNATIVE DECODER-TRANSFORMS with DETERMINED BY "
              << stringifyEcnAlternativeDetermination(*determination)
              << "; X.692 22.6.2.7 admits them only for `field-to-be-used`";
          ok = false;
        }
      }
      // 22.6.1.1 declares &alternative-ordering as ENUMERATED {textual, tag} -- two values.
      // 22.10.1.1's concatenation order has three. `random` on an alternatives object would
      // permute a set with exactly one member in it.
      if (o.getAlternativeOrdering().has_value() &&
          *o.getAlternativeOrdering() == EcnComponentOrder::Random) {
        o.emitError("R25: ECN object ")
            << o.getSymName() << " orders its alternatives `random`; X.692 22.6.1.1 declares "
            << "that property as ENUMERATED {textual, tag}, and a class in the alternatives "
            << "category encodes exactly one alternative";
        ok = false;
      }
      // 22.10.2.1: under `ORDER random` the objects applied to ALL components exhibit one
      // handle, `default-handle` where none is named. An encoder free to reorder is decodable
      // only if each component announces which one it is.
      if (o.getConcatenationOrder().has_value() &&
          *o.getConcatenationOrder() == EcnComponentOrder::Random && !o.getExhibitedHandle()) {
        o.emitError("R25: ECN object ")
            << o.getSymName() << " orders its components `random` with no identification "
            << "handle; X.692 22.10.2.1 requires the encoding objects applied to all "
            << "components to exhibit one, with disjoint handle value sets";
        ok = false;
      }
      // 22.11.1.2 brackets both `COMPLETED BY` and `OVERRIDE` inside `CONTENTS-ENCODING`, and
      // by 22.11.1.5 that keyword is what sets the group. So either tail without the keyword
      // is a property nothing will ever read -- and `OVERRIDE` is the one that matters,
      // because a reader would take it for a statement about the ASN.1 ENCODED BY when
      // 22.11.2.1 gives that constraint outright precedence in this case.
      if ((o.getContentsCompletedBy() || o.getContentsOverride()) && !o.getContentsEncoding()) {
        o.emitError("R25: ECN object ")
            << o.getSymName() << " sets COMPLETED BY or OVERRIDE without CONTENTS-ENCODING; "
            << "X.692 22.11.1.2 brackets both inside it, and 22.11.1.5 makes the group set "
            << "only when the CONTENTS-ENCODING keyword is used";
        ok = false;
      }
      // 21.3.6/21.5.6/21.7.8's `container` determination reads no field's value, so a
      // transform list on it never runs. 22.4.2.3 and 22.4.2.4 confine the lists to the two
      // field determinations; the same shape as the eight rules above, one clause over.
      //
      // These are the ENCODING SPACE's own lists. The rule used to read
      // getUnused*Transforms(), which are 22.8's value-padding lists -- an independent group,
      // already checked correctly above. So an object combining a `container` space
      // determination with a valid `UNUSED BITS field-to-be-set` transform was rejected for a
      // rule it did not break, and the oracle permits exactly that combination. The op had no
      // attribute for the space group's lists at all, which is why the wrong ones were read.
      if (o.getSpaceDetermination().has_value() &&
          *o.getSpaceDetermination() == EcnSpaceDetermination::Container &&
          (o.getSpaceEncoderTransforms() || o.getSpaceDecoderTransforms())) {
        o.emitError("R25: ECN object ")
            << o.getSymName() << " gives transforms to a `container` encoding-space "
            << "determination; X.692 22.4.2.3/22.4.2.4 admit them only for `field-to-be-set` "
            << "and `field-to-be-used`, because a container's end is a position and not a "
            << "value carried through a field";
        ok = false;
      }
    });

    walkScope(root, [&](EcnConditionOp c) {
      // 21.11.5, in both directions: the last three RangeConditions take a Comparison and an
      // integer comparator, and the others take neither. A comparison on a shape condition
      // tests nothing; a shape on `test-range` has nothing to compare against.
      bool needs = c.getCondition() == EcnRangeCondition::TestLowerBound ||
                   c.getCondition() == EcnRangeCondition::TestUpperBound ||
                   c.getCondition() == EcnRangeCondition::TestRange;
      bool has = c.getComparison().has_value();
      // Two messages rather than one with a ternary, so each is greppable: a diagnostic
      // assembled from fragments cannot be pinned by a fixture or found in a log.
      if (needs && !has) {
        c.emitError("R25: the ECN range condition ")
            << stringifyEcnRangeCondition(c.getCondition())
            << " requires a Comparison and an integer comparator (X.692 21.11.5)";
        ok = false;
      } else if (!needs && has) {
        c.emitError("R25: the ECN range condition ")
            << stringifyEcnRangeCondition(c.getCondition())
            << " does not admit a Comparison or a comparator (X.692 21.11.5); the first "
            << "five conditions test the SHAPE of the bounds and have nothing to compare";
        ok = false;
      }
      if (has != c.getComparator().has_value()) {
        c.emitError("R25: the ECN range condition ")
            << stringifyEcnRangeCondition(c.getCondition())
            << " states a Comparison without its comparator, or the reverse; X.692 "
            << "21.11.5 provides them together";
        ok = false;
      }
    });

    return ok;
  }
};

} // namespace

std::unique_ptr<Pass> createVerifyPass() {
  return std::make_unique<VerifyPass>();
}

} // namespace bcir
