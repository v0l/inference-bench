import Foundation
import Metal

guard let device = MTLCreateSystemDefaultDevice() else { exit(2) }
let dir = CommandLine.arguments[1]
let fixtures = CommandLine.arguments[2]
let queue = device.makeCommandQueue()!

func pipeline(_ file: String, _ name: String) throws -> MTLComputePipelineState {
    let lib = try device.makeLibrary(source: try String(contentsOfFile: "\(dir)/\(file)", encoding: .utf8), options: nil)
    return try device.makeComputePipelineState(function: lib.makeFunction(name: name)!)
}

func buf<T>(_ v: [T]) -> MTLBuffer { v.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)! } }

func run(_ s: MTLComputePipelineState, _ bufs: [MTLBuffer], _ params: [UInt32], _ grid: MTLSize, _ threads: Int) {
    let cmd = queue.makeCommandBuffer()!
    let enc = cmd.makeComputeCommandEncoder()!
    enc.setComputePipelineState(s)
    for (i, b) in bufs.enumerated() { enc.setBuffer(b, offset: 0, index: i) }
    var p = params + [UInt32](repeating: 0, count: 8 - params.count)
    enc.setBytes(&p, length: 32, index: bufs.count)
    enc.dispatchThreadgroups(grid, threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
    enc.endEncoding()
    cmd.commit()
    cmd.waitUntilCompleted()
}

func floats(_ b: MTLBuffer, _ n: Int) -> [Float] { Array(UnsafeBufferPointer(start: b.contents().bindMemory(to: Float.self, capacity: n), count: n)) }

func file(_ name: String) -> Data { try! Data(contentsOf: URL(fileURLWithPath: "\(fixtures)/\(name)")) }

func f32s(_ d: Data) -> [Float] { d.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) } }

func u32s(_ d: Data) -> [UInt32] { d.withUnsafeBytes { Array($0.bindMemory(to: UInt32.self)) } }

struct Rng {
    var s: UInt64
    mutating func next() -> UInt32 { s = s &* 6364136223846793005 &+ 1442695040888963407; return UInt32(truncatingIfNeeded: s >> 33) }
    mutating func unit() -> Float { Float(next()) / Float(1 << 31) * 2 - 1 }
}

func gumbel(_ seed: UInt32, _ step: UInt32, _ i: UInt32) -> Float {
    var x = seed &* 747796405 &+ step &* 2891336453 &+ i &* 2246822519 &+ 1
    x ^= x >> 16; x = x &* 2246822507; x ^= x >> 13; x = x &* 3266489909; x ^= x >> 16
    let u = (Float(x >> 8) + 0.5) / 16777216.0
    return -logf(-logf(u))
}

var failed = 0
func report(_ name: String, _ ok: Bool, _ detail: String) {
    if !ok { failed += 1 }
    print("\(ok ? "ok" : "FAIL") \(name) \(detail)")
}

var rng = Rng(s: 11)

let vocab = 4096
let logits = (0..<vocab).map { _ in rng.unit() * 5 }
let argmax = try pipeline("argmax_small.metal", "argmax")
for (name, invTemp, seed, step) in [("argmax_greedy", Float(0), UInt32(0), UInt32(0)), ("gumbel_seeded", Float(0.8), UInt32(1234), UInt32(7)), ("gumbel_seeded_b", Float(1.3), UInt32(99), UInt32(1))] {
    let out = buf([UInt32(0)])
    run(argmax, [buf(logits), out], [0, invTemp.bitPattern, seed, step, 0], MTLSize(width: 1, height: 1, depth: 1), 1024)
    let got = out.contents().bindMemory(to: UInt32.self, capacity: 1)[0]
    var best = -Float.infinity
    var want = 0
    for i in 0..<vocab {
        let v = invTemp > 0 ? logits[i] * invTemp + gumbel(seed, step, UInt32(i)) : logits[i]
        if v > best { best = v; want = i }
    }
    report(name, Int(got) == want, "got \(got) want \(want)")
}

let theta = 1e6, factor = 4.0, lowF = 1.0, highF = 4.0, orig = 8192.0, eps: Float = 1e-6

func invFreq(_ kind: Int, _ i: Int, _ rot: Int) -> Double {
    var f = 1 / pow(theta, Double(2 * i) / Double(rot))
    switch kind {
    case 1: f = f / factor
    case 2:
        let wavelen = 2 * Double.pi / f
        if wavelen > orig / lowF {
            f = f / factor
        } else if wavelen >= orig / highF {
            let sm = (orig / wavelen - lowF) / (highF - lowF)
            f = (1 - sm) * f / factor + sm * f
        }
    case 3:
        let ramp = min(max((Double(i) - lowF) / (highF - lowF), 0), 1)
        f = ramp * f / factor + (1 - ramp) * f
    default: break
    }
    return f
}

for kind in 0..<4 {
    var worstAll: Float = 0
    for hd in [64, 128, 256] {
        let heads = 4, kvHeads = 2, maxCtx = 16, qkvRow = (heads + 2 * kvHeads) * hd
        let rows = 3, startPos = 5
        let mscale: Float = kind == 3 ? 1.25 : 1.0
        let qkv = (0..<rows * qkvRow).map { _ in rng.unit() }
        let qNorm = (0..<hd).map { _ in 1 + rng.unit() * 0.1 }
        let kNorm = (0..<hd).map { _ in 1 + rng.unit() * 0.1 }
        let state = try pipeline("rope_k\(kind)_h\(hd).metal", "rope")
        let cacheLen = kvHeads * maxCtx * hd
        let kc = device.makeBuffer(length: cacheLen * 4, options: .storageModeShared)!
        let vc = device.makeBuffer(length: cacheLen * 4, options: .storageModeShared)!
        memset(kc.contents(), 0, kc.length)
        memset(vc.contents(), 0, vc.length)
        let qkvBuf = buf(qkv)
        run(state, [qkvBuf, buf(qNorm), buf(kNorm), kc, vc], [UInt32(startPos)], MTLSize(width: heads + 2 * kvHeads, height: rows, depth: 1), 128)
        let gotQkv = floats(qkvBuf, qkv.count), gotK = floats(kc, cacheLen), gotV = floats(vc, cacheLen)
        var worst: Float = 0
        for row in 0..<rows {
            for head in 0..<(heads + 2 * kvHeads) {
                let at = row * qkvRow + head * hd
                var v = Array(qkv[at..<at + hd])
                let isQ = head < heads, isK = !isQ && head < heads + kvHeads
                if isQ || isK {
                    let ss = v.reduce(0) { $0 + $1 * $1 }
                    let inv = 1 / sqrtf(ss / Float(hd) + eps)
                    let w = isQ ? qNorm : kNorm
                    v = (0..<hd).map { w[$0] * (v[$0] * inv) }
                    let src = v
                    let half = hd / 2
                    for d in 0..<hd {
                        let i = d < half ? d : d - half
                        let angle = Float(startPos + row) * Float(invFreq(kind, i, hd))
                        let c = cosf(angle) * mscale, s = sinf(angle) * mscale
                        v[d] = d < half ? src[d] * c - src[d + half] * s : src[d] * c + src[d - half] * s
                    }
                }
                for d in 0..<hd {
                    let got: Float
                    if isQ {
                        got = gotQkv[at + d]
                    } else {
                        let kvh = isK ? head - heads : head - heads - kvHeads
                        let slot = (kvh * maxCtx + startPos + row) * hd + d
                        got = isK ? gotK[slot] : gotV[slot]
                    }
                    worst = max(worst, abs(got - v[d]) / max(1, abs(v[d])))
                }
            }
        }
        report("rope_kind\(kind)_head\(hd)", worst < 2e-3, "worst relative error \(worst)")
        worstAll = max(worstAll, worst)
    }
    print("rope kind \(kind) worst relative error \(worstAll)")
}

let embedGgml = try pipeline("embed.metal", "embed")
let embedBf16 = try pipeline("embed_bf16.metal", "embed")
let tokens: [UInt32] = [3, 0, 4, 1]
for name in ["q4_k", "q5_k", "q6_k", "q8_0", "f16", "bf16"] {
    let meta = String(data: file("\(name).meta"), encoding: .utf8)!.split(separator: " ").map { Int($0)! }
    let (nrows, cols) = (meta[0], meta[1])
    let want = f32s(file("\(name).want"))
    let used = tokens.map { Int($0) % nrows }
    let x = device.makeBuffer(length: (tokens.count + 2) * cols * 4, options: .storageModeShared)!
    memset(x.contents(), 0, x.length)
    let toks = buf(used.map { UInt32($0) })
    if name == "bf16" {
        let table = buf([UInt8](file("bf16.data")))
        run(embedBf16, [toks, table, x], [2, 0], MTLSize(width: tokens.count, height: 1, depth: 1), 256)
    } else {
        run(embedGgml, [toks, buf([UInt8](file("\(name).data"))), buf(u32s(file("\(name).rows"))), x], [2, 0], MTLSize(width: tokens.count, height: 1, depth: 1), 256)
    }
    let got = floats(x, (tokens.count + 2) * cols)
    var mismatches = 0
    for (t, r) in used.enumerated() {
        for c in 0..<cols {
            let expected = name == "bf16" ? want[r * cols + c] * 2.0 : want[r * cols + c]
            if got[(2 + t) * cols + c].bitPattern != expected.bitPattern { mismatches += 1 }
        }
    }
    for i in 0..<(2 * cols) where got[i] != 0 { mismatches += 1 }
    report("embed_\(name)", mismatches == 0, "\(tokens.count * cols) values, \(mismatches) mismatches")
}

let biasState = try pipeline("bias.metal", "bias")
let (brows, bcols) = (7, 1000)
let y = (0..<brows * bcols).map { _ in rng.unit() }
let b = (0..<bcols).map { _ in rng.unit() }
let yBuf = buf(y)
let groups = (brows * bcols + 255) / 256
run(biasState, [yBuf, buf(b)], [UInt32(brows), UInt32(bcols)], MTLSize(width: groups, height: 1, depth: 1), 256)
let gotY = floats(yBuf, y.count)
var biasMismatches = 0
for i in 0..<y.count where gotY[i].bitPattern != (y[i] + b[i % bcols]).bitPattern { biasMismatches += 1 }
report("bias", biasMismatches == 0, "\(y.count) values, \(biasMismatches) mismatches")
exit(failed == 0 ? 0 : 1)
