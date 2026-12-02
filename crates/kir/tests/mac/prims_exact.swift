import Foundation
import Metal

guard let device = MTLCreateSystemDefaultDevice() else { exit(2) }
let dir = CommandLine.arguments[1]
let queue = device.makeCommandQueue()!

func pipeline(_ file: String, _ name: String) throws -> MTLComputePipelineState {
    let lib = try device.makeLibrary(source: try String(contentsOfFile: "\(dir)/\(file)", encoding: .utf8), options: nil)
    return try device.makeComputePipelineState(function: lib.makeFunction(name: name)!)
}

func buf<T>(_ v: [T]) -> MTLBuffer { device.makeBuffer(bytes: v, length: v.count * MemoryLayout<T>.stride, options: .storageModeShared)! }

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

let vocab = 4096
var rng = Rng(s: 11)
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

let heads = 4, kvHeads = 2, headDim = 64, maxCtx = 16, qkvRow = (heads + 2 * kvHeads) * headDim
let theta: Float = 1e6, eps: Float = 1e-6
let rows = 3, startPos = 5
var qkv = (0..<rows * qkvRow).map { _ in rng.unit() }
let qNorm = (0..<headDim).map { _ in 1 + rng.unit() * 0.1 }
let kNorm = (0..<headDim).map { _ in 1 + rng.unit() * 0.1 }
let ropeState = try pipeline("rope_small.metal", "rope")
let kc = device.makeBuffer(length: kvHeads * maxCtx * headDim * 4, options: .storageModeShared)!
let vc = device.makeBuffer(length: kvHeads * maxCtx * headDim * 4, options: .storageModeShared)!
memset(kc.contents(), 0, kc.length)
memset(vc.contents(), 0, vc.length)
let qkvBuf = buf(qkv)
run(ropeState, [qkvBuf, buf(qNorm), buf(kNorm), kc, vc], [UInt32(startPos)], MTLSize(width: heads + 2 * kvHeads, height: rows, depth: 1), 128)
let gotQkv = qkvBuf.contents().bindMemory(to: Float.self, capacity: qkv.count)
let gotK = kc.contents().bindMemory(to: Float.self, capacity: kvHeads * maxCtx * headDim)
let gotV = vc.contents().bindMemory(to: Float.self, capacity: kvHeads * maxCtx * headDim)
var worst: Float = 0
for row in 0..<rows {
    for head in 0..<(heads + 2 * kvHeads) {
        let at = row * qkvRow + head * headDim
        var v = Array(qkv[at..<at + headDim])
        let isQ = head < heads, isK = !isQ && head < heads + kvHeads
        if isQ || isK {
            let ss = v.reduce(0) { $0 + $1 * $1 }
            let inv = 1 / sqrtf(ss / Float(headDim) + eps)
            let w = isQ ? qNorm : kNorm
            v = (0..<headDim).map { w[$0] * (v[$0] * inv) }
            let src = v
            let half = headDim / 2
            for d in 0..<headDim {
                let i = d < half ? d : d - half
                let angle = Float(startPos + row) * (1 / powf(theta, Float(2 * i) / Float(headDim)))
                let c = cosf(angle), s = sinf(angle)
                v[d] = d < half ? src[d] * c - src[d + half] * s : src[d] * c + src[d - half] * s
            }
        }
        for d in 0..<headDim {
            let got: Float
            if isQ {
                got = gotQkv[at + d]
            } else {
                let kvh = isK ? head - heads : head - heads - kvHeads
                let slot = (kvh * maxCtx + startPos + row) * headDim + d
                got = isK ? gotK[slot] : gotV[slot]
            }
            worst = max(worst, abs(got - v[d]) / max(1, abs(v[d])))
        }
    }
}
report("rope_qk_norm_kv_write", worst < 2e-3, "worst relative error \(worst)")
exit(failed == 0 ? 0 : 1)
