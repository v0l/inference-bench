import Foundation
import Metal

guard let device = MTLCreateSystemDefaultDevice() else {
    print("no Metal device")
    exit(2)
}
let kernelDir = CommandLine.arguments[1]
let fixtureDir = CommandLine.arguments[2]
let queue = device.makeCommandQueue()!
var failed = 0
let rowsPerSimd = Int(ProcessInfo.processInfo.environment["ROWS"] ?? "2")!

struct Lcg {
    var s: UInt64
    mutating func unit() -> Float {
        s = s &* 6364136223846793005 &+ 1442695040888963407
        return Float(UInt32(s >> 33)) / Float(1 << 31) * 2 - 1
    }
}

func pipeline(_ file: String, name: String, n: UInt32, k: UInt32, eps: Float?, format: UInt32? = nil) throws -> MTLComputePipelineState {
    let src = try String(contentsOfFile: "\(kernelDir)/\(file).metal", encoding: .utf8)
    let lib = try device.makeLibrary(source: src, options: nil)
    let cv = MTLFunctionConstantValues()
    var nn = n, kk = k
    cv.setConstantValue(&nn, type: .uint, index: 0)
    cv.setConstantValue(&kk, type: .uint, index: 1)
    if var e = eps {
        cv.setConstantValue(&e, type: .float, index: 2)
    }
    if var f = format, ProcessInfo.processInfo.environment["GENERIC"] == nil {
        cv.setConstantValue(&f, type: .uint, index: 3)
    }
    return try device.makeComputePipelineState(function: try lib.makeFunction(name: name, constantValues: cv))
}

func buf<T>(_ v: [T]) -> MTLBuffer {
    v.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)! }
}

func run(_ st: MTLComputePipelineState, _ bufs: [MTLBuffer], groups: Int, reps: Int = 1) -> Double {
    let cmd = queue.makeCommandBuffer()!
    let enc = cmd.makeComputeCommandEncoder()!
    enc.setComputePipelineState(st)
    for (i, b) in bufs.enumerated() { enc.setBuffer(b, offset: 0, index: i) }
    for _ in 0..<reps {
        enc.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }
    enc.endEncoding()
    cmd.commit()
    cmd.waitUntilCompleted()
    return cmd.gpuEndTime - cmd.gpuStartTime
}

func floats(_ b: MTLBuffer, _ n: Int) -> [Float] {
    Array(UnsafeBufferPointer(start: b.contents().bindMemory(to: Float.self, capacity: n), count: n))
}

func check(_ what: String, _ got: [Float], _ want: [Double], tol: Double) {
    var worst = 0.0
    for (g, w) in zip(got, want) { worst = max(worst, abs(Double(g) - w) / (1 + abs(w))) }
    let ok = worst <= tol
    if !ok { failed += 1 }
    print("\(ok ? "ok" : "FAIL") \(what) worst relative error \(worst)")
}

func silu(_ g: Double) -> Double { g / (1 + exp(-g)) }

struct Weights {
    var data: Data
    var rows: [UInt32]
    var want: [[Double]]
}

func ggml(_ name: String) throws -> Weights {
    let meta = try String(contentsOfFile: "\(fixtureDir)/\(name).meta", encoding: .utf8).split(separator: " ").map { Int($0)! }
    let data = try Data(contentsOf: URL(fileURLWithPath: "\(fixtureDir)/\(name).data"))
    let table = try Data(contentsOf: URL(fileURLWithPath: "\(fixtureDir)/\(name).rows"))
    let want = try Data(contentsOf: URL(fileURLWithPath: "\(fixtureDir)/\(name).want"))
    let rows = table.withUnsafeBytes { Array($0.bindMemory(to: UInt32.self)) }
    let f = want.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    return Weights(data: data, rows: rows, want: (0..<meta[0]).map { r in (0..<meta[1]).map { Double(f[r * meta[1] + $0]) } })
}

func dot(_ w: [Double], _ x: [Float]) -> Double { zip(w, x).reduce(0) { $0 + $1.0 * Double($1.1) } }

var rng = Lcg(s: 21)
let formatCode: [String: UInt32] = ["q4_k": 0, "q6_k": 2, "q8_0": 3]
for name in ["bf16", "q8_0", "q4_k", "q6_k"] {
    let w = try ggml(name)
    let n = w.want.count, k = w.want[0].count
    let x = (0..<k).map { _ in rng.unit() }
    let nw = (0..<k).map { _ in rng.unit() + 1.5 }
    let dataBuf = device.makeBuffer(bytes: [UInt8](w.data), length: w.data.count, options: .storageModeShared)!
    let rowsBuf = buf(w.rows)
    let out = device.makeBuffer(length: 4 * n, options: .storageModeShared)!
    let plain = w.want.map { dot($0, x) }
    let ss = x.reduce(0.0) { $0 + Double($1) * Double($1) }
    let inv = 1 / (ss / Double(k) + 1e-6).squareRoot()
    let normed = (0..<k).map { Float(Double(nw[$0]) * Double(x[$0]) * inv) }
    let viaNorm = w.want.map { dot($0, normed) }
    let tol = 2e-4
    let st = try pipeline("linear_ggml", name: "linear_ggml", n: UInt32(n), k: UInt32(k), eps: nil, format: formatCode[name])
    _ = run(st, [dataBuf, rowsBuf, buf(x), out], groups: (n + 4 * rowsPerSimd - 1) / (4 * rowsPerSimd))
    check("linear \(name)", floats(out, n), plain, tol: tol)
    let sn = try pipeline("norm_ggml", name: "norm_ggml", n: UInt32(n), k: UInt32(k), eps: 1e-6, format: formatCode[name])
    _ = run(sn, [dataBuf, rowsBuf, buf(x), buf(nw), out], groups: (n + 4 * rowsPerSimd - 1) / (4 * rowsPerSimd))
    check("norm then gemv \(name)", floats(out, n), viaNorm, tol: tol)
    let pairs = n / 2
    let gate = device.makeBuffer(length: 4 * pairs, options: .storageModeShared)!
    let sg = try pipeline("gate_up_act_ggml", name: "gate_up_ggml", n: UInt32(2 * pairs), k: UInt32(k), eps: 1e-6, format: formatCode[name])
    _ = run(sg, [dataBuf, rowsBuf, buf(x), buf(nw), gate], groups: (pairs + 3) / 4)
    check("norm gemv swiglu \(name)", floats(gate, pairs), (0..<pairs).map { silu(viaNorm[2 * $0]) * viaNorm[2 * $0 + 1] }, tol: tol)
}

for k in [1024, 1032, 3584] {
    let n = 37
    var wbits = [UInt16](), wd = [[Double]]()
    for _ in 0..<n {
        var row = [Double]()
        for _ in 0..<k {
            let v = rng.unit()
            let bits = UInt16(Float(v).bitPattern >> 16)
            wbits.append(bits)
            row.append(Double(Float(bitPattern: UInt32(bits) << 16)))
        }
        wd.append(row)
    }
    let x = (0..<k).map { _ in rng.unit() }
    let bias = (0..<n).map { _ in rng.unit() }
    let base = (0..<n).map { _ in rng.unit() }
    let out = device.makeBuffer(length: 4 * n, options: .storageModeShared)!
    let st = try pipeline("linear_bf16", name: "linear_bf16", n: UInt32(n), k: UInt32(k), eps: nil)
    _ = run(st, [buf(wbits), buf(x), out], groups: (n + 3) / 4)
    check("linear bf16 n=\(n) k=\(k)", floats(out, n), wd.map { dot($0, x) }, tol: 2e-4)
    let resid = device.makeBuffer(bytes: base, length: 4 * n, options: .storageModeShared)!
    let sr = try pipeline("linear_bf16_bias_residual", name: "linear_bf16_bias_residual", n: UInt32(n), k: UInt32(k), eps: nil)
    _ = run(sr, [buf(wbits), buf(bias), buf(x), resid], groups: (n + 3) / 4)
    check("linear bf16 bias residual n=\(n) k=\(k)", floats(resid, n), (0..<n).map { Double(base[$0]) + Double(bias[$0]) + dot(wd[$0], x) }, tol: 2e-4)
}
func bench(_ label: String, _ file: String, name: String, n: Int, k: Int, rowBytes: Int, code: UInt32) throws {
    let bytes = n * rowBytes
    let wbuf = device.makeBuffer(length: bytes, options: .storageModeShared)!
    memset(wbuf.contents(), 0x3c, bytes)
    let table = (0..<n).map { UInt32(($0 * rowBytes) / 16) << 3 | code }
    var x = [Float](repeating: 0.5, count: k)
    x[0] = 1
    let out = device.makeBuffer(length: 4 * n, options: .storageModeShared)!
    let st = try pipeline(file, name: name, n: UInt32(n), k: UInt32(k), eps: nil, format: code == 4 ? nil : code)
    let args = [wbuf, buf(table), buf(x), out]
    _ = run(st, args, groups: (n + 4 * rowsPerSimd - 1) / (4 * rowsPerSimd), reps: 3)
    let reps = 100
    let t = run(st, args, groups: (n + 4 * rowsPerSimd - 1) / (4 * rowsPerSimd), reps: reps) / Double(reps)
    print(String(format: "msl %@ m=%d k=%d: %.3f ms %.1f GB/s weights", label, n, k, t * 1e3, Double(bytes) / t / 1e9))
}

if CommandLine.arguments.count > 3 {
    for (n, k) in [(4608, 3584), (18944, 3584), (3584, 18944)] {
        try bench("bf16", "linear_ggml", name: "linear_ggml", n: n, k: k, rowBytes: 2 * k, code: 4)
        try bench("q4_k", "linear_ggml", name: "linear_ggml", n: n, k: k, rowBytes: k / 256 * 144, code: 0)
        try bench("q6_k", "linear_ggml", name: "linear_ggml", n: n, k: k, rowBytes: k / 256 * 224, code: 2)
        try bench("q8_0", "linear_ggml", name: "linear_ggml", n: n, k: k, rowBytes: k / 256 * 272, code: 3)
    }
}
exit(failed == 0 ? 0 : 1)
