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

func read(_ path: String) -> Data { try! Data(contentsOf: URL(fileURLWithPath: path)) }

func floats(_ d: Data) -> [Float] { d.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) } }

func buffer(_ d: Data) -> MTLBuffer { d.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)! } }

struct Meta: Decodable {
    struct Case: Decodable { let bits: Int; let group: Int; let tag: String }
    let n: Int
    let k: Int
    let cases: [Case]
}

let meta = try JSONDecoder().decode(Meta.self, from: read("\(fixtureDir)/meta.json"))
let x = floats(read("\(fixtureDir)/x.f32"))
let xBuf = x.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)! }

for c in meta.cases {
    let src = try String(contentsOfFile: "\(kernelDir)/tiny_\(c.tag).metal", encoding: .utf8)
    let lib = try device.makeLibrary(source: src, options: nil)
    let cv = MTLFunctionConstantValues()
    var n = UInt32(meta.n), k = UInt32(meta.k)
    cv.setConstantValue(&n, type: .uint, index: 0)
    cv.setConstantValue(&k, type: .uint, index: 1)
    let st = try device.makeComputePipelineState(function: try lib.makeFunction(name: "affine_\(c.tag)", constantValues: cv))
    let dir = "\(fixtureDir)/\(c.tag)"
    let w = read("\(dir)/weight.bin")
    let scales = read("\(dir)/scales.bin")
    let biases = read("\(dir)/biases.bin")
    let perRow = meta.k / c.group * 2
    var params = Data()
    for r in 0..<meta.n {
        params.append(scales.subdata(in: r * perRow..<(r + 1) * perRow))
        params.append(biases.subdata(in: r * perRow..<(r + 1) * perRow))
    }
    let out = device.makeBuffer(length: 4 * meta.n, options: .storageModeShared)!
    func run(_ input: MTLBuffer) -> [Float] {
        let cmd = queue.makeCommandBuffer()!
        let enc = cmd.makeComputeCommandEncoder()!
        enc.setComputePipelineState(st)
        for (i, b) in [buffer(w), buffer(params), input, out].enumerated() { enc.setBuffer(b, offset: 0, index: i) }
        enc.dispatchThreadgroups(MTLSize(width: (meta.n + 3) / 4, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        return Array(UnsafeBufferPointer(start: out.contents().bindMemory(to: Float.self, capacity: meta.n), count: meta.n))
    }
    let want = floats(read("\(dir)/y.f32"))
    let got = run(xBuf)
    let scale = want.map { abs($0) }.max()!
    var worst: Float = 0
    for (g, w) in zip(got, want) { worst = max(worst, abs(g - w) / scale) }
    var exact: Float = 0
    let dq = floats(read("\(dir)/dequant.f32"))
    for col in 0..<meta.k {
        var e = [Float](repeating: 0, count: meta.k)
        e[col] = 1
        let eb = e.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)! }
        let g = run(eb)
        for r in 0..<meta.n { exact = max(exact, abs(g[r] - dq[r * meta.k + col]) / (1 + abs(dq[r * meta.k + col]))) }
    }
    let ok = worst < 1e-4 && exact < 1e-6
    if !ok { failed += 1 }
    print("\(ok ? "ok" : "FAIL") \(c.tag) bits \(c.bits) group \(c.group) dot relative \(worst) column probes \(exact)")
}
exit(failed == 0 ? 0 : 1)
