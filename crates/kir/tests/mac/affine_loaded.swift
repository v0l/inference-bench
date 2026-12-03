import Foundation
import Metal

guard let device = MTLCreateSystemDefaultDevice() else {
    print("no Metal device")
    exit(2)
}
let dir = CommandLine.arguments[1]
func read(_ n: String) -> Data { try! Data(contentsOf: URL(fileURLWithPath: "\(dir)/\(n)")) }
func floats(_ d: Data) -> [Float] { d.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) } }
func buffer(_ d: Data) -> MTLBuffer { d.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)! } }

struct Meta: Decodable { let n: Int; let k: Int }
let meta = try JSONDecoder().decode(Meta.self, from: read("meta.json"))
let src = String(data: read("loaded_qkv.metal"), encoding: .utf8)!
let lib = try device.makeLibrary(source: src, options: nil)
let cv = MTLFunctionConstantValues()
var n = UInt32(meta.n), k = UInt32(meta.k)
cv.setConstantValue(&n, type: .uint, index: 0)
cv.setConstantValue(&k, type: .uint, index: 1)
let st = try device.makeComputePipelineState(function: try lib.makeFunction(name: "loaded_qkv", constantValues: cv))
let out = device.makeBuffer(length: 4 * meta.n, options: .storageModeShared)!
let queue = device.makeCommandQueue()!
let cmd = queue.makeCommandBuffer()!
let enc = cmd.makeComputeCommandEncoder()!
enc.setComputePipelineState(st)
for (i, b) in [buffer(read("weight.bin")), buffer(read("params.bin")), buffer(read("x.f32")), out].enumerated() { enc.setBuffer(b, offset: 0, index: i) }
enc.dispatchThreadgroups(MTLSize(width: (meta.n + 3) / 4, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
enc.endEncoding()
cmd.commit()
cmd.waitUntilCompleted()
let got = Array(UnsafeBufferPointer(start: out.contents().bindMemory(to: Float.self, capacity: meta.n), count: meta.n))
let want = floats(read("y.f32"))
let scale = want.map { abs($0) }.max()!
var worst: Float = 0
for (g, w) in zip(got, want) { worst = max(worst, abs(g - w) / scale) }
print("loaded qkv \(meta.n)x\(meta.k) on \(device.name): worst relative error \(worst)")
exit(worst < 1e-4 ? 0 : 1)
