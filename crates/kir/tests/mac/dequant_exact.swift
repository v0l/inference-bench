import Foundation
import Metal

guard let device = MTLCreateSystemDefaultDevice() else {
    print("no Metal device")
    exit(2)
}
let kernelPath = CommandLine.arguments[1]
let dir = CommandLine.arguments[2]
let lib = try device.makeLibrary(source: try String(contentsOfFile: kernelPath, encoding: .utf8), options: nil)
let state = try device.makeComputePipelineState(function: lib.makeFunction(name: "dequant")!)
let queue = device.makeCommandQueue()!
let spanRows: UInt32 = 8388608
var failed = 0
let names = try FileManager.default.contentsOfDirectory(atPath: dir).filter { $0.hasSuffix(".meta") }.map { String($0.dropLast(5)) }.sorted()
for name in names {
    let meta = try String(contentsOfFile: "\(dir)/\(name).meta", encoding: .utf8).split(separator: " ").map { UInt32($0)! }
    let (nrows, cols) = (meta[0], meta[1])
    let data = try Data(contentsOf: URL(fileURLWithPath: "\(dir)/\(name).data"))
    let table = try Data(contentsOf: URL(fileURLWithPath: "\(dir)/\(name).rows"))
    let want = try Data(contentsOf: URL(fileURLWithPath: "\(dir)/\(name).want"))
    let items = Int(nrows * cols)
    let dataBuf = device.makeBuffer(bytes: [UInt8](data), length: data.count, options: .storageModeShared)!
    let tableBuf = device.makeBuffer(bytes: [UInt8](table), length: table.count, options: .storageModeShared)!
    let outBuf = device.makeBuffer(length: items * 4, options: .storageModeShared)!
    var params = [UInt32](repeating: 0, count: 8)
    params[0] = nrows
    params[1] = cols
    let cmd = queue.makeCommandBuffer()!
    let enc = cmd.makeComputeCommandEncoder()!
    enc.setComputePipelineState(state)
    enc.setBuffer(dataBuf, offset: 0, index: 0)
    enc.setBuffer(tableBuf, offset: 0, index: 1)
    enc.setBuffer(outBuf, offset: 0, index: 2)
    enc.setBytes(params, length: 32, index: 3)
    let groups = (items + 255) / 256
    enc.dispatchThreadgroups(MTLSize(width: min(groups, Int(spanRows / 256)), height: (groups + Int(spanRows / 256) - 1) / Int(spanRows / 256), depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    enc.endEncoding()
    cmd.commit()
    cmd.waitUntilCompleted()
    let got = outBuf.contents().bindMemory(to: UInt32.self, capacity: items)
    var mismatches = 0
    want.withUnsafeBytes { (w: UnsafeRawBufferPointer) in
        let wp = w.bindMemory(to: UInt32.self)
        for i in 0..<items where got[i] != wp[i] {
            mismatches += 1
        }
    }
    if mismatches != 0 { failed += 1 }
    print("\(mismatches == 0 ? "ok" : "FAIL") \(name) \(items) values, \(mismatches) mismatches")
}
exit(failed == 0 ? 0 : 1)
