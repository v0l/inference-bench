import Foundation
import Metal

guard let device = MTLCreateSystemDefaultDevice() else {
    print("no Metal device")
    exit(2)
}
let dir = CommandLine.arguments[1]
let files = try FileManager.default.contentsOfDirectory(atPath: dir).filter { $0.hasSuffix(".metal") }.sorted()
var failed = 0
for f in files {
    let src = try String(contentsOfFile: dir + "/" + f, encoding: .utf8)
    do {
        let lib = try device.makeLibrary(source: src, options: nil)
        for name in lib.functionNames {
            let fn = lib.makeFunction(name: name)!
            let state = try device.makeComputePipelineState(function: fn)
            print("ok \(f) \(name) maxThreads=\(state.maxTotalThreadsPerThreadgroup)")
        }
    } catch {
        failed += 1
        print("FAIL \(f): \(error)")
    }
}
print("\(files.count - failed)/\(files.count) compiled on \(device.name)")
exit(failed == 0 ? 0 : 1)
