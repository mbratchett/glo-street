import Foundation
import Metal
import MetalKit

final class MetalRenderer {
    private var device: MTLDevice!
    private var commandQueue: MTLCommandQueue!
    private var computePipeline: MTLComputePipelineState!
    private var textureCache: CVMetalTextureCache!

    private weak var view: MTKView?

    private var maskBlurRadius: Int = 2
    private var threshold: Float = 1.0
    private var knee: Float = 0.3
    private var isTenBit: Bool = true

    func attach(to view: MTKView) {
        guard let device = view.device else { return }
        self.device = device
        self.view = view
        self.commandQueue = device.makeCommandQueue()
        CVMetalTextureCacheCreate(nil, nil, device, nil, &textureCache)
        buildPipeline(device: device)
    }

    func estimateThreshold(pixelBuffer: CVPixelBuffer, percentile: Float) -> Float {
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }

        guard let base = CVPixelBufferGetBaseAddressOfPlane(pixelBuffer, 0) else { return threshold }
        let width = CVPixelBufferGetWidthOfPlane(pixelBuffer, 0)
        let height = CVPixelBufferGetHeightOfPlane(pixelBuffer, 0)
        let bytesPerRow = CVPixelBufferGetBytesPerRowOfPlane(pixelBuffer, 0)
        let pixelFormat = CVPixelBufferGetPixelFormatType(pixelBuffer)

        isTenBit = pixelFormat == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange
        let sampleStride = max(1, min(width, height) / 64)

        if isTenBit {
            let rowPointer = UnsafeRawPointer(base).assumingMemoryBound(to: UInt16.self)
            let rowStride = bytesPerRow / MemoryLayout<UInt16>.size
            var luminances: [UInt16] = []
            luminances.reserveCapacity((height / sampleStride) * (width / sampleStride))
            for y in stride(from: 0, to: height, by: sampleStride) {
                let row = rowPointer + y * rowStride
                for x in stride(from: 0, to: width, by: sampleStride) {
                    luminances.append(row[x])
                }
            }
            guard !luminances.isEmpty else { return threshold }
            luminances.sort()
            let idx = Int(Float(luminances.count - 1) * percentile)
            return Float(luminances[idx]) / Float(UInt16.max)
        } else {
            let rowPointer = UnsafeRawPointer(base).assumingMemoryBound(to: UInt8.self)
            let rowStride = bytesPerRow / MemoryLayout<UInt8>.size
            var luminances: [UInt8] = []
            luminances.reserveCapacity((height / sampleStride) * (width / sampleStride))
            for y in stride(from: 0, to: height, by: sampleStride) {
                let row = rowPointer + y * rowStride
                for x in stride(from: 0, to: width, by: sampleStride) {
                    luminances.append(row[x])
                }
            }
            guard !luminances.isEmpty else { return threshold }
            luminances.sort()
            let idx = Int(Float(luminances.count - 1) * percentile)
            return Float(luminances[idx]) / Float(UInt8.max)
        }
    }

    func render(pixelBuffer: CVPixelBuffer, threshold: Float) {
        guard let view, let drawable = view.currentDrawable, let commandBuffer = commandQueue.makeCommandBuffer() else { return }
        self.threshold = threshold

        let yPixelFormat: MTLPixelFormat = isTenBit ? .r16Unorm : .r8Unorm
        let uvPixelFormat: MTLPixelFormat = isTenBit ? .rg16Unorm : .rg8Unorm

        guard let yTexture = makeTexture(from: pixelBuffer, planeIndex: 0, pixelFormat: yPixelFormat),
              let uvTexture = makeTexture(from: pixelBuffer, planeIndex: 1, pixelFormat: uvPixelFormat) else { return }

        var descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: view.colorPixelFormat,
                                                                   width: CVPixelBufferGetWidth(pixelBuffer),
                                                                   height: CVPixelBufferGetHeight(pixelBuffer),
                                                                   mipmapped: false)
        descriptor.usage = [.shaderRead, .shaderWrite]
        guard let outputTexture = device.makeTexture(descriptor: descriptor) else { return }

        if let encoder = commandBuffer.makeComputeCommandEncoder() {
            encoder.setComputePipelineState(computePipeline)
            encoder.setTexture(yTexture, index: 0)
            encoder.setTexture(uvTexture, index: 1)
            encoder.setTexture(outputTexture, index: 2)

            var params = KernelParams(threshold: threshold, knee: knee, maskBlurRadius: UInt32(maskBlurRadius))
            encoder.setBytes(&params, length: MemoryLayout<KernelParams>.size, index: 0)

            let w = computePipeline.threadExecutionWidth
            let h = computePipeline.maxTotalThreadsPerThreadgroup / w
            let threadsPerGroup = MTLSize(width: w, height: h, depth: 1)
            let threadsPerGrid = MTLSize(width: yTexture.width, height: yTexture.height, depth: 1)
            encoder.dispatchThreads(threadsPerGrid, threadsPerThreadgroup: threadsPerGroup)
            encoder.endEncoding()
        }

        guard let blit = commandBuffer.makeBlitCommandEncoder() else { return }
        blit.copy(from: outputTexture,
                  sourceSlice: 0,
                  sourceLevel: 0,
                  sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                  sourceSize: MTLSize(width: outputTexture.width, height: outputTexture.height, depth: 1),
                  to: drawable.texture,
                  destinationSlice: 0,
                  destinationLevel: 0,
                  destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0))
        blit.endEncoding()

        commandBuffer.present(drawable)
        commandBuffer.commit()
    }

    private func buildPipeline(device: MTLDevice) {
        guard let library = device.makeDefaultLibrary(),
              let function = library.makeFunction(name: "attenuateArc") else {
            fatalError("Failed to load Metal shader")
        }
        computePipeline = try? device.makeComputePipelineState(function: function)
    }

    private func makeTexture(from pixelBuffer: CVPixelBuffer, planeIndex: Int, pixelFormat: MTLPixelFormat) -> MTLTexture? {
        let width = CVPixelBufferGetWidthOfPlane(pixelBuffer, planeIndex)
        let height = CVPixelBufferGetHeightOfPlane(pixelBuffer, planeIndex)

        var cvTextureOut: CVMetalTexture?
        CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault,
                                                  textureCache,
                                                  pixelBuffer,
                                                  nil,
                                                  pixelFormat,
                                                  width,
                                                  height,
                                                  planeIndex,
                                                  &cvTextureOut)
        guard let cvTexture = cvTextureOut, let texture = CVMetalTextureGetTexture(cvTexture) else { return nil }
        return texture
    }
}

struct KernelParams {
    var threshold: Float
    var knee: Float
    var maskBlurRadius: UInt32
}
