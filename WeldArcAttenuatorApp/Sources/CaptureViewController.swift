import UIKit
import AVFoundation
import MetalKit

final class CaptureViewController: UIViewController {
    private let session = AVCaptureSession()
    private let videoOutput = AVCaptureVideoDataOutput()
    private let renderer = MetalRenderer()
    private var smoother = TemporalSmoother(alpha: 0.2)

    private var mtkView: MTKView!

    override func viewDidLoad() {
        super.viewDidLoad()
        setupView()
        configureSession()
    }

    override func viewDidLayoutSubviews() {
        super.viewDidLayoutSubviews()
        mtkView.frame = view.bounds
    }

    private func setupView() {
        guard let device = MTLCreateSystemDefaultDevice() else {
            fatalError("Metal unavailable on this device")
        }
        mtkView = MTKView(frame: view.bounds, device: device)
        mtkView.autoresizingMask = [.flexibleWidth, .flexibleHeight]
        mtkView.framebufferOnly = false
        mtkView.colorPixelFormat = .rgba16Float
        view.backgroundColor = .black
        view.addSubview(mtkView)
        renderer.attach(to: mtkView)
    }

    private func configureSession() {
        session.beginConfiguration()
        session.sessionPreset = .hd1280x720

        guard let camera = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back),
              let input = try? AVCaptureDeviceInput(device: camera),
              session.canAddInput(input) else {
            print("Failed to access camera")
            return
        }
        session.addInput(input)

        videoOutput.alwaysDiscardsLateVideoFrames = true

        // Prefer 10-bit if available, otherwise fall back to 8-bit.
        let preferredPixelFormat = kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange
        if videoOutput.availableVideoCVPixelFormatTypes.contains(preferredPixelFormat as NSNumber) {
            videoOutput.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: preferredPixelFormat]
        } else {
            videoOutput.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange]
        }

        guard session.canAddOutput(videoOutput) else {
            print("Cannot add video output")
            return
        }
        session.addOutput(videoOutput)

        if let connection = videoOutput.connection(with: .video),
           connection.isVideoOrientationSupported {
            connection.videoOrientation = .portrait
        }

        do {
            try camera.lockForConfiguration()
            if camera.isExposureModeSupported(.locked) {
                camera.exposureMode = .locked
            }
            camera.setExposureTargetBias(-1.0) { _ in }
            camera.unlockForConfiguration()
        } catch {
            print("Exposure lock failed: \(error)")
        }

        session.commitConfiguration()
        videoOutput.setSampleBufferDelegate(self, queue: DispatchQueue(label: "video.queue"))
        session.startRunning()
    }
}

extension CaptureViewController: AVCaptureVideoDataOutputSampleBufferDelegate {
    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }

        // Adapt threshold from the 98th percentile luminance and smooth to reduce flicker.
        let histogramThreshold: Float = renderer.estimateThreshold(pixelBuffer: pixelBuffer, percentile: 0.98)
        let smoothThreshold = smoother.update(value: histogramThreshold)

        renderer.render(pixelBuffer: pixelBuffer, threshold: smoothThreshold)
    }
}
