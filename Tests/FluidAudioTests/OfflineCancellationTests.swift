import AVFoundation
import XCTest

@testable import FluidAudio

@available(macOS 14.0, iOS 17.0, *)
final class OfflineCancellationTests: XCTestCase {

    // MARK: - Audio Conversion

    func testConversionStopsWhenCancelledAndRemovesTemporaryFile() async throws {
        let audioURL = try makeAudioFile(seconds: 30)
        defer { try? FileManager.default.removeItem(at: audioURL) }
        let before = temporaryBuffers()

        let task = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            _ = try StreamingAudioSourceFactory().makeDiskBackedSource(from: audioURL, targetSampleRate: 16_000)
        }

        await assertCancelled { try await task.value }
        XCTAssertEqual(temporaryBuffers(), before)
    }

    func testFailedConversionRemovesTemporaryFile() throws {
        let audioURL = try makeAudioFile(seconds: 10, fileType: "flac", formatID: kAudioFormatFLAC)
        defer { try? FileManager.default.removeItem(at: audioURL) }
        let before = temporaryBuffers()

        // Damage the middle of the file: it opens fine and fails part-way through conversion.
        var data = try Data(contentsOf: audioURL)
        let middle = data.count / 2
        data.replaceSubrange(middle..<(middle + data.count / 8), with: repeatElement(0xFF, count: data.count / 8))
        try data.write(to: audioURL)

        XCTAssertThrowsError(
            try StreamingAudioSourceFactory().makeDiskBackedSource(from: audioURL, targetSampleRate: 16_000)
        ) { error in
            XCTAssertTrue(error is StreamingAudioError, "Unexpected error: \(error)")
        }
        XCTAssertEqual(temporaryBuffers(), before)
    }

    func testSuccessfulConversionKeepsFileUntilCleanup() throws {
        let audioURL = try makeAudioFile(seconds: 1)
        defer { try? FileManager.default.removeItem(at: audioURL) }
        let before = temporaryBuffers()

        let source = try StreamingAudioSourceFactory()
            .makeDiskBackedSource(from: audioURL, targetSampleRate: 16_000).source
        XCTAssertEqual(temporaryBuffers().subtracting(before).count, 1)
        XCTAssertGreaterThan(source.sampleCount, 0)

        source.cleanup()
        XCTAssertEqual(temporaryBuffers(), before)
    }

    // MARK: - Clustering and Reconstruction

    func testHierarchicalClusteringStopsPartWayWhenCancelled() async throws {
        var rng = KMeansClustering.SeededRNG(seed: 7)
        let embeddings = (0..<4000).map { _ in (0..<256).map { _ in Double.random(in: -1...1, using: &rng) } }

        let started = expectation(description: "clustering started")
        let task = Task.detached {
            started.fulfill()
            _ = try AHCClustering().cluster(embeddingFeatures: embeddings, threshold: 0.6)
        }
        await fulfillment(of: [started])
        try await Task.sleep(for: .milliseconds(200))
        task.cancel()

        let cancelledAt = Date()
        await assertCancelled { try await task.value }
        XCTAssertLessThan(Date().timeIntervalSince(cancelledAt), 1)
    }

    func testHierarchicalClusteringGroupsWithoutCancellation() throws {
        let clusters = try AHCClustering().cluster(
            embeddingFeatures: [[1, 0], [0.99, 0.01], [0, 1], [0.01, 0.99]],
            threshold: 0.6
        )
        XCTAssertEqual(clusters, [0, 0, 1, 1])
    }

    func testCentroidsAndAssignmentStopWhenCancelled() async {
        let embeddings: [[Double]] = [[1, 0], [0, 1]]
        let withWeights = VBxOutput(
            gamma: [[1, 0], [0, 1]], pi: [0.5, 0.5], hardClusters: [[0, 1]], centroids: [], numClusters: 2, elbos: [])
        let withoutWeights = VBxOutput(
            gamma: [], pi: [], hardClusters: [[0, 1]], centroids: [], numClusters: 2, elbos: [])

        for output in [withWeights, withoutWeights] {
            await assertCancelled {
                try await self.cancelled {
                    _ = try OfflineDiarizerManager().computeCentroids(
                        trainingEmbeddings: embeddings, vbxOutput: output, initialClusters: [0, 1])
                }
            }
        }
        await assertCancelled {
            try await self.cancelled {
                _ = try OfflineDiarizerManager().assignEmbeddings(
                    embeddingFeatures: embeddings, centroids: embeddings)
            }
        }
    }

    func testKMeansStopsWhenCancelled() async {
        await assertCancelled {
            try await self.cancelled {
                _ = try KMeansClustering.clusterWithCentroidsNInit(
                    embeddings: [[1, 0], [0.9, 0.1], [0, 1], [0.1, 0.9]],
                    numClusters: 2
                )
            }
        }
    }

    func testReconstructionStopsWhenCancelled() async {
        let segmentation = SegmentationOutput(
            logProbs: [[[0]]],
            speakerWeights: [[[1.0]]],
            numChunks: 1,
            numFrames: 1,
            numSpeakers: 1,
            chunkOffsets: [0],
            frameDuration: 0.1
        )
        await assertCancelled {
            try await self.cancelled {
                _ = try OfflineReconstruction(config: .default).buildSegments(
                    segmentation: segmentation,
                    hardClusters: [[0]],
                    centroids: [[1, 0]]
                )
            }
        }
    }

    // MARK: - Helpers

    private func cancelled(_ work: @escaping @Sendable () throws -> Void) async throws {
        try await Task {
            withUnsafeCurrentTask { $0?.cancel() }
            try work()
        }.value
    }

    private func assertCancelled(
        _ work: () async throws -> Void,
        file: StaticString = #filePath,
        line: UInt = #line
    ) async {
        do {
            try await work()
            XCTFail("Expected cancellation", file: file, line: line)
        } catch {
            XCTAssertTrue(error is CancellationError, "Unexpected error: \(error)", file: file, line: line)
        }
    }

    private func temporaryBuffers() -> Set<String> {
        let names = try? FileManager.default.contentsOfDirectory(
            atPath: FileManager.default.temporaryDirectory.path
        )
        return Set((names ?? []).filter { $0.hasPrefix("fluidaudio-streaming-") })
    }

    private func makeAudioFile(
        seconds: Double,
        fileType: String = "wav",
        formatID: AudioFormatID = kAudioFormatLinearPCM
    ) throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("offline-cancellation-\(UUID().uuidString).\(fileType)")
        let file = try AVAudioFile(
            forWriting: url,
            settings: [AVFormatIDKey: formatID, AVSampleRateKey: 44_100.0, AVNumberOfChannelsKey: 1]
        )
        let frames = AVAudioFrameCount(seconds * file.processingFormat.sampleRate)
        let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: frames))
        buffer.frameLength = frames
        let samples = try XCTUnwrap(buffer.floatChannelData?.pointee)
        var rng = KMeansClustering.SeededRNG(seed: 3)
        for frame in 0..<Int(frames) {
            samples[frame] = Float.random(in: -0.5...0.5, using: &rng)
        }
        try file.write(from: buffer)
        return url
    }
}
