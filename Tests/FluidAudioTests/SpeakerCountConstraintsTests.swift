import XCTest

@testable import FluidAudio

@available(macOS 14.0, iOS 17.0, *)
final class SpeakerCountConstraintsTests: XCTestCase {

    // MARK: - Basic Resolution Tests

    func testResolveWithNoConstraintsReturnsDefaults() {
        let result = SpeakerCountConstraints.resolve(
            numEmbeddings: 100,
            numSpeakers: nil,
            minSpeakers: nil,
            maxSpeakers: nil
        )
        XCTAssertNil(result.numSpeakers)
        XCTAssertEqual(result.minSpeakers, 1)
        XCTAssertEqual(result.maxSpeakers, 100)
    }

    func testResolveWithNumSpeakersOverridesMinMax() {
        let result = SpeakerCountConstraints.resolve(
            numEmbeddings: 100,
            numSpeakers: 3,
            minSpeakers: 1,
            maxSpeakers: 10
        )
        XCTAssertEqual(result.numSpeakers, 3)
        XCTAssertEqual(result.minSpeakers, 3)
        XCTAssertEqual(result.maxSpeakers, 3)
    }

    func testResolveClampsSpeakerCountToEmbeddings() {
        let result = SpeakerCountConstraints.resolve(
            numEmbeddings: 5,
            numSpeakers: nil,
            minSpeakers: 2,
            maxSpeakers: 20
        )
        XCTAssertEqual(result.minSpeakers, 2)
        XCTAssertEqual(result.maxSpeakers, 5)
    }

    /// Note: If minSpeakers > maxSpeakers, minSpeakers is clamped to maxSpeakers.
    /// This prevents crashes but may not reflect user intent.
    func testResolveEnforcesMinNotGreaterThanMax() {
        let result = SpeakerCountConstraints.resolve(
            numEmbeddings: 100,
            numSpeakers: nil,
            minSpeakers: 10,
            maxSpeakers: 5
        )
        XCTAssertEqual(result.minSpeakers, 5)
        XCTAssertEqual(result.maxSpeakers, 5)
    }

    // MARK: - Boundary Condition Tests (Expert Panel: Wiegers)

    func testResolveWithZeroNumSpeakersClampsToOne() {
        let result = SpeakerCountConstraints.resolve(
            numEmbeddings: 100,
            numSpeakers: 0,
            minSpeakers: nil,
            maxSpeakers: nil
        )
        XCTAssertEqual(result.minSpeakers, 1)
        XCTAssertEqual(result.maxSpeakers, 1)
    }

    func testResolveWithNegativeNumSpeakersClampsToOne() {
        let result = SpeakerCountConstraints.resolve(
            numEmbeddings: 100,
            numSpeakers: -5,
            minSpeakers: nil,
            maxSpeakers: nil
        )
        XCTAssertEqual(result.minSpeakers, 1)
        XCTAssertEqual(result.maxSpeakers, 1)
    }

    func testResolveWithZeroMinSpeakersClampsToOne() {
        let result = SpeakerCountConstraints.resolve(
            numEmbeddings: 100,
            numSpeakers: nil,
            minSpeakers: 0,
            maxSpeakers: 5
        )
        XCTAssertEqual(result.minSpeakers, 1)
    }

    func testResolveWithNegativeMinSpeakersClampsToOne() {
        let result = SpeakerCountConstraints.resolve(
            numEmbeddings: 100,
            numSpeakers: nil,
            minSpeakers: -3,
            maxSpeakers: 5
        )
        XCTAssertEqual(result.minSpeakers, 1)
    }

    // MARK: - Adjustment Tests

    func testNeedsAdjustmentWhenBelowMin() {
        let result = SpeakerCountConstraints.resolve(
            numEmbeddings: 100,
            numSpeakers: nil,
            minSpeakers: 5,
            maxSpeakers: 10
        )
        XCTAssertTrue(result.needsAdjustment(detectedCount: 3))
        XCTAssertEqual(result.targetCount(detectedCount: 3), 5)
    }

    func testNeedsAdjustmentWhenAboveMax() {
        let result = SpeakerCountConstraints.resolve(
            numEmbeddings: 100,
            numSpeakers: nil,
            minSpeakers: 2,
            maxSpeakers: 5
        )
        XCTAssertTrue(result.needsAdjustment(detectedCount: 8))
        XCTAssertEqual(result.targetCount(detectedCount: 8), 5)
    }

    func testNoAdjustmentWhenWithinBounds() {
        let result = SpeakerCountConstraints.resolve(
            numEmbeddings: 100,
            numSpeakers: nil,
            minSpeakers: 2,
            maxSpeakers: 5
        )
        XCTAssertFalse(result.needsAdjustment(detectedCount: 3))
        XCTAssertEqual(result.targetCount(detectedCount: 3), 3)
    }

    // MARK: - Detected Count

    func testMaximumIgnoresWarmStartClustersThatVBxEmptied() {
        let constraints = SpeakerCountConstraints.resolve(
            numEmbeddings: 500, numSpeakers: nil, minSpeakers: nil, maxSpeakers: 20)
        let weights = [0.6, 0.4] + [Double](repeating: 1e-12, count: 48)

        let detected = constraints.detectedCount(warmStartClusters: 50, mixtureWeights: weights)

        XCTAssertEqual(detected, 2)
        XCTAssertFalse(constraints.needsAdjustment(detectedCount: detected))
    }

    func testMaximumAppliesToRemainingSpeakers() {
        let constraints = SpeakerCountConstraints.resolve(
            numEmbeddings: 500, numSpeakers: nil, minSpeakers: nil, maxSpeakers: 20)
        let weights = [Double](repeating: 0.02, count: 50)

        let detected = constraints.detectedCount(warmStartClusters: 50, mixtureWeights: weights)

        XCTAssertTrue(constraints.needsAdjustment(detectedCount: detected))
        XCTAssertEqual(constraints.targetCount(detectedCount: detected), 20)
    }

    func testExactCountMustMatchWarmStartAndRemainingSpeakers() {
        let constraints = SpeakerCountConstraints.resolve(
            numEmbeddings: 500, numSpeakers: 3, minSpeakers: nil, maxSpeakers: nil)
        func needsAdjustment(_ warmStart: Int, _ weights: [Double]) -> Bool {
            constraints.needsAdjustment(
                detectedCount: constraints.detectedCount(warmStartClusters: warmStart, mixtureWeights: weights))
        }

        XCTAssertFalse(needsAdjustment(3, [0.3, 0.3, 0.4]))
        XCTAssertTrue(needsAdjustment(3, [0.5, 0.5, 1e-12]))
        XCTAssertTrue(needsAdjustment(5, [0.3, 0.3, 0.4, 1e-12, 1e-12]))
    }

    // MARK: - Warm Start Limit

    func testHierarchicalClusteringMergesClosestClustersDownToLimit() throws {
        // Four directions, two of them close to each other, none within the threshold.
        let embeddings: [[Double]] = [[1, 0], [0.8, 0.6], [-1, 0], [0, -1]]

        let unlimited = try AHCClustering().cluster(embeddingFeatures: embeddings, threshold: 0.99)
        let limited = try AHCClustering().cluster(embeddingFeatures: embeddings, threshold: 0.99, maxClusters: 3)

        XCTAssertEqual(unlimited, [0, 1, 2, 3])
        XCTAssertEqual(limited, [0, 0, 1, 2])
    }

    func testHierarchicalClusteringBoundsUnrelatedEmbeddings() throws {
        var rng = KMeansClustering.SeededRNG(seed: 11)
        let embeddings = (0..<400).map { _ in (0..<64).map { _ in Double.random(in: -1...1, using: &rng) } }

        let clusters = try AHCClustering().cluster(embeddingFeatures: embeddings, threshold: 0.99)

        XCTAssertEqual(Set(clusters), Set(0..<AHCClustering.maxClusters))
    }
}
