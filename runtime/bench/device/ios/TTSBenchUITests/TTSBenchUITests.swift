// TTSBenchUITests: the XCUITest runner for TTSBench (../../README.md), for a phone on a cable (`xcodebuild test`) and
// for device clouds without a host shell. Swift, with public tests named testCase00 ...: some clouds find tests by
// their exported symbols, so the class and its tests are public and the target is built unoptimised (project file).
//
// It runs the cases in ttsbench-cases.json, which ../../build.sh writes and the build copies into this test bundle
// (TTSBENCH_CASES). Each case is its own test (testCase00, testCase01, ...; the unused ones are skipped), so a
// per-test time limit applies per case. A case is one launch of TTSBench with the case's arguments and
// TTSBENCH_HOLD=1: the app runs it, shows the row in its "ttsbench.result" element and waits; the runner reads the
// row, writes it out and terminates the app. A process per case, so no engine starts from another one's memory.
//
// The row goes out in numbered pieces ("TTSBENCH_ROW <run> <case> <i>/<n> <piece>|") on the runner's stdout and in
// NSLog, and whole as a test attachment; ../../collect.py rebuilds results.jsonl from whichever log there is. A case
// that ends without a row (killed, crashed, timed out) gets a "no result" row, and fails.
import UIKit
import XCTest

private final class BundleMarker {}

private let config: [String: Any]? = {
    guard let url = Bundle(for: BundleMarker.self).url(forResource: "ttsbench-cases", withExtension: "json"),
          let data = try? Data(contentsOf: url),
          let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
    else { return nil }
    return obj
}()

private func machine() -> String {
    var u = utsname()
    uname(&u)
    return withUnsafeBytes(of: &u.machine) { String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self) }
}

// The row in 800-character pieces: the device log cuts long lines.
private func writeRow(_ token: String, _ label: String, _ row: String) {
    let chars = Array(row), piece = 800, n = (chars.count + piece - 1) / piece
    for i in 0..<n {
        let p = String(chars[(i * piece)..<min(chars.count, (i + 1) * piece)])
        let line = "TTSBENCH_ROW \(token) \(label) \(i + 1)/\(n) \(p)|"
        print(line)
        NSLog("%@", line)
    }
    fflush(stdout)
}

private func json(_ obj: [String: Any]) -> String {
    guard let d = try? JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys]) else { return "{}" }
    return String(decoding: d, as: UTF8.self)
}

public final class TTSBenchUITests: XCTestCase {
    override public func setUp() {
        continueAfterFailure = false
    }

    private func runCase(_ index: Int) throws {
        guard let cfg = config, let cases = cfg["cases"] as? [[String: Any]] else {
            XCTFail("no ttsbench-cases.json in the test bundle (build with TTSBENCH_CASES)")
            return
        }
        if index >= cases.count { throw XCTSkip("no case \(index) (\(cases.count) cases)") }

        let c = cases[index]
        let token = cfg["run_id"] as? String ?? "-"
        let label = c["label"] as? String ?? "case-\(index)"
        let t = (c["timeout_s"] as? NSNumber)?.doubleValue ?? 0
        let timeout = t > 0 ? t : 1800
        let cool = (cfg["cooldown_s"] as? NSNumber)?.doubleValue ?? 0
        if index > 0 && cool > 0 { Thread.sleep(forTimeInterval: cool) }

        let app = XCUIApplication()
        app.launchArguments = c["args"] as? [String] ?? []
        app.launchEnvironment = ["TTSBENCH_HOLD": "1", "TTSBENCH_TOKEN": token]
        let start = Date()
        app.launch()

        // Poll rather than waitForExistence alone, so a crashed or killed app is noticed at once instead of at the
        // timeout.
        let result = app.staticTexts.matching(identifier: "ttsbench.result").firstMatch
        var row: String?
        var why: String?
        while true {
            if result.waitForExistence(timeout: 10) {
                row = result.label
                break
            }
            if app.state == .notRunning {
                why = "the app stopped: killed or crashed"
                break
            }
            if -start.timeIntervalSinceNow > timeout {
                why = String(format: "no row after %.0f s (the case's timeout)", timeout)
                break
            }
        }
        if let r = row, r.hasPrefix("TTSBENCH_NO_ROW") {
            why = "the case wrote no row (\(r))"
            row = nil
        }
        let out = row ?? json([
            "schema": "ttsbench/2",
            "run_id": token,
            "case": label,
            "device": ["platform": "ios", "machine": machine(), "os": UIDevice.current.systemVersion],
            "engine": c["engine"] as? String ?? "",
            "status": "no result: " + (why ?? "unknown"),
        ])
        writeRow(token, label, out)
        let a = XCTAttachment(string: out)
        a.name = "ttsbench-row-" + label
        a.lifetime = .keepAlways
        add(a)
        app.terminate()
        if let why { XCTFail("\(label): \(why)") }
    }

    // One test per case slot, run in name order. Unused slots are skipped.
    public func testCase00() throws { try runCase(0) }
    public func testCase01() throws { try runCase(1) }
    public func testCase02() throws { try runCase(2) }
    public func testCase03() throws { try runCase(3) }
    public func testCase04() throws { try runCase(4) }
    public func testCase05() throws { try runCase(5) }
    public func testCase06() throws { try runCase(6) }
    public func testCase07() throws { try runCase(7) }
    public func testCase08() throws { try runCase(8) }
    public func testCase09() throws { try runCase(9) }
    public func testCase10() throws { try runCase(10) }
    public func testCase11() throws { try runCase(11) }
    public func testCase12() throws { try runCase(12) }
    public func testCase13() throws { try runCase(13) }
    public func testCase14() throws { try runCase(14) }
    public func testCase15() throws { try runCase(15) }
    public func testCase16() throws { try runCase(16) }
    public func testCase17() throws { try runCase(17) }
    public func testCase18() throws { try runCase(18) }
    public func testCase19() throws { try runCase(19) }
    public func testCase20() throws { try runCase(20) }
    public func testCase21() throws { try runCase(21) }
    public func testCase22() throws { try runCase(22) }
    public func testCase23() throws { try runCase(23) }
}
