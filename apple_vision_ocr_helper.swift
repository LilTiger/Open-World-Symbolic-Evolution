import Foundation
import Vision
import ImageIO

struct Hit: Codable {
    let orient: String
    let text: String
    let conf: Float
}

struct Response: Codable {
    let path: String
    let ok: Bool
    let hits: [Hit]
    let error: String?
}

func recognize(cgImage: CGImage, orientation: CGImagePropertyOrientation, orientName: String) -> [Hit] {
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.recognitionLanguages = ["en-US", "zh-Hans"]
    request.usesLanguageCorrection = false
    request.minimumTextHeight = 0.05
    if #available(macOS 13.0, *) {
        request.revision = VNRecognizeTextRequestRevision3
    }
    let handler = VNImageRequestHandler(cgImage: cgImage, orientation: orientation, options: [:])
    do {
        try handler.perform([request])
    } catch {
        return []
    }
    guard let results = request.results else { return [] }
    var out: [Hit] = []
    for obs in results {
        if let cand = obs.topCandidates(1).first {
            let trimmed = cand.string.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty {
                out.append(Hit(orient: orientName, text: trimmed, conf: cand.confidence))
            }
        }
    }
    return out
}

func processPath(_ path: String) -> Response {
    let url = URL(fileURLWithPath: path)
    guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
          let cgImg = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
        return Response(path: path, ok: false, hits: [], error: "failed_to_load_image")
    }
    let orientations: [(CGImagePropertyOrientation, String)] = [
        (.up, "rot_0"),
        (.right, "rot_90"),
        (.down, "rot_180"),
        (.left, "rot_270"),
    ]
    var allHits: [Hit] = []
    for (ori, name) in orientations {
        allHits.append(contentsOf: recognize(cgImage: cgImg, orientation: ori, orientName: name))
    }
    return Response(path: path, ok: true, hits: allHits, error: nil)
}

let encoder = JSONEncoder()
while let line = readLine() {
    var shouldQuit = false
    autoreleasepool {
        let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty { return }
        if trimmed == "__QUIT__" {
            shouldQuit = true
            return
        }
        let resp = processPath(trimmed)
        if let data = try? encoder.encode(resp), let s = String(data: data, encoding: .utf8) {
            print(s)
            fflush(stdout)
        }
    }
    if shouldQuit { break }
}
