// SenseVoice CoreML pipeline adapted from FluidInference/FluidAudio's
// SenseVoiceManager, licensed under Apache-2.0; see LICENSE.FluidAudio.
// Local additions: standalone CLI, persistent JSONL, validation, and CTC times.
import Accelerate
import CoreFoundation
import CoreML
import Darwin
import Foundation

enum RunnerError: LocalizedError {
    case invalid(String)
    var errorDescription: String? {
        switch self { case .invalid(let message): return message }
    }
}

struct Options {
    var modelDirectory = "models/sensevoice-coreml"
    var audioPath: String?
    var language = "auto"
    var useITN = true
    var timestamps = false
    var serve = false
    var ready = false
    var help = false

    init(arguments: [String]) throws {
        var index = 0
        while index < arguments.count {
            let argument = arguments[index]
            switch argument {
            case "--model-dir", "--audio", "--language":
                index += 1
                guard index < arguments.count else {
                    throw RunnerError.invalid("Missing value for \(argument)")
                }
                let value = arguments[index]
                if argument == "--model-dir" { modelDirectory = value }
                if argument == "--audio" { audioPath = value }
                if argument == "--language" { language = value }
            case "--serve": serve = true
            case "--ready": ready = true
            case "--no-itn": useITN = false
            case "--timestamps": timestamps = true
            case "--help", "-h": help = true
            default: throw RunnerError.invalid("Unknown argument: \(argument)")
            }
            index += 1
        }
        if !help {
            guard serve != (audioPath != nil) else {
                throw RunnerError.invalid("Choose exactly one of --serve or --audio PATH")
            }
            guard !ready || serve else { throw RunnerError.invalid("--ready requires --serve") }
            _ = try languageID(language)
        }
    }
}

func languageID(_ language: String) throws -> Int32 {
    switch language {
    case "auto": return 0
    case "zh": return 3
    case "en": return 4
    case "yue": return 7
    case "ja": return 11
    case "ko": return 12
    default: throw RunnerError.invalid("Unsupported language: \(language)")
    }
}

func writeJSON(_ value: [String: Any]) {
    do {
        var data = try JSONSerialization.data(withJSONObject: value, options: [.sortedKeys])
        data.append(0x0A)
        FileHandle.standardOutput.write(data)
    } catch {
        FileHandle.standardOutput.write(Data("{\"ok\":false,\"error\":\"Could not encode response\"}\n".utf8))
    }
}

func secondsSince(_ start: UInt64) -> Double {
    Double(DispatchTime.now().uptimeNanoseconds - start) / 1_000_000_000
}

struct Request {
    var id: Any?
    let audioPath: String
    let language: String
    let useITN: Bool
    let timestamps: Bool

    init(object: [String: Any]) throws {
        id = object["id"]
        guard let path = object["audio_path"] as? String, !path.isEmpty else {
            throw RunnerError.invalid("audio_path must be a nonempty string")
        }
        audioPath = path
        if let value = object["language"], !(value is String) {
            throw RunnerError.invalid("language must be a string")
        }
        language = object["language"] as? String ?? "auto"
        _ = try languageID(language)
        useITN = try Self.boolean(object, key: "use_itn", default: true)
        timestamps = try Self.boolean(object, key: "timestamps", default: false)
    }

    private static func boolean(_ object: [String: Any], key: String, default fallback: Bool) throws -> Bool {
        guard let value = object[key] else { return fallback }
        // NSNumber bridges numeric 0/1 to Bool, so a type check alone is insufficient.
        guard let number = value as? NSNumber, CFGetTypeID(number) == CFBooleanGetTypeID() else {
            throw RunnerError.invalid("\(key) must be a boolean")
        }
        return number.boolValue
    }
}

struct TokenSpan {
    let id: Int
    let startFrame: Int
    var endFrame: Int
}

final class SenseVoice {
    static let sampleRate = 16_000
    static let minimumSamples = 3_200
    static let maximumSamples = 30 * sampleRate
    static let featureDimension = 560
    static let queryFrames = 4
    static let frameSeconds = 0.06

    private let preprocessor: MLModel
    private let encoder: MLModel
    private let vocabulary: [String]
    private let frameBuckets: [Int]

    init(directory: String) throws {
        let base = URL(fileURLWithPath: directory, isDirectory: true)
        vocabulary = try JSONDecoder().decode(
            [String].self, from: Data(contentsOf: base.appendingPathComponent("vocab.json")))
        guard !vocabulary.isEmpty else { throw RunnerError.invalid("Vocabulary is empty") }
        let frontendConfiguration = MLModelConfiguration()
        frontendConfiguration.computeUnits = .cpuOnly
        preprocessor = try MLModel(
            contentsOf: base.appendingPathComponent("SenseVoicePreprocessor.mlmodelc"),
            configuration: frontendConfiguration)
        // The converted FP16 encoder requires ANE; its CPU/GPU path can overflow.
        let encoderConfiguration = MLModelConfiguration()
        encoderConfiguration.computeUnits = .cpuAndNeuralEngine
        encoder = try MLModel(
            contentsOf: base.appendingPathComponent("SenseVoiceSmall.mlmodelc"),
            configuration: encoderConfiguration)
        frameBuckets = Self.acceptedFrameCounts(encoder)
    }

    private static func acceptedFrameCounts(_ model: MLModel) -> [Int] {
        let fallback = [128, 256, 512, 1024, 1800]
        guard let constraint = model.modelDescription.inputDescriptionsByName["speech"]?.multiArrayConstraint
        else { return fallback }
        let shapes: [[NSNumber]]
        switch constraint.shapeConstraint.type {
        case .enumerated: shapes = constraint.shapeConstraint.enumeratedShapes
        case .unspecified: shapes = [constraint.shape]
        default: return fallback
        }
        let counts = Set(shapes.compactMap { $0.count == 3 ? $0[1].intValue : nil }).sorted()
        return counts.isEmpty ? fallback : counts
    }

    private func readAudio(_ path: String) throws -> [Float] {
        let url = URL(fileURLWithPath: path)
        let size = try url.resourceValues(forKeys: [.fileSizeKey]).fileSize ?? 0
        guard size > 0, size % MemoryLayout<Float>.size == 0 else {
            throw RunnerError.invalid("Audio must be nonempty raw little-endian float32 PCM")
        }
        guard size <= Self.maximumSamples * MemoryLayout<Float>.size else {
            throw RunnerError.invalid("Audio exceeds 30 seconds; split before transcription")
        }
        let data = try Data(contentsOf: url, options: .mappedIfSafe)
        guard data.count == size else { throw RunnerError.invalid("Audio changed while reading") }
        let samples = data.withUnsafeBytes { bytes in
            (0..<(size / 4)).map { bytes.loadUnaligned(fromByteOffset: $0 * 4, as: Float.self) }
        }
        guard samples.allSatisfy({ $0.isFinite }) else {
            throw RunnerError.invalid("Audio contains nonfinite float samples")
        }
        return samples
    }

    private func preprocess(_ samples: [Float]) throws -> MLMultiArray {
        // The pinned frontend accepts 3200...480000 waveform samples.
        let count = max(Self.minimumSamples, samples.count)
        let waveform = try MLMultiArray(shape: [1, NSNumber(value: count)], dataType: .float32)
        let pointer = waveform.dataPointer.assumingMemoryBound(to: Float.self)
        for index in 0..<count {
            pointer[index] = index < samples.count ? samples[index] * 32768 : 0
        }
        let input = try MLDictionaryFeatureProvider(dictionary: ["waveform": waveform])
        let output = try preprocessor.prediction(from: input)
        guard let features = output.featureValue(for: "features")?.multiArrayValue,
              features.shape.count == 3, features.shape[0].intValue == 1,
              features.shape[2].intValue == Self.featureDimension,
              features.shape[1].intValue > 0
        else { throw RunnerError.invalid("Preprocessor returned invalid features") }
        return features
    }

    private func scalar(_ value: Int32) throws -> MLMultiArray {
        let array = try MLMultiArray(shape: [1], dataType: .int32)
        array[0] = NSNumber(value: value)
        return array
    }

    private func encode(_ features: MLMultiArray, request: Request) throws -> (MLMultiArray, Int) {
        let frames = features.shape[1].intValue
        let dimension = Self.featureDimension
        guard let bucket = frameBuckets.first(where: { $0 >= frames }) else {
            throw RunnerError.invalid("Audio features exceed encoder capacity; split before transcription")
        }
        let speech = try MLMultiArray(
            shape: [1, NSNumber(value: bucket), NSNumber(value: dimension)], dataType: .float32)
        let pointer = speech.dataPointer.assumingMemoryBound(to: Float.self)
        pointer.initialize(repeating: 0, count: bucket * dimension)
        if features.dataType == .float32,
           features.strides[2].intValue == 1, features.strides[1].intValue == dimension {
            memcpy(pointer, features.dataPointer, frames * dimension * MemoryLayout<Float>.size)
        } else {
            for frame in 0..<frames {
                for column in 0..<dimension {
                    pointer[frame * dimension + column] = features[[0, NSNumber(value: frame), NSNumber(value: column)]].floatValue
                }
            }
        }
        let input = try MLDictionaryFeatureProvider(dictionary: [
            "speech": speech,
            "speech_lengths": try scalar(Int32(frames)),
            "language": try scalar(languageID(request.language)),
            "textnorm": try scalar(request.useITN ? 14 : 15),
        ])
        let output = try encoder.prediction(from: input)
        guard let logits = output.featureValue(for: "ctc_logits")?.multiArrayValue,
              logits.shape.count == 3, logits.shape[0].intValue == 1,
              logits.shape[1].intValue >= frames + Self.queryFrames,
              logits.shape[2].intValue == vocabulary.count
        else { throw RunnerError.invalid("Encoder returned invalid CTC logits") }
        return (logits, frames + Self.queryFrames)
    }

    private func argmax(_ logits: MLMultiArray, frames: Int) throws -> [Int] {
        let width = vocabulary.count
        let rowStride = logits.strides[1].intValue
        let columnStride = logits.strides[2].intValue
        var result: [Int] = []
        result.reserveCapacity(frames)
        var converted = [Float](repeating: 0, count: width)
        for row in 0..<frames {
            var best: vDSP_Length = 0
            var maximum: Float = -.infinity
            if logits.dataType == .float32 {
                let pointer = logits.dataPointer.assumingMemoryBound(to: Float.self) + row * rowStride
                vDSP_maxvi(pointer, vDSP_Stride(columnStride), &maximum, &best, vDSP_Length(width))
                // vDSP returns a physical offset when the input stride exceeds one.
                best /= vDSP_Length(columnStride)
            } else if logits.dataType == .float16 {
                let pointer = logits.dataPointer.assumingMemoryBound(to: Float16.self) + row * rowStride
                for column in 0..<width { converted[column] = Float(pointer[column * columnStride]) }
                vDSP_maxvi(converted, 1, &maximum, &best, vDSP_Length(width))
            } else {
                throw RunnerError.invalid("Encoder logits must be float16 or float32")
            }
            guard maximum.isFinite else {
                throw RunnerError.invalid("Encoder returned nonfinite logits; FP16 requires the Neural Engine")
            }
            result.append(Int(best))
        }
        return result
    }

    private func isText(_ piece: String) -> Bool {
        !(piece.hasPrefix("<|") && piece.hasSuffix("|>"))
            && piece != "<s>" && piece != "</s>" && piece != "<unk>"
    }

    func transcribe(_ request: Request) throws -> [String: Any] {
        let samples = try readAudio(request.audioPath)
        let duration = Double(samples.count) / Double(Self.sampleRate)
        let start = DispatchTime.now().uptimeNanoseconds
        let features = try preprocess(samples)
        let (logits, frames) = try encode(features, request: request)
        let ids = try argmax(logits, frames: frames)
        var spans: [TokenSpan] = []
        var previous = -1
        for frame in Self.queryFrames..<ids.count {
            let id = ids[frame]
            if id != 0, id == previous {
                if !spans.isEmpty { spans[spans.count - 1].endFrame = frame - Self.queryFrames + 1 }
            } else if id != 0 {
                spans.append(TokenSpan(id: id, startFrame: frame - Self.queryFrames, endFrame: frame - Self.queryFrames + 1))
            }
            previous = id
        }
        let textSpans = spans.filter { isText(vocabulary[$0.id]) }
        let text = textSpans.map { vocabulary[$0.id] }.joined()
            .replacingOccurrences(of: "\u{2581}", with: " ")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let languagePiece = vocabulary[ids[0]]
        let detectedLanguage: String
        if languagePiece.hasPrefix("<|"), languagePiece.hasSuffix("|>") {
            detectedLanguage = String(languagePiece.dropFirst(2).dropLast(2))
        } else { detectedLanguage = "unknown" }
        var response: [String: Any] = [
            "ok": true, "text": text, "language": detectedLanguage,
            "duration": duration, "inference_seconds": secondsSince(start),
        ]
        if let id = request.id { response["id"] = id }
        if request.timestamps {
            response["timing_kind"] = "ctc"
            response["tokens"] = textSpans.map { span -> [String: Any] in
                ["text": vocabulary[span.id].replacingOccurrences(of: "\u{2581}", with: " "),
                 "start": min(duration, Double(span.startFrame) * Self.frameSeconds),
                 "end": min(duration, Double(span.endFrame) * Self.frameSeconds)]
            }
        }
        return response
    }
}

func processLine(_ line: String, runner: SenseVoice) {
    var requestID: Any?
    do {
        guard let object = try JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any] else {
            throw RunnerError.invalid("Request must be a JSON object")
        }
        requestID = object["id"]
        let request = try Request(object: object)
        writeJSON(try runner.transcribe(request))
    } catch {
        var response: [String: Any] = ["ok": false, "error": error.localizedDescription]
        if let id = requestID { response["id"] = id }
        writeJSON(response)
    }
}

let usage = """
Usage: sensevoice-coreml --model-dir DIR (--audio FILE.f32 | --serve) [OPTIONS]

  --audio FILE.f32  Transcribe raw 16 kHz mono little-endian float32 PCM, <=30 s.
  --serve           Read one request per stdin line and emit one JSON response.
  --ready           Emit readiness JSON after loading in --serve mode.
  --model-dir DIR   Model directory (default: models/sensevoice-coreml).
  --language CODE   auto, zh, en, yue, ja, ko (default: auto).
  --no-itn          Disable inverse text normalization.
  --timestamps      Include approximate CTC token activation times.

JSONL request: {"id":"1","audio_path":"/path/audio.f32","language":"auto","use_itn":true,"timestamps":true}

Models stay loaded in --serve mode. Each output line is immediately written.
Errors have ok:false and error; per-request errors do not stop the server.
"""

do {
    let options = try Options(arguments: Array(CommandLine.arguments.dropFirst()))
    if options.help {
        print(usage)
    } else {
        let loadStart = DispatchTime.now().uptimeNanoseconds
        let runner = try SenseVoice(directory: options.modelDirectory)
        if options.serve {
            if options.ready { writeJSON(["ok": true, "ready": true, "load_seconds": secondsSince(loadStart)]) }
            while let line = readLine() {
                autoreleasepool { processLine(line, runner: runner) }
            }
        } else if let path = options.audioPath {
            let request = try Request(object: [
                "audio_path": path, "language": options.language,
                "use_itn": options.useITN, "timestamps": options.timestamps,
            ])
            writeJSON(try runner.transcribe(request))
        }
    }
} catch {
    writeJSON(["ok": false, "error": error.localizedDescription])
    exit(1)
}
