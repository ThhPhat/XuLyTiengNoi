//
//  SoundboxManager.swift
//  Soundbox — iOS 16+
//
//  Plays transfer announcements from the LAN Soundbox server.
//  AVAudioSession(.playback, .spokenAudio, .duckOthers) so the Mute switch
//  does not silence playback; SSE via URLSessionDataDelegate; falls back to
//  AVSpeechSynthesizer (vi-VN) when the server is unreachable.
//
//  HONEST LIMIT: this file has NEVER been compiled — the build machine is a
//  Windows PC without macOS/Xcode. Review it manually; build in Xcode on a Mac.
//

import AVFoundation
import Foundation

struct SSEEnvelope: Codable {
    let type: String
    let data: TransferEvent
}

struct TransferEvent: Codable {
    let id: String?
    let bank: String?
    let direction: String?
    let amountVnd: Int?
    let speechText: String?
    let audioUrl: String?

    enum CodingKeys: String, CodingKey {
        case id, bank, direction
        case amountVnd = "amount_vnd"
        case speechText = "speech_text"
        case audioUrl = "audio_url"
    }
}

final class SoundboxManager: NSObject, URLSessionDataDelegate, AVAudioPlayerDelegate {

    private let baseURL: URL
    private var sseTask: URLSessionDataTask?
    private var sseSession: URLSession!
    private var buffer = Data()

    private var audioPlayer: AVAudioPlayer?
    private let synthesizer = AVSpeechSynthesizer()
    private var playQueue: [TransferEvent] = []   // FIFO — one at a time
    private var isPlaying = false

    init(baseURL: URL) {
        self.baseURL = baseURL
        super.init()
        let cfg = URLSessionConfiguration.default
        cfg.timeoutIntervalForRequest = 8
        cfg.timeoutIntervalForResource = 60 * 60  // SSE lives long
        // self IS the delegate so urlSession(_:dataTask:didReceive:) streams
        self.sseSession = URLSession(configuration: cfg, delegate: self, delegateQueue: .main)
    }

    // MARK: - Audio session (loa ngoài, không bị Mute switch tắt)

    func activateAudioSession() {
        do {
            try AVAudioSession.sharedInstance().setCategory(
                .playback, mode: .spokenAudio, options: [.duckOthers])
            try AVAudioSession.sharedInstance().setActive(true)
        } catch {
            NSLog("SoundboxManager: audio session error \(error)")
        }
    }

    // MARK: - SSE /api/events (streamed via URLSessionDataDelegate)

    func connectEvents() {
        let url = baseURL.appendingPathComponent("api/events")
        var req = URLRequest(url: url)
        req.setValue("text/event-stream", forHTTPHeaderField: "Accept")
        sseTask = sseSession.dataTask(with: req)
        sseTask?.resume()
    }

    func disconnectEvents() {
        sseTask?.cancel()
        sseTask = nil
        buffer.removeAll()
    }

    /// URLSessionDataDelegate — receives SSE bytes incrementally.
    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask,
                    didReceive data: Data) {
        buffer.append(data)
        // SSE events are separated by a blank line
        while let range = buffer.range(of: Data("\n\n".utf8)) {
            let chunk = buffer.subdata(in: buffer.startIndex..<range.lowerBound)
            buffer.removeSubrange(buffer.startIndex..<range.upperBound)
            parseSSEChunk(chunk)
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask,
                    didCompleteWithError error: Error?) {
        if let error {
            NSLog("SoundboxManager: SSE ended: \(error.localizedDescription)")
        }
    }

    private func parseSSEChunk(_ chunk: Data) {
        guard let text = String(data: chunk, encoding: .utf8) else { return }
        var eventName = ""
        var dataLines: [String] = []
        for line in text.split(separator: "\n") {
            if line.hasPrefix("event:") {
                eventName = line.dropFirst(6).trimmingCharacters(in: .whitespaces)
            } else if line.hasPrefix("data:") {
                dataLines.append(line.dropFirst(5).trimmingCharacters(in: .whitespaces))
            }
        }
        guard eventName == "transfer", let payload = dataLines.joined(separator: "\n").data(using: .utf8),
              let envelope = try? JSONDecoder().decode(SSEEnvelope.self, from: payload) else {
            return
        }
        enqueue(envelope.data)
    }

    // MARK: - FIFO playback queue

    func enqueue(_ event: TransferEvent) {
        playQueue.append(event)
        drainQueue()
    }

    private func drainQueue() {
        guard !isPlaying, let event = playQueue.first else { return }
        isPlaying = true
        playQueue.removeFirst()

        if let rel = event.audioUrl, let url = URL(string: baseURL.absoluteString + rel) {
            currentSpeech = event.speechText ?? ""
            playRemote(url) { [weak self] in
                self?.isPlaying = false
                self?.drainQueue()
            }
        } else if let text = event.speechText {
            speakFallback(text) { [weak self] in
                self?.isPlaying = false
                self?.drainQueue()
            }
        } else {
            isPlaying = false
        }
    }

    private func playRemote(_ url: URL, completion: @escaping () -> Void) {
        let task = sseSession.downloadTask(with: url) { [weak self] location, _, error in
            guard let self, error == nil, let location else {
                // read the speech of the CURRENT event (queue head was consumed)
                self?.speakFallback(self?.currentSpeech ?? "", completion: completion)
                return
            }
            // Copy the temp file into Data BEFORE leaving the callback: the
            // downloadTask temp location is deleted once this closure returns.
            let data = (try? Data(contentsOf: location)) ?? Data()
            try? FileManager.default.removeItem(at: location)
            guard !data.isEmpty, let player = try? AVAudioPlayer(data: data) else {
                self.speakFallback(self.currentSpeech, completion: completion)
                return
            }
            self.audioPlayer = player
            player.delegate = self
            self.pendingCompletion = completion
            player.play()
        }
        task.resume()
    }

    private var pendingCompletion: (() -> Void)?

    /// Speech text of the event currently being played (queue head was consumed
    /// in drainQueue, so playRemote needs it stashed before async callbacks).
    private var currentSpeech: String = ""

    private func speakFallback(_ text: String, completion: @escaping () -> Void) {
        guard !text.isEmpty else { completion(); return }
        let utterance = AVSpeechUtterance(string: text)
        utterance.voice = AVSpeechSynthesisVoice(language: "vi-VN")
        utterance.rate = 0.5
        synthesizer.speak(utterance)
        DispatchQueue.main.asyncAfter(deadline: .now() + 4.0, execute: completion)
    }

    // MARK: - Direct TTS fetch (GET /api/tts)

    func fetchAndSpeak(text: String, voice: String = "speaker_01", rate: Double = 1, pitch: Double = 1) {
        var comps = URLComponents(
            url: baseURL.appendingPathComponent("api/tts"),
            resolvingAgainstBaseURL: false)!
        comps.queryItems = [
            URLQueryItem(name: "text", value: text),
            URLQueryItem(name: "voice", value: voice),
            URLQueryItem(name: "rate", value: String(rate)),
            URLQueryItem(name: "pitch_scale", value: String(pitch)),
        ]
        currentSpeech = text
        let task = sseSession.downloadTask(with: comps.url!) { [weak self] location, _, error in
            guard let self, error == nil, let location,
                  let data = try? Data(contentsOf: location),
                  let player = try? AVAudioPlayer(data: data) else {
                self?.speakFallback(text) {}
                return
            }
            self.audioPlayer = player
            player.delegate = self
            player.play()
        }
        task.resume()
    }

    // MARK: - AVAudioPlayerDelegate

    func audioPlayerDidFinishPlaying(_ player: AVAudioPlayer, successfully flag: Bool) {
        pendingCompletion?()
        pendingCompletion = nil
    }

    /// Decode errors must ALSO release the queue — otherwise a corrupt WAV
    /// would stall every later announcement.
    func audioPlayerDecodeErrorDidOccur(_ player: AVAudioPlayer, error: Error?) {
        NSLog("SoundboxManager: audio decode error \(error?.localizedDescription ?? "?")")
        pendingCompletion?()
        pendingCompletion = nil
    }
}
