package com.speechlab.soundbox

import android.content.Context
import android.media.AudioAttributes
import android.media.AudioFocusRequest
import android.media.AudioManager
import android.media.MediaPlayer
import android.speech.tts.TextToSpeech
import android.util.Log
import java.io.File
import java.net.HttpURLConnection
import java.net.URL
import java.net.URLEncoder
import java.util.Locale

/**
 * Fetches GET {server}/api/tts?text=... to a cache file and plays it via
 * MediaPlayer with proper AudioFocus; falls back to TextToSpeech (vi-VN) when
 * the server is unreachable. Always releases the player and abandons focus.
 */
class SoundboxSpeaker(private val context: Context) {

    private val audioManager = context.getSystemService(Context.AUDIO_SERVICE) as AudioManager
    private var focusRequest: AudioFocusRequest? = null
    private var player: MediaPlayer? = null
    private var fallbackTts: TextToSpeech? = null

    private fun requestFocus(): Boolean {
        val attrs = AudioAttributes.Builder()
            .setUsage(AudioAttributes.USAGE_MEDIA)
            .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
            .build()
        val req = AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT_MAY_DUCK)
            .setAudioAttributes(attrs)
            .build()
        focusRequest = req
        return audioManager.requestAudioFocus(req) == AudioManager.AUDIOFOCUS_REQUEST_GRANTED
    }

    private fun releaseAll() {
        player?.let { p ->
            try {
                if (p.isPlaying) p.stop()
            } catch (_: IllegalStateException) { }
            p.release()
        }
        player = null
        focusRequest?.let { audioManager.abandonAudioFocusRequest(it) }
        focusRequest = null
    }

    fun fetchTtsWav(serverUrl: String, text: String): File? {
        return try {
            val enc = URLEncoder.encode(text, "UTF-8")
            val conn = URL("$serverUrl/api/tts?text=$enc&rate=1.0&pitch_scale=1.0")
                .openConnection() as HttpURLConnection
            conn.connectTimeout = 4000
            conn.readTimeout = 8000
            if (conn.responseCode != 200) {
                conn.disconnect(); return null
            }
            val out = File(context.cacheDir, "tts_${System.currentTimeMillis()}.wav")
            conn.inputStream.use { input -> out.outputStream().use { output -> input.copyTo(output) } }
            conn.disconnect()
            out
        } catch (e: Exception) {
            Log.w("SoundboxSpeaker", "fetchTtsWav failed: ${e.message}")
            null
        }
    }

    fun speakTransfer(serverUrl: String, text: String, onDone: (() -> Unit)? = null) {
        if (!requestFocus()) { onDone?.invoke(); return }
        val wav = fetchTtsWav(serverUrl, text)
        if (wav != null) {
            try {
                val p = MediaPlayer()
                player = p
                p.setDataSource(wav.absolutePath)
                p.setOnCompletionListener {
                    releaseAll(); wav.delete(); onDone?.invoke()
                }
                p.setOnErrorListener { _, _, _ ->
                    releaseAll(); onDone?.invoke(); true
                }
                p.prepare()
                p.start()
                return
            } catch (e: Exception) {
                Log.w("SoundboxSpeaker", "playback failed: ${e.message}")
                releaseAll()
            }
        }
        speakFallback(text, onDone)
    }

    private fun speakFallback(text: String, onDone: (() -> Unit)?) {
        // release any previous fallback TTS before creating a new instance (leak guard)
        fallbackTts?.stop()
        fallbackTts?.shutdown()
        fallbackTts = null
        fallbackTts = TextToSpeech(context) { status ->
            if (status == TextToSpeech.SUCCESS) {
                fallbackTts?.language = Locale("vi", "VN")
                fallbackTts?.setOnUtteranceProgressListener(object :
                    android.speech.tts.UtteranceProgressListener() {
                    override fun onDone(utteranceId: String?) { onDone?.invoke() }
                    override fun onError(utteranceId: String?) { onDone?.invoke() }
                    override fun onStart(utteranceId: String?) {}
                })
                fallbackTts?.speak(text, TextToSpeech.QUEUE_ADD, null, "soundbox")
            } else {
                onDone?.invoke()
            }
        }
    }

    fun shutdown() {
        releaseAll()
        fallbackTts?.stop()
        fallbackTts?.shutdown()
        fallbackTts = null
    }
}
