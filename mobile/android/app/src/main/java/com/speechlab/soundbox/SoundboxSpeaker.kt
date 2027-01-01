package com.speechlab.soundbox

import android.content.Context
import android.os.Build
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

data class VoiceSettings(val voice: String, val rate: Float, val pitch: Float) {
    companion object {
        fun load(context: Context): VoiceSettings {
            val prefs = context.getSharedPreferences("soundbox", Context.MODE_PRIVATE)
            return VoiceSettings(prefs.getString("voice", null) ?: "speaker_01",
                prefs.getFloat("rate", 1f), prefs.getFloat("pitch_scale", 1f))
        }
    }
}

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

    @Volatile private var closed = false
    private val legacyListener = AudioManager.OnAudioFocusChangeListener { }

    @Suppress("DEPRECATION")
    private fun requestFocus(): Boolean {
        if (Build.VERSION.SDK_INT < 26) {
            return audioManager.requestAudioFocus(legacyListener, AudioManager.STREAM_MUSIC,
                AudioManager.AUDIOFOCUS_GAIN_TRANSIENT_MAY_DUCK) == AudioManager.AUDIOFOCUS_REQUEST_GRANTED
        }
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
        if (Build.VERSION.SDK_INT >= 26) {
            focusRequest?.let { audioManager.abandonAudioFocusRequest(it) }
        } else {
            @Suppress("DEPRECATION")
            audioManager.abandonAudioFocus(legacyListener)
        }
        focusRequest = null
    }

    fun fetchTtsWav(serverUrl: String, text: String, settings: VoiceSettings): File? {
        return try {
            val enc = URLEncoder.encode(text, "UTF-8")
            val conn = URL("$serverUrl/api/tts?text=$enc&voice=${settings.voice}&rate=${settings.rate}&pitch_scale=${settings.pitch}")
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

    fun speakTransfer(serverUrl: String, text: String,
                      settings: VoiceSettings = VoiceSettings.load(context),
                      preview: ((Boolean) -> Unit)? = null) {
        if (closed) return
        val wav = fetchTtsWav(serverUrl, text, settings)
        if (closed || !requestFocus()) { wav?.delete(); preview?.invoke(false); return }
        if (wav != null) {
            try {
                val p = MediaPlayer()
                player = p
                p.setDataSource(wav.absolutePath)
                p.setOnCompletionListener {
                    releaseAll(); wav.delete(); preview?.invoke(true)
                }
                p.setOnErrorListener { _, _, _ ->
                    releaseAll(); wav.delete(); preview?.invoke(false); true
                }
                p.prepare()
                p.start()
                return
            } catch (e: Exception) {
                Log.w("SoundboxSpeaker", "playback failed: ${e.message}")
                releaseAll()
            }
        }
        wav?.delete()
        if (preview != null) {
            releaseAll()
            preview(false)
        } else {
            speakFallback(text) { releaseAll() }
        }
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
        closed = true
        releaseAll()
        fallbackTts?.stop()
        fallbackTts?.shutdown()
        fallbackTts = null
    }
}
