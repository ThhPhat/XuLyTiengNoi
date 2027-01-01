package com.speechlab.soundbox

import android.app.Notification
import android.service.notification.NotificationListenerService
import android.service.notification.StatusBarNotification
import android.util.Log
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.Executors
import org.json.JSONObject

/**
 * Reads bank-app notifications, dedups them (30 s TTL), POSTs /api/notify to
 * the Soundbox server and (optionally) speaks locally via SoundboxSpeaker.
 * Skips FLAG_GROUP_SUMMARY / FLAG_ONGOING_EVENT notifications that Android
 * fans out in addition to the real message (prevents double reads).
 */
class BankNotificationListener : NotificationListenerService() {

    companion object {
        const val TAG = "BankNotificationListener"
        val BANK_PACKAGES = setOf(
            "com.VCB", "com.vietcombank.mobile", "vn.com.vietcombank",
            "com.mbmobile", "com.mb.bank", "vn.com.techcombank.bb.app",
            "mobile.acb.com.vn", "com.vnpay.bidv", "com.tpb.mb.gprsandroid",
            "com.vnpay.vpbankonline", "com.mservice.momotransfer",
            "vn.com.vng.zalopay",
        )
        const val TTL_MS = 30_000L
    }

    private val executor = Executors.newSingleThreadExecutor()
    private val lastSeen = ConcurrentHashMap<String, Long>()
    private var speaker: SoundboxSpeaker? = null

    private fun serverUrl(): String {
        val prefs = getSharedPreferences("soundbox", MODE_PRIVATE)
        return prefs.getString("server_url", "http://192.168.1.10:8000") ?: ""
    }

    private fun speakLocallyEnabled(): Boolean =
        getSharedPreferences("soundbox", MODE_PRIVATE).getBoolean("speak_locally", true)

    override fun onNotificationPosted(sbn: StatusBarNotification) {
        val pkg = sbn.packageName ?: return
        val notif: Notification = sbn.notification ?: return
        // group summaries / ongoing progress bars are duplicates or noise
        if ((notif.flags and Notification.FLAG_GROUP_SUMMARY) != 0) return
        if ((notif.flags and Notification.FLAG_ONGOING_EVENT) != 0) return

        val extras = notif.extras
        val title = extras.getCharSequence(Notification.EXTRA_TITLE)?.toString() ?: ""
        // BIG_TEXT is the expanded version — prefer it so long SMS are not truncated
        val text = extras.getCharSequence(Notification.EXTRA_BIG_TEXT)?.toString()
            ?: extras.getCharSequence(Notification.EXTRA_TEXT)?.toString() ?: ""
        val full = (title + " " + text).trim()
        if (full.isEmpty()) return

        val isBank = pkg in BANK_PACKAGES
        val hasMoneyKeyword = Regex("(?i)(vnd|vn[đd]|[đd]ong|\\+\\s*\\d|chuy[êe]n kho[ảa]n)")
            .containsMatchIn(full)
        if (!isBank && !hasMoneyKeyword) return

        val parsed = TransferParser.parseTransfer(full)
        val now = System.currentTimeMillis()
        // sliding-window dedup keyed by content only: prune entries older than
        // TTL, so an SMS at 29.9s and a repeat at 30.1s is NOT wrongly allowed
        lastSeen.entries.removeIf { now - it.value > TTL_MS }
        val prev = lastSeen[parsed.dedupKey]
        if (prev != null) return
        lastSeen[parsed.dedupKey] = now
        if (lastSeen.size > 200) lastSeen.clear()

        if (!parsed.isTransfer) {
            Log.d(TAG, "skipped (${parsed.reason}): $full")
            return
        }

        val settings = VoiceSettings.load(this)
        val body = JSONObject().apply {
            put("voice", settings.voice)
            put("rate", settings.rate.toDouble())
            put("pitch_scale", settings.pitch.toDouble())
            put("text", full)
            put("source", "android-$pkg".take(40))
            put("force", false)
            put("announce_outgoing", false)
        }
        executor.execute {
            postNotify(body)
            if (speakLocallyEnabled() && parsed.speechText.isNotEmpty()) {
                getSpeaker().speakTransfer(serverUrl(), parsed.speechText, settings)
            }
        }
    }

    private fun getSpeaker(): SoundboxSpeaker {
        if (speaker == null) speaker = SoundboxSpeaker(applicationContext)
        return speaker!!
    }

    private fun postNotify(body: JSONObject) {
        try {
            val conn = URL("${serverUrl()}/api/notify").openConnection() as HttpURLConnection
            conn.requestMethod = "POST"
            conn.connectTimeout = 5000
            conn.readTimeout = 5000
            conn.doOutput = true
            conn.setRequestProperty("Content-Type", "application/json; charset=utf-8")
            conn.outputStream.use { it.write(body.toString().toByteArray(Charsets.UTF_8)) }
            val code = conn.responseCode
            conn.disconnect()
            Log.d(TAG, "POST /api/notify -> $code")
        } catch (e: Exception) {
            Log.w(TAG, "postNotify failed: ${e.message}")
        }
    }

    override fun onDestroy() {
        speaker?.shutdown()
        speaker = null
        executor.shutdown()
        super.onDestroy()
    }
}
