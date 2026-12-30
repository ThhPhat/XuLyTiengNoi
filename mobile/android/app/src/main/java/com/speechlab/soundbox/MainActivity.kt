package com.speechlab.soundbox

import android.Manifest
import android.app.Activity
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import android.provider.Settings
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.TextView

/**
 * Minimal UI: server URL config (SharedPreferences), shortcut to Notification
 * Listener settings, runtime POST_NOTIFICATIONS permission on Android 13+,
 * a local "test speaker" button, and listener status + last log line.
 */
class MainActivity : Activity() {

    private lateinit var status: TextView
    private lateinit var urlInput: EditText
    private var speaker: SoundboxSpeaker? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val prefs = getSharedPreferences("soundbox", MODE_PRIVATE)

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(48, 48, 48, 48)
        }
        urlInput = EditText(this).apply {
            hint = "http://192.168.x.x:8000"
            setText(prefs.getString("server_url", ""))
            singleLine = true
        }
        status = TextView(this).apply { text = "Listener: chua biet trang thai" }

        root.addView(TextView(this).apply { text = "Server URL:" })
        root.addView(urlInput)
        root.addView(Button(this).apply {
            text = "Luu URL"
            setOnClickListener {
                prefs.edit().putString("server_url", urlInput.text.toString().trim()).apply()
                status.text = "Da luu URL"
            }
        })
        root.addView(Button(this).apply {
            text = "Mo cai dat quyen doc thong bao"
            setOnClickListener {
                startActivity(Intent(Settings.ACTION_NOTIFICATION_LISTENER_SETTINGS))
            }
        })
        root.addView(Button(this).apply {
            text = "Kiem tra loa (LPC+Pitch)"
            setOnClickListener {
                status.text = "Dang tai wav tu server..."
                val url = prefs.getString("server_url", "") ?: ""
                getSpeaker().speakTransfer(url, "Da nhan duoc mot tram hai muoi nghin dong") {
                    runOnUiThread { status.text = "Phat xong (hoac fallback TTS)" }
                }
            }
        })
        root.addView(status)
        setContentView(root)

        if (Build.VERSION.SDK_INT >= 33 &&
            checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED
        ) {
            requestPermissions(arrayOf(Manifest.permission.POST_NOTIFICATIONS), 100)
        }
    }

    private fun getSpeaker(): SoundboxSpeaker {
        if (speaker == null) speaker = SoundboxSpeaker(applicationContext)
        return speaker!!
    }

    override fun onResume() {
        super.onResume()
        val enabled = Settings.Secure.getString(
            contentResolver, "enabled_notification_listeners"
        )?.contains(packageName) == true
        status.text = if (enabled) "Listener: DANG BAT" else "Listener: CHUA BAT (mo cai dat)"
    }

    override fun onDestroy() {
        speaker?.shutdown()
        speaker = null
        super.onDestroy()
    }
}
