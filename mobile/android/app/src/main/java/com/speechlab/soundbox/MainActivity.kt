package com.speechlab.soundbox

import android.Manifest
import android.app.Activity
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import android.provider.Settings
import android.widget.RadioButton
import android.widget.RadioGroup
import android.widget.ScrollView
import android.widget.SeekBar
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
            setSingleLine(true)
        }
        status = TextView(this).apply { text = "Chưa kiểm tra quyền thông báo" }

        root.addView(TextView(this).apply { text = "Server URL:" })
        root.addView(urlInput)
        val initial = VoiceSettings.load(this)
        val voices = RadioGroup(this).apply { orientation = RadioGroup.HORIZONTAL }
        val first = RadioButton(this).apply { id = android.view.View.generateViewId(); text = "Nam 1" }
        val second = RadioButton(this).apply { id = android.view.View.generateViewId(); text = "Nam 2" }
        voices.addView(first)
        voices.addView(second)
        voices.check(if (initial.voice == "speaker_02") second.id else first.id)
        root.addView(voices)

        fun slider(title: String, minimum: Int, maximum: Int, value: Float): SeekBar {
            val label = TextView(this)
            val bar = SeekBar(this)
            bar.max = maximum - minimum
            bar.progress = Math.round(value * 10) - minimum
            fun refresh() { label.text = "$title  ${(bar.progress + minimum) / 10f}×" }
            bar.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
                override fun onProgressChanged(view: SeekBar, pos: Int, user: Boolean) = refresh()
                override fun onStartTrackingTouch(view: SeekBar) {}
                override fun onStopTrackingTouch(view: SeekBar) {}
            })
            refresh()
            root.addView(label)
            root.addView(bar)
            return bar
        }
        val rate = slider("Tốc độ", 6, 16, initial.rate)
        val pitch = slider("Cao độ", 7, 14, initial.pitch)
        fun settings() = VoiceSettings(
            if (voices.checkedRadioButtonId == second.id) "speaker_02" else "speaker_01",
            (rate.progress + 6) / 10f, (pitch.progress + 7) / 10f)
        fun server() = urlInput.text.toString().trim().trimEnd('/')
        root.addView(Button(this).apply {
            text = "Nghe thử LPC"
            setOnClickListener {
                val url = server()
                val selected = settings()
                val player = getSpeaker()
                isEnabled = false
                status.text = "Đang tải giọng đọc…"
                Thread {
                    player.speakTransfer(url, "Đã nhận 120.000 đồng", selected) { ok ->
                        runOnUiThread {
                            isEnabled = true
                            status.text = if (ok) "Đã phát giọng LPC" else "Không phát được. Kiểm tra URL, bộ giọng và âm thanh."
                        }
                    }
                }.start()
            }
        })
        root.addView(Button(this).apply {
            text = "Lưu cài đặt"
            setOnClickListener {
                val selected = settings()
                prefs.edit().putString("server_url", server()).putString("voice", selected.voice)
                    .putFloat("rate", selected.rate).putFloat("pitch_scale", selected.pitch).apply()
                status.text = "Đã lưu cài đặt"
            }
        })
        root.addView(Button(this).apply {
            text = "Mở quyền đọc thông báo"
            setOnClickListener { startActivity(Intent(Settings.ACTION_NOTIFICATION_LISTENER_SETTINGS)) }
        })
        root.addView(status)
        setContentView(ScrollView(this).apply { addView(root) })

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
        status.text = if (enabled) "Đã bật đọc thông báo" else "Chưa bật quyền đọc thông báo"
    }

    override fun onDestroy() {
        speaker?.shutdown()
        speaker = null
        super.onDestroy()
    }
}
