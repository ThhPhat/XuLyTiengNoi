package com.speechlab.soundbox

import java.security.MessageDigest

/**
 * Kotlin mirror of soundbox/parser.py: same banks, same balance exclusion,
 * same decimal handling, same direction rules, same dedup key.
 */
data class ParsedTransfer(
    val isTransfer: Boolean,
    val direction: String,
    val bank: String,
    val amountVnd: Long?,
    val content: String,
    val rawText: String,
    val speechText: String,
    val dedupKey: String,
    val reason: String,
)

object TransferParser {
    const val MAX_AMOUNT: Long = 10_000_000_000_000L
    val SUPPORTED_BANKS = listOf("VCB", "MB", "TCB", "ACB", "BIDV", "TPBank", "VPBank", "MoMo", "ZaloPay")

    private val bankPatterns = listOf(
        Regex("(?i)vietcombank|\\bvcb\\b") to "VCB",
        Regex("(?i)mbbank|\\bmb\\b") to "MB",
        Regex("(?i)techcombank|\\btcb\\b") to "TCB",
        Regex("(?i)\\bacb\\b") to "ACB",
        Regex("(?i)\\bbidv\\b") to "BIDV",
        Regex("(?i)tpbank") to "TPBank",
        Regex("(?i)vpbank") to "VPBank",
        Regex("(?i)\\bmomo\\b") to "MoMo",
        Regex("(?i)zalopay") to "ZaloPay",
    )

    private val balanceSplit = Regex("(?im)(?:sd|so\\s*du|s[oố]\\s*d[uử]|balance|bal)\\s*[:.]?\\s*")
    private val otpRe = Regex("(?i)(otp|m[ãa]\\s*x[áa]c\\s*th[ựu]c|m[ãa]\\s*xac\\s*thuc|ma\\s*xac\\s*thuc)")
    private val creditSignal = Regex("(?i)(nh(?:ậ|a|â)n\\s*(?:được|đươc|duoc)|\\+\\s*[\\d.,]+|gd\\s*[:.]|chuy[ểe]n\\s*kho[ảa]n\\s*[đd][ếe]n)")
    private val amountRe =
        Regex("(?i)[-+]?\\s*(\\d{1,15}(?:[.,]\\d{3})+|\\d{1,15})(?:[.,]\\d{2})?\\s*(vnd|vn[đd]|[đd]ong|dong|[đd]|k)?")
    private val leadingKeyword =
        Regex("(?i)(?:\\+\\s*|gd\\s*[:.]\\s*|so\\s*tien\\s*[:.]?\\s*|s[oố]\\s*ti[ềe]n\\s*[:.]?\\s*|nh(?:ậ|a|â)n\\s*(?:được|đươc|duoc)\\s*|chuy[ểe]n\\s*kho[ảa]n\\s*)")
    private val dirOut = Regex("(?i)(tr[ừu]|chi\\s*ti[êe]u|chuy[ểe]n\\s*[đd]i|thanh\\s*to[áa]n\\s*ti[ềe]n|\\-\\s*[\\d.,]+)")
    private val dirIn = Regex("(?i)(nh(?:ậ|a|â)n\\s*(?:được|đươc|duoc)|\\+|giao\\s*d[ịi]ch\\s*c[ôo]ng|nh[ậa]n\\s*ti[ềe]n)")

    fun detectBank(text: String): String =
        bankPatterns.firstOrNull { it.first.containsMatchIn(text) }?.second ?: "generic"

    private fun parseAmount(raw: String, unit: String?): Long? {
        val cleaned = raw.replace(".", "").replace(",", "")
        if (cleaned.toLongOrNull() == null) return null
        var value = cleaned.toLong()
        if (unit.equals("k", ignoreCase = true)) value *= 1000
        return if (value in 1..MAX_AMOUNT) value else null
    }

    /** Amount search: try each keyword anchor, then the whole segment (mirror of parser.py). */
    fun findAmount(segment: String): Long? {
        fun scan(text: String): Long? {
            val m = amountRe.find(text) ?: return null
            val unitGroup = m.groupValues.getOrNull(2)?.takeIf { it.isNotEmpty() }
            return parseAmount(m.groupValues[1], unitGroup)
        }
        for (kw in leadingKeyword.findAll(segment)) {
            // range.last is INCLUSIVE in Kotlin: advance past the keyword
            scan(segment.substring(kw.range.last + 1))?.let { return it }
        }
        return scan(segment)
    }

    fun dedupKey(bank: String, amount: Long?, content: String): String {
        val normalized = content.trim().lowercase().replace(Regex("\\s+"), " ").take(60)
        val raw = "$bank|$amount|$normalized"
        val digest = MessageDigest.getInstance("SHA-256").digest(raw.toByteArray(Charsets.UTF_8))
        return digest.joinToString("") { "%02x".format(it) }
    }

    fun parseTransfer(raw: String, announceOutgoing: Boolean = false): ParsedTransfer {
        if (raw.isBlank()) return ParsedTransfer(false, "unknown", "", null, "", raw, "", "", "empty")
        if (raw.length > 2000) return ParsedTransfer(false, "unknown", "", null, "", raw, "", "", "too_long")

        val noBalance = balanceSplit.split(raw).first()
        if (otpRe.containsMatchIn(noBalance) && !creditSignal.containsMatchIn(noBalance)) {
            return ParsedTransfer(false, "unknown", "", null, "", raw, "", "", "otp_message")
        }
        val bank = detectBank(noBalance)
        val signed = Regex("([-+])\\s*\\d").find(noBalance)
        val amount = findAmount(noBalance) ?: return ParsedTransfer(
            false, "unknown", bank, null, "", raw, "", "", "no_amount_found"
        )
        val sign = signed?.groupValues?.get(1)
        val direction = when {
            sign == "-" -> "out"
            dirOut.containsMatchIn(noBalance) && !dirIn.containsMatchIn(noBalance) -> "out"
            dirIn.containsMatchIn(noBalance) -> "in"
            else -> "unknown"
        }
        val content = noBalance.trim().lowercase().replace(Regex("\\s+"), " ")
        val key = dedupKey(bank, amount, content)
        // Minimal spoken sentence, mirror of soundbox/parser.py:format_speech_text
        // (no "được"/bank names: the real-voice TTS bank trains on 22 minimal words).
        val speech = when (direction) {
            "out" -> "Đã chuyển " + String.format(java.util.Locale.US, "%,d", amount).replace(",", ".") + " đồng"
            else -> "Đã nhận " + String.format(java.util.Locale.US, "%,d", amount).replace(",", ".") + " đồng"
        }
        if (direction == "out" && !announceOutgoing) {
            // matches the backend contract: outgoing is NOT announced by default
            return ParsedTransfer(false, "out", bank, amount, content, raw, speech, key, "outgoing_transfer")
        }
        if (direction == "unknown" && !creditSignal.containsMatchIn(noBalance)) {
            return ParsedTransfer(false, "unknown", bank, amount, content, raw, "", key, "no_direction_signal")
        }
        return ParsedTransfer(true, direction, bank, amount, content, raw, speech, key, "ok")
    }
}
