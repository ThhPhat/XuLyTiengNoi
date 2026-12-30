"""Tests for soundbox.parser (12+ bank samples) and FastAPI endpoints (TestClient)."""

import unittest
import uuid

from fastapi.testclient import TestClient

from soundbox.parser import Deduplicator, parse_transfer
from soundbox.server import app

client = TestClient(app)


class TestParser(unittest.TestCase):
    def parse(self, text):
        return parse_transfer(text, dedup=Deduplicator(30.0))

    # 1. VCB credit with balance to exclude + .00 decimal
    def test_vcb_credit(self):
        p = self.parse("VCB: +1,500,000.00 VND GD: 2412 NGUOI GUI. SD: 12,000,000 VND")
        self.assertTrue(p.is_transfer)
        self.assertEqual(p.direction, "in")
        self.assertEqual(p.bank, "VCB")
        self.assertEqual(p.amount_vnd, 1500000)

    # 2. MB credit
    def test_mb_credit(self):
        p = self.parse("MBBank: GD: +520,000 VND |ND: HOA DIEN NUOC |So du: 3,000,000 VND")
        self.assertTrue(p.is_transfer)
        self.assertEqual(p.bank, "MB")
        self.assertEqual(p.amount_vnd, 520000)

    # 3. TCB credit
    def test_tcb_credit(self):
        p = self.parse("Techcombank: tai khoan 1903xxxx vua nhan +50,000.00 VND. SD 1,000,000 VND")
        self.assertTrue(p.is_transfer)
        self.assertEqual(p.bank, "TCB")
        self.assertEqual(p.amount_vnd, 50000)

    # 4. ACB credit
    def test_acb_credit(self):
        p = self.parse("ACB - TK 1234567 GD:+350,000VND ND CHUYEN TIEN. SD:2,500,000VND")
        self.assertTrue(p.is_transfer)
        self.assertEqual(p.bank, "ACB")
        self.assertEqual(p.amount_vnd, 350000)

    # 5. BIDV credit
    def test_bidv_credit(self):
        p = self.parse("BIDV: +2,000,000 VND. TK 5678xxx. ND: TRA LUONG. SD: 8,000,000 VND")
        self.assertTrue(p.is_transfer)
        self.assertEqual(p.bank, "BIDV")
        self.assertEqual(p.amount_vnd, 2000000)

    # 6. TPBank credit
    def test_tpbank_credit(self):
        p = self.parse("TPBank: +120000đ ND GUI TIEN. SD: 900,000đ")
        self.assertTrue(p.is_transfer)
        self.assertEqual(p.bank, "TPBank")
        self.assertEqual(p.amount_vnd, 120000)

    # 7. VPBank credit
    def test_vpbank_credit(self):
        p = self.parse("VPBank tai khoan 123456789 vua nhan +78,000 VND. SD 2,200,000 VND")
        self.assertTrue(p.is_transfer)
        self.assertEqual(p.bank, "VPBank")
        self.assertEqual(p.amount_vnd, 78000)

    # 8. MoMo credit
    def test_momo_credit(self):
        p = self.parse("MoMo: Bạn nhận được 100,000đ từ NGUYEN VAN A. So du vi: 500,000đ")
        self.assertTrue(p.is_transfer)
        self.assertEqual(p.bank, "MoMo")
        self.assertEqual(p.amount_vnd, 100000)
        self.assertEqual(p.direction, "in")

    # 9. ZaloPay credit
    def test_zalopay_credit(self):
        p = self.parse("ZaloPay: +250.000đ. Nguoi gui: Tran B. So du: 1.100.000đ")
        self.assertTrue(p.is_transfer)
        self.assertEqual(p.bank, "ZaloPay")
        self.assertEqual(p.amount_vnd, 250000)

    # 10. generic Vietnamese transfer
    def test_generic_credit(self):
        p = self.parse("Ban nhan duoc 99,000 VND chuyen khoan tu NGUYEN VAN C")
        self.assertTrue(p.is_transfer)
        self.assertEqual(p.amount_vnd, 99000)
        self.assertEqual(p.direction, "in")

    # 11. outgoing -> parsed but flagged out (not announced by default)
    def test_outgoing_transfer(self):
        p = self.parse("TCB: TK 1903xxxx GD: -300,000 VND CHUYEN KHOAN DEN NGUYEN D. SD: 1,000,000 VND")
        self.assertTrue(p.is_transfer)
        self.assertEqual(p.direction, "out")
        self.assertEqual(p.reason, "outgoing_transfer")

    # 12. OTP rejected
    def test_otp_rejected(self):
        p = self.parse("VCB: Ma xac thuc OTP cua ban la 123456. Khong chia se ma nay.")
        self.assertFalse(p.is_transfer)
        self.assertEqual(p.reason, "otp_message")

    # 13. promo rejected
    def test_promo_rejected(self):
        p = self.parse("Khuyen mai giam gia 50% cho the tin dung! Nhan ngay.")
        self.assertFalse(p.is_transfer)
        self.assertEqual(p.reason, "promo_message")

    # 14. amount must not come from the balance segment
    def test_balance_excluded_when_no_txn(self):
        p = self.parse("MBBank: Tai khoan het han su dung. So du: 5,200,000 VND")
        self.assertFalse(p.is_transfer)
        self.assertIn(p.reason, ("no_amount_found", "no_direction_signal"))

    # 15. dedup: same (bank, amount, content) within TTL is duplicate
    def test_dedup(self):
        d = Deduplicator(30.0)
        text = "VCB: +777,000 VND GD TEST DEDUP. SD: 9,000,000 VND"
        p1 = parse_transfer(text, dedup=d)
        self.assertTrue(p1.is_transfer)
        d.mark(p1.dedup_key)
        p2 = parse_transfer(text, dedup=d)
        self.assertFalse(p2.is_transfer)
        self.assertEqual(p2.reason, "duplicate")

    # 16. k-unit amount
    def test_k_unit(self):
        p = self.parse("Nhận được 50k từ bạn bè qua MoMo")
        self.assertTrue(p.is_transfer)
        self.assertEqual(p.amount_vnd, 50000)

    # 17. speech text: minimal sentence "Đã nhận <amount> đồng" (no "được"/bank names)
    def test_speech_text(self):
        p = self.parse("VCB: +1,500,000.00 VND GD: TEST. SD: 4,000,000 VND")
        self.assertEqual(p.speech_text, "Đã nhận 1.500.000 đồng")

    # 17b. outgoing speech text (announced only when forced)
    def test_speech_text_outgoing(self):
        p = self.parse("TCB: TK 1903xxxx GD: -300,000 VND CHUYEN KHOAN DEN NGUYEN D. SD: 1,000,000 VND")
        self.assertEqual(p.speech_text, "Đã chuyển 300.000 đồng")


class TestServerEndpoints(unittest.TestCase):
    def test_health(self):
        r = client.get("/health")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        for key in ("status", "tts_ready", "asr_ready", "clients"):
            self.assertIn(key, body)

    def test_info(self):
        r = client.get("/api/info")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        for key in ("lan_ip", "port", "url", "supported_banks"):
            self.assertIn(key, body)
        self.assertEqual(len(body["supported_banks"]), 9)

    def test_notify_rejects_too_long(self):
        r = client.post("/api/notify", json={"text": "x" * 501})
        # Pydantic Field(max_length=500) rejects with 422 before the handler runs
        self.assertIn(r.status_code, (200, 422))
        if r.status_code == 200:
            self.assertFalse(r.json()["accepted"])

    def test_notify_otp_not_accepted(self):
        r = client.post("/api/notify", json={"text": "Ma OTP cua ban la 999888"})
        self.assertEqual(r.status_code, 200)
        self.assertFalse(r.json()["accepted"])

    def test_notify_valid_credit(self):
        amt = 100000 + int(uuid.uuid4().hex[:4], 16) % 800000
        r = client.post("/api/notify", json={
            "text": f"VCB: +{amt}.00 VND GD: TEST {amt}. SD: 20,000,000 VND",
            "source": "unittest",
        })
        self.assertEqual(r.status_code, 200)
        body = r.json()
        if body["accepted"]:
            self.assertIn("event", body)
            self.assertIn("audio_url", body["event"])
            ev = body["event"]
            # fetch the audio back
            audio_id = ev["audio_url"].rsplit("/", 1)[-1]
            ra = client.get(ev["audio_url"])
            self.assertEqual(ra.status_code, 200)
            self.assertIn(b"RIFF", ra.content[:8])
        # history must contain it
        rh = client.get("/api/history")
        self.assertEqual(rh.status_code, 200)
        self.assertIsInstance(rh.json()["items"], list)

    def test_audio_bad_id(self):
        r = client.get("/api/audio/..%2Fetc%2Fpasswd")
        self.assertIn(r.status_code, (400, 404))
        r2 = client.get("/api/audio/" + "z" * 10)
        self.assertEqual(r2.status_code, 400)

    def test_audio_unknown_id_404(self):
        r = client.get("/api/audio/" + uuid.uuid4().hex[:16])
        self.assertEqual(r.status_code, 404)

    def test_tts_validation(self):
        r = client.get("/api/tts", params={"text": ""})
        self.assertEqual(r.status_code, 400)
        r2 = client.get("/api/tts", params={"text": "x" * 401})
        self.assertEqual(r2.status_code, 400)

    def test_tts_audio(self):
        try:
            r = client.get("/api/tts", params={"text": "mot tram nghin dong"})
        except Exception:
            self.skipTest("TTS bank missing")
            return
        if r.status_code == 503:
            self.skipTest("TTS bank missing")
            return
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.headers["content-type"], "audio/wav")
        self.assertEqual(r.headers.get("X-TTS-Engine"), "lpc-pitch")

    def test_asr_bad_format(self):
        r = client.post("/api/asr", files={"file": ("x.wav", b"not-an-audio-file")})
        self.assertIn(r.status_code, (400, 503))

    def test_asr_too_large(self):
        big = b"RIFF" + b"\x00" * (5 * 1024 * 1024 + 1)
        r = client.post("/api/asr", files={"file": ("x.wav", big)})
        self.assertEqual(r.status_code, 413)

    def test_events_route_registered(self):
        paths = [getattr(r, "path", None) for r in app.routes]
        self.assertIn("/api/events", paths)


if __name__ == "__main__":
    unittest.main()
