import tempfile
import unittest
from unittest.mock import patch

from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.auth import (
    check_login_attempt,
    create_access_token,
    decode_access_token,
    hash_password,
    record_login_failure,
    validate_auth_configuration,
    verify_password,
)
from app.conversations import ConversationStore
from app.config import settings
from app.store import add_document
import app.auth as auth_module
import app.main as main_module


class AccountStoreTests(unittest.TestCase):
    def test_production_requires_a_stable_signing_secret_and_login_attempts_are_throttled(self):
        with patch.object(settings, "environment", "production"), \
             patch.object(settings, "jwt_secret_key", ""):
            with self.assertRaises(RuntimeError):
                validate_auth_configuration()

        email = "throttle-test@example.com"
        for attempt in range(8):
            check_login_attempt(email, now=1000 + attempt)
            record_login_failure(email, now=1000 + attempt)
        with self.assertRaises(HTTPException) as limited:
            check_login_attempt(email, now=1010)
        self.assertEqual(limited.exception.status_code, 429)
        check_login_attempt(email, now=1910)

    def test_live_only_mode_does_not_write_source_chunks_or_reuse_answer_cache(self):
        with patch.object(settings, "source_storage_mode", "memory"), \
             patch.object(settings, "crawl_mode", "persistent"), \
             patch("app.store.collection.upsert") as upsert:
            self.assertEqual(
                add_document("Public source text", {"url": "https://www.pccoepune.com/page"}),
                0,
            )
            upsert.assert_not_called()

        with patch.object(settings, "source_storage_mode", "memory"), \
             patch("app.main._dynamic_pccoe_rag", side_effect=[{"answer": "one"}, {"answer": "two"}]) as live:
            self.assertEqual(main_module._live_web_answer("same question", []), {"answer": "one"})
            self.assertEqual(main_module._live_web_answer("same question", []), {"answer": "two"})
            self.assertEqual(live.call_count, 2)

    def test_password_hash_and_jwt_validation(self):
        stored = hash_password("a-long-password-for-tests")
        self.assertNotEqual(stored, "a-long-password-for-tests")
        self.assertTrue(verify_password("a-long-password-for-tests", stored))
        self.assertFalse(verify_password("different-password", stored))

        with patch.object(settings, "jwt_secret_key", "test-jwt-secret-key-long-enough-123456"):
            token = create_access_token(42, now=1_800_000_000)
            self.assertEqual(decode_access_token(token, now=1_800_000_001), 42)
            with self.assertRaises(HTTPException):
                decode_access_token(token, now=1_800_000_000 + 720 * 60)
            pieces = token.split(".")
            tampered = pieces[0] + "." + pieces[1] + "." + "invalid"
            with self.assertRaises(HTTPException):
                decode_access_token(tampered, now=1_800_000_001)

    def test_accounts_own_separate_persistent_chat_history(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ConversationStore(directory)
            first_user = store.create_user("first@example.com", hash_password("first-password-123"))
            second_user = store.create_user("second@example.com", hash_password("second-password-123"))
            first_chat = store.create(first_user)
            second_chat = store.create(second_user)
            store.append_turn(
                first_chat,
                "My question",
                {"answer": "My answer", "sources": [], "fallback": False},
                user_id=first_user,
            )

            reopened = ConversationStore(directory)
            self.assertEqual([chat["session_id"] for chat in reopened.list_for_user(first_user)], [first_chat])
            self.assertEqual(reopened.messages(first_chat, user_id=first_user)[-1]["text"], "My answer")
            self.assertEqual(reopened.messages(first_chat, user_id=second_user), [])
            with self.assertRaises(ValueError):
                reopened.append_turn(
                    second_chat,
                    "Cross-account write",
                    {"answer": "No"},
                    user_id=first_user,
                )
            self.assertFalse(reopened.delete_for_user(first_chat, second_user))
            self.assertTrue(reopened.delete_for_user(first_chat, first_user))

    def test_chat_api_enforces_account_ownership(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ConversationStore(directory)
            with patch.object(main_module, "conversations", store), \
                 patch.object(auth_module, "conversations", store), \
                 patch.object(settings, "jwt_secret_key", "test-jwt-secret-key-long-enough-123456"), \
                 patch.object(settings, "environment", "test"), \
                 patch.object(settings, "source_storage_mode", "memory"), \
                 patch.object(main_module, "_answer_or_error", return_value={
                     "answer": "Grounded answer",
                     "sources": [{"title": "Official page", "url": "https://www.pccoepune.com/"}],
                     "fallback": False,
                     "generation": "model",
                 }):
                with TestClient(main_module.app) as first, TestClient(main_module.app) as second:
                    self.assertEqual(first.get("/api/chats").status_code, 401)
                    first_registration = first.post(
                        "/api/auth/register",
                        json={"email": "First@example.com", "password": "first-password-123"},
                    )
                    second_registration = second.post(
                        "/api/auth/register",
                        json={"email": "second@example.com", "password": "second-password-123"},
                    )
                    self.assertEqual(first_registration.status_code, 201)
                    self.assertTrue(first_registration.cookies.get(settings.jwt_cookie_name))
                    self.assertIn("httponly", first_registration.headers["set-cookie"].lower())
                    self.assertEqual(second_registration.status_code, 201)

                    first_chat = first.post("/api/chat/new").json()["session_id"]
                    second_chat = second.post("/api/chat/new").json()["session_id"]
                    self.assertEqual(
                        first.post(
                            "/api/chat",
                            json={"session_id": first_chat, "message": "A test question"},
                        ).status_code,
                        200,
                    )
                    self.assertEqual(first.get(f"/api/chat/{first_chat}").status_code, 200)
                    self.assertEqual(second.get(f"/api/chat/{second_chat}").status_code, 200)
                    self.assertEqual(second.get(f"/api/chat/{first_chat}").status_code, 404)
                    self.assertEqual(
                        second.post(
                            "/api/chat",
                            json={"session_id": first_chat, "message": "A test question"},
                        ).status_code,
                        404,
                    )
                    self.assertEqual(second.delete(f"/api/chat/{first_chat}").status_code, 404)
                    self.assertEqual(len(first.get("/api/chats").json()["items"]), 1)
                    self.assertEqual(len(second.get("/api/chats").json()["items"]), 1)
                    first.post("/api/auth/logout")
                    self.assertEqual(first.get("/api/auth/me").status_code, 401)
                    first_login = first.post(
                        "/api/auth/login",
                        json={"email": "FIRST@example.com", "password": "first-password-123"},
                    )
                    self.assertEqual(first_login.status_code, 200)
                    self.assertEqual(len(first.get("/api/chats").json()["items"]), 1)


if __name__ == "__main__":
    unittest.main()
