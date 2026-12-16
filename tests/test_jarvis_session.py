import asyncio
import tempfile
import unittest
from pathlib import Path

from odin.jarvis.desktop import main as desktop_main, render_message_markup
from odin.jarvis.providers.base import AIMessage, AIProvider, AIReply
from odin.jarvis.session import JarvisConversation
from odin.memory import ConversationStore


class DesktopModuleTests(unittest.TestCase):
    def test_desktop_entrypoint_imports_without_loading_optional_qt(self):
        self.assertTrue(callable(desktop_main))

    def test_transcript_markup_escapes_untrusted_message_content(self):
        markup = render_message_markup("YOU", '<script>alert("x")</script>\n& hello')

        self.assertNotIn("<script>", markup)
        self.assertIn("&lt;script&gt;", markup)
        self.assertIn("alert(&quot;x&quot;)", markup)
        self.assertIn("<br>&amp; hello", markup)
        self.assertIn('class="message user"', markup)

    def test_transcript_role_uses_a_fixed_safe_variant(self):
        markup = render_message_markup('assistant" onclick="bad', "hello")

        self.assertIn('class="message system"', markup)
        self.assertNotIn("onclick", markup)
        self.assertIn("<p class=\"message-meta\">SYSTEM</p>", markup)


class FakeProvider(AIProvider):
    name = "test-provider"

    def __init__(self, *, fail=False):
        self.calls = []
        self.fail = fail

    async def complete(self, messages, *, timeout=60.0):
        self.calls.append(tuple(messages))
        if self.fail:
            raise RuntimeError("fixture generation failure")
        return AIReply(
            provider=self.name,
            model="fixture",
            content=f"reply-{len(self.calls)}",
        )


class JarvisConversationTests(unittest.IsolatedAsyncioTestCase):
    async def test_successful_turns_include_bounded_conversation_context(self):
        provider = FakeProvider()
        session = JarvisConversation(provider, history_limit=4)

        first = await session.send("hello")
        second = await session.send("follow up")

        self.assertEqual(first.content, "reply-1")
        self.assertEqual(second.content, "reply-2")
        self.assertEqual(
            [(item.role, item.content) for item in provider.calls[1]],
            [
                ("user", "hello"),
                ("assistant", "reply-1"),
                ("user", "follow up"),
            ],
        )
        self.assertEqual(len(session.history), 4)

    async def test_failed_generation_does_not_append_an_unanswered_turn(self):
        provider = FakeProvider(fail=True)
        session = JarvisConversation(provider)

        with self.assertRaisesRegex(RuntimeError, "fixture generation failure"):
            await session.send("hello")

        self.assertEqual(session.history, ())

    async def test_blank_message_is_rejected_before_provider_call(self):
        provider = FakeProvider()
        session = JarvisConversation(provider)

        with self.assertRaises(ValueError):
            await session.send("   ")

        self.assertEqual(provider.calls, [])

    async def test_memory_is_disabled_until_explicitly_enabled(self):
        provider = FakeProvider()
        session = JarvisConversation(provider)

        self.assertFalse(session.memory_enabled)
        self.assertIsNone(session.conversation_id)
        await session.send("not saved")
        self.assertFalse(session.memory_enabled)

    async def test_opt_in_memory_persists_turns_and_new_chat_keeps_old_chat(self):
        provider = FakeProvider()
        with tempfile.TemporaryDirectory() as folder:
            store = ConversationStore(Path(folder) / "memory.sqlite3")
            session = JarvisConversation(provider)
            first_id = session.enable_memory(store)

            await session.send("save this")
            self.assertEqual(
                store.load_messages(first_id),
                [
                    {"role": "user", "content": "save this"},
                    {"role": "assistant", "content": "reply-1"},
                ],
            )

            second_id = session.clear()
            self.assertNotEqual(first_id, second_id)
            self.assertEqual(len(store.load_messages(first_id)), 2)
            self.assertEqual(store.load_messages(second_id), [])
            session.close()

    async def test_existing_saved_conversation_can_be_resumed(self):
        with tempfile.TemporaryDirectory() as folder:
            store = ConversationStore(Path(folder) / "memory.sqlite3")
            conversation_id = store.create_conversation()
            store.append_message(conversation_id, "user", "previous question")
            store.append_message(conversation_id, "assistant", "previous answer")

            session = JarvisConversation(
                FakeProvider(),
                store=store,
                conversation_id=conversation_id,
            )
            self.assertEqual(
                session.history,
                (
                    AIMessage("user", "previous question"),
                    AIMessage("assistant", "previous answer"),
                ),
            )
            session.close()


if __name__ == "__main__":
    unittest.main()
