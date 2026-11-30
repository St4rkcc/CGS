import asyncio
import unittest

from lightrag.utils import limit_async_func_call


class AsyncLimitFailureTest(unittest.TestCase):
    def test_failed_calls_release_slots(self):
        async def exercise():
            @limit_async_func_call(2)
            async def operation(should_fail):
                if should_fail:
                    raise RuntimeError("expected failure")
                return "ok"

            failures = await asyncio.gather(
                operation(True), operation(True), return_exceptions=True
            )
            self.assertTrue(all(isinstance(item, RuntimeError) for item in failures))
            result = await asyncio.wait_for(operation(False), timeout=1)
            self.assertEqual(result, "ok")

        asyncio.run(exercise())


if __name__ == "__main__":
    unittest.main()
