import unittest
from unittest.mock import patch

from src.pipeline import PlaylistIndexer


class WaitOrCancelTests(unittest.TestCase):
    def test_deadline_race_never_sleeps_for_negative_time(self):
        indexer = PlaylistIndexer.__new__(PlaylistIndexer)
        monotonic_values = iter((0.0, 0.2, 0.4))

        def check_sleep(seconds):
            self.assertGreaterEqual(seconds, 0)

        with (
            patch("src.pipeline.time.monotonic", side_effect=lambda: next(monotonic_values)),
            patch.object(indexer, "_cancel_requested", return_value=False),
            patch("src.pipeline.time.sleep", side_effect=check_sleep),
        ):
            self.assertFalse(indexer._wait_or_cancel("playlist-id", 0.3))


if __name__ == "__main__":
    unittest.main()
