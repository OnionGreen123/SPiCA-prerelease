import signal
import subprocess
import unittest
from unittest.mock import Mock, patch
from vidar_release import processes


class ProcessTests(unittest.TestCase):
    def test_sigterm_is_handled_and_original_handler_restored(self):
        previous = signal.getsignal(signal.SIGTERM)
        with processes.interrupt_on_termination():
            handler = signal.getsignal(signal.SIGTERM)
            with self.assertRaises(KeyboardInterrupt): handler(signal.SIGTERM, None)
        self.assertEqual(signal.getsignal(signal.SIGTERM), previous)

    def test_cleanup_only_signals_owned_group_and_bounds_waits(self):
        child = Mock(pid=23456)
        child.wait.side_effect = [subprocess.TimeoutExpired('fixture',45), -9]
        previous = signal.getsignal(signal.SIGTERM)
        with patch.object(processes.os, 'killpg', create=True) as kill, patch.object(signal,'SIGKILL',9,create=True):
            self.assertEqual(processes.stop_owned_group(child), -9)
        self.assertEqual([c.args for c in kill.call_args_list], [(23456,signal.SIGTERM),(23456,9)])
        self.assertEqual([c.kwargs['timeout'] for c in child.wait.call_args_list], [45,10])
        self.assertEqual(signal.getsignal(signal.SIGTERM), previous)

    def test_already_exited_group_is_reaped_without_selecting_another_pid(self):
        child = Mock(pid=34567); child.wait.return_value = -15
        with patch.object(processes.os,'killpg',create=True,side_effect=ProcessLookupError) as kill:
            self.assertEqual(processes.stop_owned_group(child), -15)
        kill.assert_called_once_with(34567,signal.SIGTERM)
        self.assertIsNone(processes.stop_owned_group(None))
