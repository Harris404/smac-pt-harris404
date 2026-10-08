import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock
from aim2.relation_branch import event_data as D, expanded_queue as Q


class QueueTests(unittest.TestCase):
    def test_fixed_nine_fits_no_calibration_and_tree_first(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);D.write(root/'manifest.json',{});D.write(root/'study_protocol.json',{})
            child=MagicMock();child.pid=123;child.wait.return_value=0;child.poll.return_value=0
            with patch.object(Q.S,'initialise',return_value={'arms':['approach1','approach2','remaining2']}), \
                 patch.object(Q.S,'report') as report,patch.object(Q.subprocess,'Popen',return_value=child) as popen, \
                 patch.object(Q.signal,'signal'):
                Q.run(root)
                self.assertEqual(popen.call_count,9);report.assert_called_once_with(root.resolve())
                commands=[call.args[0] for call in popen.call_args_list]
                self.assertTrue(all(c[-1]=='lgbm' for c in commands[:3]))
                self.assertEqual([c[-1] for c in commands[3:]],['flat']*3+['event']*3)
                self.assertFalse(any('--cal' in c or '--test' in c for c in commands))
            self.assertEqual(D.read(root/'queue.json')['stage'],'complete')

    def test_failure_stops_without_automatic_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);D.write(root/'manifest.json',{});D.write(root/'study_protocol.json',{})
            child=MagicMock();child.pid=123;child.wait.return_value=1;child.poll.return_value=1
            with patch.object(Q.S,'initialise',return_value={'arms':['approach1','approach2','remaining2']}), \
                 patch.object(Q.S,'report') as report,patch.object(Q.subprocess,'Popen',return_value=child) as popen, \
                 patch.object(Q.signal,'signal'):
                with self.assertRaisesRegex(RuntimeError,'No automatic refit'):Q.run(root)
                self.assertEqual(popen.call_count,1);report.assert_not_called()
            self.assertEqual(D.read(root/'queue.json')['stage'],'failed')


if __name__=='__main__':unittest.main()
