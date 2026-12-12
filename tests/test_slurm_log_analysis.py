import tempfile
import unittest
from pathlib import Path

from scripts.analyze_slurm_logs import scan, classify


class SlurmLogTests(unittest.TestCase):
    def test_final_outcomes_are_distinct_from_repair_warnings(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'sample.log'
            path.write_text(
                '2026-11-23 17:00:00 | task=1 | INFO | cuda_agent.workflow | 启动 CUDA Agent\n'
                '2026-11-23 17:00:01 | task=1 | WARNING | cuda_agent.workflow | initial candidate失败：stage=compile reason=CUDART_INF_F is undefined\n'
                '2026-11-23 17:00:02 | task=None | INFO | cuda_agent.workflow | 任务 1 成功\n'
                '2026-11-23 17:00:03 | task=None | ERROR | cuda_agent.workflow | 任务 2 失败：Reference preflight failed: Traceback\n'
                'RuntimeError: cudnn development dependency is not linkable: timed out after 15 seconds\n'
                '2026-11-23 17:00:04 | task=3 | INFO | cuda_agent.workflow | unrelated\n'
            )
            rows, report = scan(path)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]['status'], 'success')
            self.assertEqual(rows[1]['error_kind'], 'cudnn_probe_timeout')
            self.assertNotIn('unrelated', rows[1]['evidence'])
            self.assertEqual(report['outcomes'], {'success': 1, 'failed': 1})

    def test_resource_and_index_errors_are_not_kernel_failures(self):
        self.assertEqual(classify('Task terminated: resource; CUDA out of memory'),
                         ('resource', 'out_of_memory'))
        self.assertEqual(classify('IndexError: task-id 6000 is out of range (size: 6000)'),
                         ('dataset_index', 'dataset_index_out_of_range'))


if __name__ == '__main__':
    unittest.main()
