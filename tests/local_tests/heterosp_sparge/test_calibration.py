"""Do not accept synthetic, incomplete, or prompt-leaking calibration grids."""
import importlib.util
from pathlib import Path
import unittest

spec=importlib.util.spec_from_file_location('calibration',Path(__file__).resolve().parents[3]/'scripts/analysis/heterosp_sparge/calibrate.py')
calibration=importlib.util.module_from_spec(spec)
spec.loader.exec_module(calibration)


class CalibrationTests(unittest.TestCase):
    def rows(self):
        return [dict(execution='native',input_source='checkpoint',layer=0,tau=tau,theta=.6,pv_threshold=50,
            prompt_id=f'p{p}',seed=0,step=0,relative_l1=error,qk_block_sparsity=sparsity)
            for tau,error,sparsity in ((.8,.06,.7),(.9,.04,.5),(.95,.03,.3)) for p in range(3)]

    def test_worst_prompt_and_coverage(self):
        rows=self.rows()
        selected=calibration.select_parameters(rows)['layers']['0']
        self.assertEqual(selected['parameters']['tau'],.9)
        rows[3]['relative_l1']=.1
        self.assertEqual(calibration.select_parameters(rows)['layers']['0']['parameters']['tau'],.95)
        incomplete=self.rows();del incomplete[3]
        self.assertEqual(calibration.select_parameters(incomplete)['layers']['0']['parameters']['tau'],.95)

    def test_reject_nonresearch_inputs_and_duplicates(self):
        for field,value in (('input_source','synthetic'),('execution','reference')):
            rows=self.rows();rows[0][field]=value
            with self.assertRaises(ValueError): calibration.select_parameters(rows)
        rows=self.rows()
        with self.assertRaises(ValueError): calibration.select_parameters(rows+[rows[0]])
        with self.assertRaises(ValueError): calibration.select_parameters([r for r in rows if r['prompt_id']!='p2'])


if __name__=='__main__': unittest.main()
