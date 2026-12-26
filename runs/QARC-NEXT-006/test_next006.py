"""Synthetic tests for access boundaries, weak support, pair counts and authorization."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from audit_intervals import recalculated_intervals
from calibrate import fit_maps, metrics
from confirmation_gate import check_config
from guard import RUN, allowed_path, dump, keyed, read, separated
from reference006 import contingency, enumerate_l0, reconstruct
from rehearse import check_cell
from statistics006 import bootstrap, counts, draw_totals, paired

ID = "a"*16
TEST_ID = "b"*16
HASH = "c"*64
TEST_HASH = "d"*64


def sample(i, distinct=True, d=True, event=False):
    return dict(id=f"{i:016x}",i=i,q=[0,1,2,3],t=1,k=4,single=[0,0,0,0 if d else None],
                l0=2 if event else 0,edits=[0,1] if event else [],status="evaluated")


class Gates(unittest.TestCase):
    def test_wrong_split_wrong_digest_test_id_and_missing(self):
        with TemporaryDirectory() as folder:
            holdout = Path(folder) / "holdout-full"
            fit, test = holdout / "validation", holdout / "test"
            for root in (fit,test):
                root.mkdir(parents=True)
            self.assertRaises(FileNotFoundError,allowed_path,fit,ID,HASH,{ID:HASH},{TEST_ID})
            (fit/f"{ID}.jpg").touch()
            self.assertEqual(allowed_path(fit,ID,HASH,{ID:HASH},{TEST_ID}),fit/f"{ID}.jpg")
            self.assertRaises(ValueError,allowed_path,test,ID,HASH,{ID:HASH},{TEST_ID})
            self.assertRaises(ValueError,allowed_path,fit,ID,TEST_HASH,{ID:HASH},{TEST_ID})
            self.assertRaises(ValueError,allowed_path,fit,TEST_ID,TEST_HASH,{TEST_ID:TEST_HASH},{TEST_ID})

    def test_duplicates_and_cohort_overlap_by_both_keys(self):
        row = {"id":ID,"sha256":HASH}
        self.assertRaises(ValueError,keyed,[row,row],"id")
        self.assertRaises(ValueError,keyed,[row,row | {"id":TEST_ID}],"id")
        self.assertRaises(ValueError,separated,{"fit":{ID:HASH},"test":{ID:TEST_HASH}})
        self.assertRaises(ValueError,separated,{"fit":{ID:HASH},"test":{TEST_ID:HASH}})
        separated({"fit":{ID:HASH},"test":{TEST_ID:TEST_HASH}})

    def test_wrong_columns_duplicate_query_and_swapped_ids(self):
        rows = [sample(i) for i in range(2)]
        ids = [r["id"] for r in rows]
        keys = dict.fromkeys(ids,HASH)
        check_cell(rows,ids,keys,4,1)
        self.assertRaises(ValueError,check_cell,rows[::-1],ids,keys,4,1)
        self.assertRaises(ValueError,check_cell,[rows[0] | {"q":[0,1,1,2]},rows[1]],ids,keys,4,1)
        self.assertRaises(ValueError,check_cell,[rows[0] | {"q":[0,1,2,601]},rows[1]],ids,keys,4,1)
        self.assertRaises(ValueError,fit_maps,np.ones((2,3)),np.ones((3,2)),np.ones((2,3)))

    def test_formal_pending_even_with_explicit_execute(self):
        path = RUN/"confirmation-candidate.json"
        self.assertFalse(check_config(path)[1]["official_execution_enabled"])
        self.assertRaisesRegex(ValueError,"disabled",check_config,path,True)
        with TemporaryDirectory() as folder:
            invalid = Path(folder)/"invalid.json"
            candidate = read(path)
            candidate["allow_formal_test_predictions"] = True
            dump(invalid,candidate)
            self.assertRaisesRegex(ValueError,"may not enable",check_config,invalid)
            candidate["status"] = "approved"
            dump(invalid,candidate)
            self.assertRaisesRegex(ValueError,"Missing author decisions",check_config,invalid)


class Statistics(unittest.TestCase):
    def test_zero_support_pair_and_replicate_cluster(self):
        before = [sample(i,d=False) for i in range(3)]
        new = before.copy()
        draws = bootstrap(["x","x","y"],20)
        totals = draw_totals(np.array([[1],[1],[0]]),draws)[:,0]
        self.assertEqual(set(totals),{0,2,4})
        self.assertIsNone(counts(before)["K_D"]["rate"])
        self.assertEqual(reconstruct(before)["D"],0)
        result = paired(new,before,draws)
        independent = recalculated_intervals(new,before,draws[0][:,draws[1]])
        self.assertEqual(result["difference_common_D"],{"ci95":None,"defined_draws":0})
        self.assertEqual(independent["difference_common_D"],(None,0))

    def test_known_labels_only(self):
        y = np.array([[-1,-1,1,0]])
        p = np.array([[.99,.99,1.,0.]])
        r = metrics(p,y)
        self.assertEqual((r["brier"],r["ece"],r["n"],r["label_cell_coverage"]),(0.,0.,2,.5))

    def test_transition_infeasible_and_singleton_oracle(self):
        old = [sample(0,event=True),sample(1),sample(2,d=False),sample(3),sample(4)]
        new = [sample(0),sample(1,event=True),sample(2,event=True),
               sample(3,d=False),sample(4) | {"l0":None}]
        output = contingency(new,old)
        self.assertEqual(output["common_transitions"],{"00":0,"01":2,"10":1,"11":0})
        self.assertEqual((output["new_D_enter"],output["old_D_exit"]), (1,1))
        res = counts(new)
        self.assertEqual((res["D"],res["K"],res["finite_only"]["numerator"]),(4,3,2))
        from diagnose import Hierarchy
        chain = Hierarchy(2,[(0,1,".1")])
        self.assertEqual(enumerate_l0(chain,[0,100],[0,1],0,100,[1],exhaust=True),(1,3,True))
        self.assertEqual(enumerate_l0(chain,[0,100],[],0,100)[0],None)


if __name__ == "__main__":
    unittest.main()
