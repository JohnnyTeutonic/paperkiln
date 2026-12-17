"""Offline intervention tests. No model calls."""
import unittest
from collections import Counter
from corpus import dev, digest
from isolate_panel import MAIN, invariant
from isolate_verbs import extended as expanded,PROBES,VERBS

class Matched(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.groups={k:expanded(k)for k in MAIN+PROBES+VERBS}

    def test_reproduces_pilot(self):
        rows=[x for x in dev() if x["split"]=="transfer" and x["kind"]=="current"]
        self.assertEqual(rows,self.groups["DIUCQ"])

    def test_conservation(self):
        expected=list(map(invariant,self.groups["DIUCQ"]))
        for cell,xs in self.groups.items():
            self.assertEqual(list(map(invariant,xs)),expected,cell)
            self.assertEqual(len({x["id"] for x in xs}),128)
            self.assertEqual(len({x["family"]for x in xs}),16)
            self.assertEqual(Counter(x["gold"] for x in xs),Counter(x["gold"] for x in self.groups["DIUCQ"]))

    def test_noun_balance(self):
        pairs=Counter((x["noun"],y["noun"]) for x,y in zip(self.groups["-----"],self.groups["D----"]))
        self.assertEqual(len(pairs),8)
        self.assertEqual(set(pairs.values()),{16})

    def test_turn_isolation(self):
        for k,n in (("-I---",2),("--U--",2),("---C-",1),("----Q",0),("--R--",2)):
            for x,y in zip(self.groups["-----"],self.groups[k]):
                self.assertEqual(x["question"]!=y["question"],k=="----Q")
                self.assertEqual(sum(a!=b for a,b in zip(x["history"],y["history"])),n)
                self.assertEqual(x["answer"],y["answer"])

    def test_two_owners(self):
        for rows in self.groups.values():
            for x,y in zip(rows[::2],rows[1::2]):
                self.assertEqual(x["history"],y["history"])
                self.assertNotEqual(x["gold"],y["gold"])
                self.assertNotEqual(x["question"],y["question"])

    def test_counterbalanced_verbs(self):
        for i,x in enumerate(self.groups["-----"]):
            old=x["history"]
            diffs=[]
            for k in VERBS:
                new=self.groups[k][i]
                self.assertEqual(x["question"],new["question"])
                turns={j for j,(a,b) in enumerate(zip(old,new["history"]))if a!=b}
                self.assertTrue(turns)
                diffs.append(turns)
            self.assertEqual(diffs[0],diffs[1]|diffs[2])
            self.assertFalse(diffs[1]&diffs[2])
if __name__=="__main__":unittest.main()
