import unittest
from collections import Counter
from copy import deepcopy
from pathlib import Path
import tempfile
import json

from corpus import (ARMS, check, dev, digest, families, item, parse, serial, training, validate_matrix, verify)
from evaluate import baseline, candidates, compare, label, public, save, score, selfcheck
from diagnostics import cluster_change, paired, ranked, review
from prepare import ADD, CUT, N, STEPS, TAIL, check_log, make_layout, panels, positions, roles, row_hash, schedule

class CorpusTests(unittest.TestCase):
    def setUp(self):
        self.f=next(families("train",1))
        self.x=item(self.f,0,0,0,0)

    def test_regenerate(self):
        self.assertEqual(list(dev(1)),list(dev(1)))
        self.assertNotEqual(digest(list(dev(1))),digest(list(dev(1,8))))

    def test_tampering(self):
        for field in ("source","gold","owner","answer","id"):
            x=deepcopy(self.x)
            x[field]="bad"
            with self.assertRaises(ValueError):
                verify(x)
        for field,value in (("span",[0,1]),("turn",15),("replaces","invented"),("doc","wrong")):
            x=deepcopy(self.x)
            x["events"][0][field]=value
            with self.assertRaises(ValueError):
                verify(x)
        x=deepcopy(self.x)
        x["history"][x["events"][0]["turn"]][0]+=" Also 44."
        with self.assertRaises(ValueError):
            parse(x["history"],x["question"])

    def test_counterfactuals(self):
        f=self.f
        for who in (0,1):
            def gold(s=0,o=0,k="current"):
                return item(f,s,o,who,0,k)["gold"]
            self.assertEqual(gold(),gold(o=1))
            self.assertNotEqual(gold(),gold(s=1))
            self.assertEqual(gold(),gold(k="changed"))
            self.assertEqual(gold(k="untouched"),gold(k="before"))
            self.assertEqual(gold(k="untouched"),gold(k="original"))
            self.assertNotEqual(gold(k="original"),gold())
        self.assertNotEqual(item(f,0,0,0,0)["gold"],item(f,0,0,1,0)["gold"])

    def test_split_and_balance(self):
        tasks,ev=panels()
        for arm in ARMS:
            xs=tasks[arm]
            self.assertEqual(sum(x["split"]=="train" for x in xs),ADD)
            self.assertTrue(set(x["owner"]for x in ev).isdisjoint(x["owner"] for x in xs))
            self.assertTrue(set(x["id"]for x in ev).isdisjoint(x["id"] for x in xs))
            self.assertEqual(len(roles(xs[:ADD])),90)
        self.assertEqual(Counter(x["gold"] for x in tasks["repeat"]),
                         Counter(x["gold"] for x in tasks["switch"]))
        self.assertEqual(len(ev),816)

    def test_unpaired_rejected(self):
        xs=list(training(self.f,"switch"))
        with self.assertRaises(ValueError):
            validate_matrix(xs[:7],"switch")
        with self.assertRaises(ValueError):
            validate_matrix(xs,"repeat")
        with self.assertRaises(ValueError):
            roles(xs)

    def test_no_gold_leakage(self):
        x=self.x
        self.assertEqual(set(public(x)),{"id","history","question"})
        self.assertEqual(len(candidates(x)),6)
        self.assertTrue(set(e["value"] for e in x["events"])<set(candidates(x)))
        self.assertEqual(public(x,True)["alternatives"].count(x["answer"]),1)

class EvaluatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.xs=list(dev(1))
        cls.oracle=baseline(cls.xs,"oracle")

    def test_complete_panels(self):
        r=selfcheck(self.xs)
        self.assertEqual(r["oracle"]["eight"],12)
        self.assertEqual(r["last"]["by_task"]["current"]["correct"],48)
        for k in r:
            if k!="oracle":
                self.assertEqual(r[k]["eight"],0)
        for x in self.xs:
            self.assertEqual(label(x,x["answer"]),"correct")

    def test_negative_fixtures(self):
        x=self.xs[0]
        other=self.xs[1]["owner"]
        old=next(e["value"] for e in x["events"] if e["record"]==other and not e["replaces"] and e["field"]==x["field"])
        wrong_field=next(e for e in x["events"] if e["field"]!=x["field"])
        v=x["gold"]
        for reply,expected in [(x["answer"].replace(x["owner"],other),"wrong_owner"),
                               (old,"old_rival"),(self.xs[1]["gold"],"current_rival"),
                               (v+" or "+old,"multiple"),("Not "+v,"negation_or_abstention"),
                               ("It was "+v,"wrong_time"),("","empty"),(wrong_field["value"],"wrong_field"),
                               (wrong_field["field"]+" "+v,"wrong_field"),("I think "+v,"review"),
                               ("9999","absent")]:
            self.assertEqual(label(x,reply),expected,reply)

    def test_coverage(self):
        for bad in (self.oracle[:-1],self.oracle+[self.oracle[0]],self.oracle[1:]+[self.oracle[-1]],
                    self.oracle[1:]+[{"id":"alien","reply":"2"}]):
            with self.assertRaises(ValueError):
                score(self.xs,bad)
        out=score(self.xs,self.oracle[::-1])
        self.assertEqual(out["all"]["eight"],12)

    def test_wrong_evidence(self):
        p=deepcopy(self.oracle)
        p[0]["source"]=0
        with self.assertRaises(ValueError):
            score(self.xs,p)
        for y,x in zip(p,self.xs):
            y["source"]=next(e["turn"]for e in x["events"] if e["doc"]==x["source"])
        self.assertEqual(score(self.xs,p)["all"]["eight"],12)
        p[0]["source"]+=1
        self.assertEqual(score(self.xs,p)["all"]["eight"],11)

    def test_pairs(self):
        a=score(self.xs,self.oracle)
        b=score(self.xs,baseline(self.xs,"last"))
        self.assertEqual(cluster_change(self.xs,b,a)["right_minus_left"],1)
        self.assertEqual(compare(self.xs,a,b)["transfer"]["whole_families"]["hit_to_miss"],4)
        self.assertEqual(paired(self.xs,a)["long"]["owner_permutation_both_correct"],16)
        self.assertEqual(review(self.xs,self.oracle),[])
        b["panel_sha256"]="x"
        with self.assertRaises(ValueError):
            compare(self.xs,a,b)

    def test_ranking(self):
        preds=[dict(id=x["id"],alternatives=public(x,True)["alternatives"],
                    scores=[-1 if v==x["gold"] else -2 for v in candidates(x)])for x in self.xs]
        self.assertEqual(ranked(self.xs,preds)["all"]["eight"],12)
        preds[0]["scores"]=[-1]*6
        r=ranked(self.xs,preds)
        self.assertEqual((r["ties"],r["all"]["eight"]),(1,11))
        for value in (float("nan"),float("inf"),1):
            preds[0]["scores"][0]=value
            with self.assertRaises(ValueError):
                ranked(self.xs,preds)
        preds[0]["scores"][0]=-1
        preds[0]["alternatives"].reverse()
        with self.assertRaises(ValueError):
            ranked(self.xs,preds)

    def test_output_immutable(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/"out"
            save(f,"first")
            with self.assertRaises(ValueError):
                save(f,"second")
            self.assertEqual(f.read_text(encoding="utf-8"),"first")

    def test_sensitivity_is_separate(self):
        from wording import normalise
        x=self.xs[0]
        v=x["gold"]
        r=f"Yes, {x['field']} {v}."
        self.assertEqual(label(x,r),"review")
        self.assertEqual(normalise(x,r),v)
        self.assertEqual(normalise(x,r.replace(v,"333")),"333")
        for t in (r+" I think.", "Not "+r, r+" Or 22.", f"The {x['noun']} number is {v}."):
            self.assertEqual(normalise(x,t),t)

    def test_pairwise_competition(self):
        from results import competition
        preds=[dict(id=x["id"],alternatives=public(x,True)["alternatives"],
                    scores=[-1 if v==x["gold"] else -2 for v in candidates(x)])for x in self.xs]
        out=competition(self.xs,preds,self.oracle)
        self.assertEqual((out["questions"],out["both_correct"],out["all_eight"]),(96,48,12))
        for p in preds:
            p["scores"]=[-1]*len(p["alternatives"])
        tied=competition(self.xs,preds,self.oracle)
        self.assertEqual((tied["wins"],tied["pairs_with_tie"]),(0,48))

class SamplingTests(unittest.TestCase):
    def test_no_orphans_at_both_budgets(self):
        for steps in STEPS:
            layout=make_layout(positions(steps))
            self.assertEqual(layout[CUT:CUT+TAIL],list(range(N,N+TAIL)))
            self.assertEqual(sorted(i for i in layout[:CUT] if i>=0),list(range(N)))
            for seed in (1,2):
                d=schedule(seed,steps=steps)
                self.assertEqual(sorted(layout[i] for i in d if layout[i]<0),list(range(-ADD,0)))
                self.assertEqual(len(d),16*steps)

    def test_log_gate(self):
        s=schedule(1)
        rows=[serial(dict(event="step",step=i//16+1,sft_rows_hash=row_hash(s[i:i+16]))) for i in range(0,len(s),16)]
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"log"
            p.write_text("\n".join(rows),encoding="utf-8")
            check_log(p,1)
            with self.assertRaises(ValueError):
                check_log(p,2)
            p.write_text("\n".join(rows[:-1]),encoding="utf-8")
            with self.assertRaises(ValueError):
                check_log(p,1)

if __name__=="__main__":
    unittest.main()
