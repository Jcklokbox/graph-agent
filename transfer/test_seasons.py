import unittest

from transfer.investigate import ArmAge, EdgeAge
from transfer.seasons import Seasons
from transfer.shelves import check_twins
from transfer.weather import Clocks, WeatherArm, WeatherEdge, PlainAge


class TestSeasons(unittest.TestCase):
    def world(self,task="live_fast",law="new",area="meter"):
        return Seasons("synthetic:seasons",area,2,task,law)

    def test_live_vs_calendar_response(self):
        w=self.world()
        c,h=w.c,w.h
        for j in range(len(w.sites)):
            free=w.table(j,False)
            live=w.table(j,True)
            self.assertEqual(live[c][h]-live[h][h],50)
            self.assertEqual(free[c][h]-free[h][h],0)
            self.assertGreater(free[c][h],free[c][c])
            self.assertEqual(w.prices(j),live if j<w.cut else free)

    def test_identical_optimal_live_habit_can_lose_money(self):
        x,y=self.world(law="same"),self.world(law="new")
        c,h=x.c,x.h
        seq=[h if x.high[j%2] else c for j in range(len(x.sites))]
        a,b=x.assess(seq),y.assess(seq)
        self.assertEqual(a["after"],b["after"])
        self.assertEqual(a["absent"],100)
        self.assertLess(a["fee"],1.)
        self.assertGreater(b["fee"],9.)
        self.assertGreater(a["benefit"],13.)
        self.assertLess(b["benefit"],-9.)

    def test_reset_direct_at_late_boundary(self):
        w=self.world("passive_odd")
        actions=[w.h]*len(w.sites)
        actions[-17]=w.c
        self.assertEqual(w.assess(actions)["benefit_late"],0)
        self.assertIn(len(w.high),(7,11))

    def test_actual_histories_and_paid_repetition(self):
        for task in ("live_fast","passive_odd"):
            for method in (PlainAge,WeatherArm,WeatherEdge):
                pair=[]
                for law in ("same","new"):
                    w=self.world(task,law,"third")
                    r=w.external("sample",{"sample":method})
                    tapes=r["tapes"]
                    self.assertEqual(r["score"],w.external("sample",{},saved=tapes)["score"])
                    self.assertEqual(r,w.external("sample",{"sample":method}))
                    if getattr(method,"observe_clocks",False):
                        self.assertLessEqual(r["extra"]["changed_choices"],r["extra"]["clock_used"])
                    pair.append((tapes[0],bytes.fromhex(tapes[1])))
                self.assertGreater(check_twins(*pair),w.sites[w.cut])

    def test_no_offer_exact_base_action(self):
        for weather,base in ((WeatherArm,ArmAge),(WeatherEdge,EdgeAge)):
            x,y=weather(6,3,2,123),base(6,3,2,123)
            for t in range(100):
                for page in x.pages.values():
                    page.leads=[-100.]*len(Clocks.periods)
                obs=(1,0,.5,1,t%2,1)
                self.assertEqual(x.step(obs),y.step(obs))
                x.learn((1,1,(t%4)/3,0,1,0))
                y.learn((1,1,(t%4)/3,0,1,0))
                self.assertFalse(x.uses_clock)

    def test_counter_credits_only_paid_command(self):
        site=Clocks(2)
        for t in range(80):
            site.alternative()
            site.observe(1,[.9,.3][t%2])
        self.assertIsNotNone(site.alternative())
        self.assertEqual(site.now,80)
        for rows in site.rows_by_period:
            self.assertTrue(all(row.trials[0]==0 for row in rows))
