"""Independent regression cases for bounded exact wall contact."""
import math
import unittest
from fractions import Fraction as F

from collections import namedtuple
from experiments.exact_zero_g import State, advance as solve

LegacyResult = namedtuple("LegacyResult", "state events")

def advance(state, dt=1):
    r = solve(State(*state), dt)
    return LegacyResult(
        (r.state.x, r.state.y, r.state.vx, r.state.vy),
        tuple((e.t, e.walls) for e in r.events),
    )


class ContactRegression(unittest.TestCase):
    def state(self, result, expected):
        self.assertEqual(result.state, expected)
        self.assertTrue(all(type(x) in (int,F) for x in result.state))

    def test_second_wall_exactly_at_end_is_not_deferred(self):
        z = advance((F(3,2), F(125,2), F(-7,2), F(1,2)), F(1))
        self.assertEqual(z.events, ((F(1,7), ("left",)), (F(1), ("top",))))
        self.state(z, (4,63,F(7,2),F(-1,2)))
        self.assertEqual(advance(z.state, F(1,2)).events, ())

    def test_split_at_first_sequential_impact_matches_full_tick(self):
        st, d = (F(3,2), F(125,2), F(-7,2), F(1,2)), F(1,7)
        prefix = advance(st, d)
        self.assertEqual(prefix.events, ((d, ("left",)),))
        self.state(prefix, (1,F(438,7),F(7,2),F(1,2)))
        suffix = advance(prefix.state, 1-d)
        self.assertEqual(suffix.events, ((1-d, ("top",)),))
        whole = advance(st, F(1))
        self.state(suffix, whole.state)
        self.assertEqual(prefix.events+tuple((t+d,w) for t,w in suffix.events), whole.events)

    def test_simultaneous_corner_reflects_both_axes_once(self):
        st = (2,62,-2,2)
        z = advance(st, F(1))
        self.assertEqual(z.events, ((F(1,2), ("left","top")),))
        self.state(z, (2,62,2,-2))
        part = advance(st, F(1,2))
        tail = advance(part.state, F(1,2))
        self.assertEqual(tail.events, ())
        self.state(tail, z.state)

    def test_t0_outgoing_input_is_reflected_and_inward_is_not(self):
        a = advance((1,63,-3,-2), F(1,2))
        self.assertEqual(a.events, ((F(0), ("left",)),))
        self.state(a, (F(5,2),62,3,-2))
        b = advance((1,63,3,-2), F(1,2))
        self.assertEqual(b.events, ())
        self.state(b, a.state)

    def test_t0_corner_counts_once_and_stationary_wall_is_not_impact(self):
        z = advance((1,1,-2,-2), F(1,2))
        self.assertEqual(z.events, ((F(0), ("left","bottom")),))
        self.state(z, (2,2,2,2))
        w = advance((1,20,0,2), F(1))
        self.assertEqual(w.events, ())
        self.state(w, (1,22,0,2))

    def test_exact_neighbor_before_at_and_after_endpoint(self):
        # Supplying each exact binary64 value as a Fraction avoids conflating
        # this no-epsilon test with the separate no-implicit-float policy.
        ys = [F.from_float(math.nextafter(62.5,-math.inf)), F(125,2),
              F.from_float(math.nextafter(62.5,math.inf))]
        low, mid, high = [advance((F(3,2), y, F(-7,2), F(1,2)),F(1)) for y in ys]
        self.assertEqual(low.events, ((F(1,7), ("left",)),))
        self.assertEqual(low.state[3], F(1,2))
        self.assertEqual(mid.events[-1], (F(1), ("top",)))
        self.assertEqual(high.events[-1], ((63-ys[2])/F(1,2), ("top",)))
        self.assertLess(high.events[-1][0], 1)
        self.assertEqual((mid.state[3],high.state[3]),(F(-1,2),F(-1,2)))

    def test_outside_domain_fails_closed(self):
        for st, dt in (((0,32,1,0),1), ((63,64,1,0),1), ((32,32,7,0),1),
                       ((32,32,0,F(-61,10)),1), ((32,32,1,0),F(1001,1000)),
                       ((32,32,1,0),F(-1,1000)), ((32.0,32,1,0),1),
                       ((True,32,1,0),1), ((32,32,1,0),1.0)):
            with self.subTest(st=st, dt=dt), self.assertRaises((ValueError,TypeError)):
                advance(st,dt)

    def test_records_velocity_at_each_contact(self):
        result = solve(State(F(3,2), F(125,2), F(-7,2), F(1,2)))
        self.assertEqual([e.before for e in result.events],
                         [(F(-7,2),F(1,2)), (F(7,2),F(1,2))])
        self.assertEqual([e.after for e in result.events],
                         [(F(7,2),F(1,2)), (F(7,2),F(-1,2))])

    def test_zero_duration_resolves_outward_exactly_once(self):
        first = solve(State(1, 10, -2, 3), 0)
        self.assertEqual(first.events[0].t, 0)
        self.assertEqual(first.state, State(1, 10, 2, 3))
        self.assertEqual(solve(first.state, 0).events, ())

if __name__ == "__main__":
    unittest.main()
