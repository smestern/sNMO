"""Sanity checks for `strong_entropy_rate` against analytic expectations.

Run:  python -m sNMO.tests._sanity_strong
or:   python path/to/_sanity_strong.py
"""
import numpy as np

from sNMO.utils.spike_train_utils import strong_entropy_rate


def _poisson_spikes(rate_hz, duration_s, seed=0):
    rng = np.random.default_rng(seed)
    n_expected = int(rate_hz * duration_s * 1.5) + 10
    isis = rng.exponential(1.0 / rate_hz, size=n_expected)
    spikes = np.cumsum(isis)
    return spikes[spikes < duration_s]


def _theory_poisson_entropy_bps(rate_hz, dt_s):
    """Bernoulli per-bin entropy * (1/dt) for low p; refined for any p."""
    p = rate_hz * dt_s
    # entropy per bin (independent bins for Poisson with small p ~ Bernoulli)
    if p <= 0 or p >= 1:
        return np.nan
    H_bit = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    return H_bit / dt_s


def _regular_burst_spikes(burst_rate_hz, spikes_per_burst, intra_isi_s,
                          duration_s):
    burst_period = 1.0 / burst_rate_hz
    n_bursts = int(duration_s / burst_period)
    spikes = []
    for b in range(n_bursts):
        t0 = b * burst_period
        spikes.extend(t0 + np.arange(spikes_per_burst) * intra_isi_s)
    return np.array(spikes)


def test_poisson_matches_theory():
    rate, dur, dt = 10.0, 600.0, 0.003
    spk = _poisson_spikes(rate, dur, seed=1)
    res = strong_entropy_rate(spk, epochs=[(0.0, dur)], dt_s=dt)
    theory = _theory_poisson_entropy_bps(rate, dt)
    print(f"[Poisson 10 Hz, 3 ms]")
    print(f"  estimate  : {res['S_bps']:.2f} bits/s")
    print(f"  theory    : {theory:.2f} bits/s")
    print(f"  Ma bound  : {res['ma_lower_bound_bps']:.2f} bits/s")
    print(f"  plateau   : {res['plateau_upper_bound_bps']:.2f} bits/s")
    print(f"  reason    : {res['reason']!r}")
    assert np.isfinite(res["S_bps"]), "Poisson entropy must be finite"
    assert abs(res["S_bps"] - theory) < 4.0, (
        f"Poisson entropy {res['S_bps']:.2f} vs theory {theory:.2f} differs > 4 bps")


def test_regular_bursts_less_than_poisson():
    dur, dt = 600.0, 0.003
    spk = _regular_burst_spikes(burst_rate_hz=2.0, spikes_per_burst=5,
                                 intra_isi_s=0.005, duration_s=dur)
    res = strong_entropy_rate(spk, epochs=[(0.0, dur)], dt_s=dt)
    # matched-rate Poisson reference
    rate = spk.size / dur
    theory_poiss = _theory_poisson_entropy_bps(rate, dt)
    print(f"[Regular 5-spike bursts @ 2 Hz, rate={rate:.1f} Hz, 3 ms]")
    print(f"  estimate            : {res['S_bps']:.2f} bits/s")
    print(f"  Poisson at same rate: {theory_poiss:.2f} bits/s")
    assert np.isfinite(res["S_bps"])
    assert res["S_bps"] < theory_poiss, (
        "Regular bursts should have lower entropy than rate-matched Poisson")


if __name__ == "__main__":
    test_poisson_matches_theory()
    test_regular_bursts_less_than_poisson()
    print("\nAll sanity checks passed.")
