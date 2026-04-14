import matplotlib.pyplot as plt
from sNMO.utils.spike_train_utils import cast_backend_spk, binned_fr, binned_fr_pop, \
build_networkx_graph, build_isi_from_spike_train, bin_signal, ecv2, cv, elv, rolling_window, pcv2, \
_bin_counts, binary_spike_train
import numpy as np
from brian2.units import second, ms
from brian2 import SpikeGeneratorGroup, SpikeMonitor, Network
from joblib import dump, load

import os
TEST_SPIKE_MON = True
file_path = os.path.dirname(os.path.realpath(__file__))
def test_check_backend_spk():
    print("Testing check_backend_spk")
    #test case 1: check_backend_spk should return the numpy array if it is already a numpy array
    arr = np.random.randint(0, 100, (1000, 100))
    assert np.isclose(cast_backend_spk(arr), arr).all(); print("test case 1 passed")

    #test case 2: check_backend_spk should return the numpy array if it is a dict
    arr = np.random.randint(0, 100, (1000, 100))
    arr_dict = {i: arr[i] for i in range(arr.shape[0])}
    out = np.array(cast_backend_spk(arr_dict))
    assert np.isclose(out, arr).all(); print("test case 2 passed")

    #test case 3: check_backend_spk should return unitless numpy array if it is a list of quantities
    arr = np.random.randint(0, 100, (1000, 100))
    arr_units = [i*second for i in arr]
    out = np.array(cast_backend_spk(arr_units))
    assert np.isclose(out, np.array(arr)).all(); print("test case 3 passed")

    #test case 4: check_backend_spk should convert the units to seconds if it is a list of quantities, and then remove the units
    arr = np.random.randint(0, 100, (1000, 100))
    arr = [i*ms for i in arr]
    out = cast_backend_spk(arr)
    assert np.isclose(out[0], arr[0]/second).all(); print("test case 4 passed")

    #test case 5: check_backend_spk should convert the units to seconds if it is a dict of quantities, and then remove the units
    arr = np.random.randint(0, 100, (1000, 100))
    arr_dict = {i: arr[i]*ms for i in range(arr.shape[0])}
    out = cast_backend_spk(arr_dict)
    assert np.isclose(out[0], arr[0]/1000).all(); print("test case 5 passed")

    #test case 6: check_backend_spk should handle a ragged array
    arr = np.random.randint(0, 100, (1000, 100))
    arr_units = [i[:np.random.randint(100)]*ms for i in arr]
    arr_units[0] = arr_units[0][:50]  # make the first
    out = cast_backend_spk(arr_units)
    assert np.isclose(out[0][0], arr_units[0][0]/second).all(); print("test case 6 passed")


    if TEST_SPIKE_MON:
        #test case 6: check_backend_spk should convert the units to seconds if it is a SpikeMonitor
        spikes = SpikeGeneratorGroup(3, [0, 1, 2], [0, 1, 2]*ms)
        spike_mon = SpikeMonitor(spikes)
        net = Network(spikes, spike_mon)
        net.run(5*second, report='text')
        out = cast_backend_spk(spike_mon)
        assert np.isclose(out[1], 1/1000); print("test case 6 passed")
        out2 = cast_backend_spk(spike_mon.spike_trains())
        assert np.isclose(out2[1], 1/1000); print("test case 7 passed")
        assert np.isclose(out[1], out2[1]); print("test case 9 passed")
        #try the same with the list
        out3 =[cast_backend_spk(x) for _,x  in spike_mon.spike_trains().items()]
        assert np.isclose(out3[1][0], 1/1000); print("test case 8 passed")

    #test case 7: check_backend_spk should handle a 3 level nested list
    arr = np.random.randint(0, 100, (1000, 100))
    arr_units = [[i*ms for i in arr] for _ in range(3)]
    out = cast_backend_spk(arr_units)
    assert np.isclose(out[0][0], arr[0]/1000).all(); print("test case 10 passed")

    #test case 8: check_backend_spk should handle a a single level list
    arr = np.random.randint(0, 100, (100))
    arr_units = [arr*ms]
    out = cast_backend_spk(arr_units)
    assert np.isclose(out[0], arr/1000).all(); print("test case 11 passed")
    out = cast_backend_spk(arr)
    assert np.isclose(out[0], arr[0]).all(); print("test case 12 passed")

    arr = load(os.path.join(file_path, 'demo_spikes_N4.joblib'))
    out = cast_backend_spk(arr)
    assert np.isclose(out[0], arr[0]).all(); print("test case 13 passed")
    assert out.shape[0] == len(arr); print("test case 14 passed")

    arr

def test_binned_fr():
    print("Testing binned_fr")
    if TEST_SPIKE_MON:
        #test case 1: check_backend_spk should convert the units to seconds if it is a SpikeMonitor
        spikes = SpikeGeneratorGroup(3, np.array([1, 0, 1, 1, 1, 0, 1, 0, 1, 2]), np.array([443, 454, 427, 263, 430,  34, 205,  80, 419,  49])*ms)
        spike_mon = SpikeMonitor(spikes)
        net = Network(spikes, spike_mon)
        net.run(5*second, report='text')
        out = [binned_fr(x, 1)[0] for _,x  in spike_mon.spike_trains().items() if _ < 500]
        assert np.isclose(out[1][1], 0); print("test case 1 passed")
        #what happens if pass a list of spike trains?
        out = binned_fr(cast_backend_spk(spike_mon), 1)[0]
        assert out.shape == (3, 2); print("test case 2 passed")

        #try binned fr_pop
        out = binned_fr_pop(spike_mon, 1)[0]
        assert out.shape == (2,); print("test case 3 passed")

    #make some bins and pass em in
    spike_trains = load(os.path.join(file_path, 'fig6_state_model_netres.pkl'))
    bins = np.arange(0, 205, 5)*1000
    for _, x in spike_trains.items():
        unit = np.diff(x)/second * 1000
        if len(unit) < 2:
            unit = np.array([1,1])
        pointwise_cv2 = pcv2(unit)
        _, binned_cv2 = bin_signal(np.cumsum(unit)[1:], pointwise_cv2, bins=bins, bin_func=None)
    assert len(binned_cv2) == len(bins); print("test case 4 passed")
    
    #test case 3: check_backend_spk and binned_fr should handle a a dict items
    spikes = load(os.path.join(file_path, 'demo_spikes_N.joblib'))
    out = [binned_fr(x, 600)[0] for _,x  in spikes.items() if _ < 500]
    assert np.isclose(out[1][1], 0); print("test case 3 passed")



def test_binned_isi():
    print("Testing binned_isi")

    spikes = load(os.path.join(file_path, 'demo_spikes_N.joblib'))
    isi = [np.diff(x/second) for _,x  in spikes.items() if _ < 500]
    bins = np.arange(0, 100, 0.1)
    #test case 1: bin_signal with a list of spike trains and None bin signal should return the isis binned
    out = [bin_signal(np.cumsum(i), i, bins=bins, bin_func=None) for i in isi if len(i) > 1]

    test_first = np.hstack(out[0][1]) #assuming we didnt lose any values this should work out to the same as the original isi[0]
    assert np.all(np.isclose(test_first, isi[0])); print("test case 1 passed")

def test_binned_cv():
    print("Testing binned_cv")
    spikes = load(os.path.join(file_path, 'demo_spikes_N.joblib'))
    isi = [np.diff(x/second) for _,x  in spikes.items() if _ < 500]
    bins = np.arange(0, 100, 10)
    #test case 1: bin_signal with a list of spike trains and None bin signal should return the isis binned
    out = [bin_signal(np.cumsum(i), i, bins=bins, bin_func=None) for i in isi if len(i) > 1]
    
    #now compute the cv for each bin
    outcv = [cv(i) for i in out[0][1]]
    outcv2 = [ecv2(i) for i in out[0][1]]
    outlv = [elv(i) for i in out[0][1]]
    outcv, outcv2, outlv = np.nan_to_num(outcv), np.nan_to_num(outcv2), np.nan_to_num(outlv)
    assert len(outcv) == len(out[0][1]); print("test case 1 passed")
    # plt.figure()
    # plt.scatter(np.cumsum(isi[0]), isi[0]*1000)
    # plt.yscale('log')
    # plt.twinx()
    # plt.plot(bins, outcv2, label='ecv2')
    # plt.plot(bins, outcv, label='cv')
    # plt.plot(bins, outlv, label='elv')
    # plt.legend()
    # plt.show()
        

def test_misc():
    arr = load(os.path.join(file_path, './/demo_spikes_N4.joblib'))
    isi = build_isi_from_spike_train([arr])[0]
    assert isi.shape[0] == 37; print("test case 1 passed")

def test_rolling_window():
    #make a sine wave for testing
    x = np.linspace(0, 10, 1000)
    y = np.sin(x)
    #test case 1: rolling window should return the correct shape
    x, out = rolling_window(x, y, 10)
    assert out.shape == (1000, 10); print("test case 1 passed")

    plt.plot(x, out.mean(axis=1))
    plt.plot(x, y)
    plt.pause(0.1)

def test_bin_signal():
    #test case 3: on real data
    dict_isis = load(os.path.join(file_path, 'test_isis.joblib'))
    isi, bins = dict_isis['isis'], dict_isis['bins']
    _, out = bin_signal(np.cumsum(isi), isi, bins=bins, bin_func=None, lags=2)
    #assert isi.shape[0] == expected_shape; print("test case 3 passed")
    x = np.linspace(0, 10, 1000)
    y = np.sin(x)
    bins = np.arange(0, 10, 1)
    #test case 1: bin_signal should return the correct shape
    bins, out = bin_signal(x, y, bins=bins, bin_func=np.mean)
    assert out.shape == (10,); print("test case 1 passed")
    

    lags = 2
    _, out_with_lags = bin_signal(x, y, bins=bins, bin_func=np.mean, lags=lags)
    assert out_with_lags.shape == (10,); print("test case 2 passed")



def test_nx_func():
    print("Testing nx_func")
    #load the connmatrix
    connmatrix = load(os.path.join(file_path, 'demo_connmatrix.joblib'))
    #test case 1: build_networkx_graph should return a networkx graph
    g = build_networkx_graph(connmatrix["IE"], connmatrix["EI"])
    assert g.number_of_nodes() == 1000; print("test case 1 passed")
    assert g.number_of_edges() == len(connmatrix["IE"].T)+len(connmatrix["EI"].T); print("test case 2 passed")


if __name__ == '__main__':
    test_binned_fr()
    test_bin_signal()
    test_check_backend_spk()
    test_rolling_window()
    test_misc()
    test_binned_cv()
    test_binned_isi()
    test_bin_boundary_consistency()
    test_binned_fr_pop_matches_binned_fr()
    test_bin_signal_padding_boundary()
    test_bin_signal_lags_boundary()
    #test_nx_func()
    

def test_bin_boundary_consistency():
    """A spike landing exactly on a bin edge should be assigned to the same bin
    by _bin_counts, binned_fr, bin_signal, and binary_spike_train."""
    print("Testing bin_boundary_consistency")

    # Spike at exactly t=5.0, with bins [0, 5, 10, 15]
    spike_times = np.array([5.0])
    bins_left = np.array([0.0, 5.0, 10.0, 15.0])
    binsize = 5.0

    # _bin_counts: [left, right) — spike at 5.0 should land in bin index 1 ([5, 10))
    counts = _bin_counts(spike_times, bins_left, binsize)
    assert counts[1] == 1 and counts[0] == 0, f"_bin_counts boundary failed: {counts}"
    print("  _bin_counts: passed")

    # binned_fr: same convention — spike at 5.0s, bins in seconds
    fr, _ = binned_fr(spike_times, end_time=20.0, bins=bins_left)
    assert fr[1] > 0 and fr[0] == 0, f"binned_fr boundary failed: {fr}"
    print("  binned_fr: passed")

    # bin_signal: [left, right) — X position at 5.0 should land in bin 1
    signal_bins, signal_out = bin_signal(spike_times, np.array([1.0]), bins=bins_left, bin_func=np.sum, padding=None)
    assert signal_out[1] == 1.0 and signal_out[0] == 0.0, f"bin_signal boundary failed: {signal_out}"
    print("  bin_signal: passed")

    # binary_spike_train uses np.histogram edge convention: edges [0,5,10,15,20]
    # spike at 5.0 → bin index 1 ([5, 10))
    edges = np.array([0.0, 5.0, 10.0, 15.0, 20.0])
    hist, _ = binary_spike_train(spike_times, bins=edges, binary=False)
    assert hist[1] == 1 and hist[0] == 0, f"binary_spike_train boundary failed: {hist}"
    print("  binary_spike_train: passed")

    # Additional: spike at exactly t=0.0 (first bin left edge)
    spike_at_zero = np.array([0.0])
    counts_zero = _bin_counts(spike_at_zero, bins_left, binsize)
    assert counts_zero[0] == 1, f"_bin_counts t=0 failed: {counts_zero}"

    _, sig_zero = bin_signal(spike_at_zero, np.array([1.0]), bins=bins_left, bin_func=np.sum, padding=None)
    assert sig_zero[0] == 1.0, f"bin_signal t=0 failed: {sig_zero}"
    print("  boundary at t=0: passed")

    # Spike at exactly the RIGHT edge of the last bin (bins[-1] + binsize = 20.0)
    # Under strict [left, right), this spike should be EXCLUDED from all bins.
    spike_at_right_edge = np.array([20.0])
    counts_right = _bin_counts(spike_at_right_edge, bins_left, binsize)
    assert counts_right.sum() == 0, \
        f"_bin_counts: spike at right edge of last bin should be excluded, got: {counts_right}"
    print("  _bin_counts last-bin right-edge exclusion: passed")

    fr_right, _ = binned_fr(spike_at_right_edge, end_time=25.0, bins=bins_left)
    assert fr_right[-1] == 0, \
        f"binned_fr: spike at right edge of last bin should be excluded, got: {fr_right}"
    print("  binned_fr last-bin right-edge exclusion: passed")

    _, sig_right = bin_signal(spike_at_right_edge, np.array([1.0]), bins=bins_left, bin_func=np.sum, padding=None)
    assert sig_right[-1] == 0, \
        f"bin_signal: spike at right edge of last bin should be excluded, got: {sig_right}"
    print("  bin_signal last-bin right-edge exclusion: passed")

    print("test_bin_boundary_consistency: ALL PASSED")


def test_binned_fr_pop_matches_binned_fr():
    """binned_fr_pop should produce the same result as averaging per-unit binned_fr."""
    print("Testing binned_fr_pop_matches_binned_fr")

    # Create 5 fake units with known spike times (in seconds)
    rng = np.random.default_rng(42)
    spike_trains = [np.sort(rng.uniform(0, 10, size=rng.integers(5, 50))) for _ in range(5)]

    end_time = 10.0
    binsize = 2.0
    bins = np.arange(0, end_time, binsize)

    # Compute via binned_fr_pop
    pop_fr, pop_bins = binned_fr_pop(spike_trains, end_time, popsize=5, bins=bins)

    # Compute via per-unit binned_fr then average
    per_unit_fr = np.array([binned_fr(st, end_time, bins=bins)[0] for st in spike_trains])
    manual_pop_fr = np.nanmean(per_unit_fr, axis=0)

    assert np.allclose(pop_fr, manual_pop_fr), \
        f"binned_fr_pop mismatch:\n  pop: {pop_fr}\n  manual: {manual_pop_fr}"
    assert np.array_equal(pop_bins, bins)
    print("test_binned_fr_pop_matches_binned_fr: PASSED")


def test_bin_signal_padding_boundary():
    """Verify that padding='same' doesn't leak padded values into wrong bins at boundaries."""
    print("Testing bin_signal_padding_boundary")

    # --- Part A: bin assignment at boundary (no padding path) ---
    X = np.array([10.0])
    Y = np.array([99.0])
    bins = np.array([0.0, 5.0, 10.0, 15.0])

    # bin_func=np.sum does NOT trigger padding, so this tests pure bin assignment
    _, out_nopad = bin_signal(X, Y, bins=bins, bin_func=np.sum, padding=None)
    # bin 0: [0,5), bin 1: [5,10), bin 2: [10,15), bin 3: [15,20)
    assert out_nopad[2] == 99.0 and out_nopad[1] == 0.0, f"No-padding boundary failed: {out_nopad}"
    print("  no-padding boundary: passed")

    # --- Part B: actually exercise the padding path (requires bin_func=np.nanmean) ---
    # Use multiple data points so the padded edge bins get a meaningful mean
    X2 = np.array([2.0, 7.0, 12.0])
    Y2 = np.array([10.0, 20.0, 30.0])

    # With padding='same': padded values should fill edge bins but not leak across
    _, out_padded = bin_signal(X2, Y2, bins=bins, bin_func=np.nanmean, padding='same')
    # bin 2 ([10,15)) should contain the value 30.0 (plus padding influence)
    # bin 1 ([5,10)) should contain 20.0 (plus padding influence)
    # Key check: padding should NOT shift values between bins
    assert out_padded[2] >= 20.0, f"Padded bin 2 unexpectedly low: {out_padded}"
    assert out_padded[0] > 0, f"Edge bin 0 should have padding fill, got: {out_padded}"
    print("  padding path (nanmean): passed")

    # Without padding, edge bins with no data should be 0 (nan_to_num)
    _, out_nopad2 = bin_signal(X2, Y2, bins=bins, bin_func=np.nanmean, padding=None)
    # bin 3 ([15,20)) has no data → nanmean(empty) → nan → nan_to_num → 0
    assert out_nopad2[3] == 0.0, f"Empty bin without padding should be 0, got: {out_nopad2}"
    print("  no-padding empty bin: passed")

    print("test_bin_signal_padding_boundary: PASSED")


def test_bin_signal_lags_boundary():
    """Verify that with lags, overlapping bins use [left, right) and spikes can appear in multiple bins."""
    print("Testing bin_signal_lags_boundary")

    # Signal: one point at t=10, bins at [0, 5, 10, 15], lags=3
    # Bin 1 becomes [5-3, 10+3) = [2, 13), bin 2 becomes [10-3, 15+3) = [7, 18)
    # So t=10 should be in both bin 1 and bin 2
    X = np.array([10.0])
    Y = np.array([1.0])
    bins = np.array([0.0, 5.0, 10.0, 15.0])

    _, out = bin_signal(X, Y, bins=bins, bin_func=np.sum, padding=None, lags=3.0)

    assert out[1] == 1.0, f"With lags, t=10 should be in bin 1 (lagged), got: {out}"
    assert out[2] == 1.0, f"With lags, t=10 should be in bin 2 (lagged), got: {out}"
    print("  lags overlap: passed")

    # t=10 should NOT be in bin 3 ([15-3, 15+3) = [12, 18)) — wait, it IS in [12,18)? No, 10 < 12. Correct.
    assert out[3] == 0.0, f"With lags, t=10 should NOT be in bin 3, got: {out}"
    print("  lags exclusion: passed")

    print("test_bin_signal_lags_boundary: PASSED")