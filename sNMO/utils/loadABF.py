"""ABF file loading via pyABF."""
import numpy as np
import pyabf

def loadABF(file_path, return_obj=False):
    """Load an ABF file into stacked sweep arrays (same I/O as ``loadNWB``).

    Parameters
    ----------
    file_path : str
        Path to the ``.abf`` file.
    return_obj : bool, optional
        Also return the underlying ``pyabf.ABF`` object, by default False.

    Returns
    -------
    tuple
        ``(dataX, dataY, dataC)`` arrays of shape ``(n_sweeps, n_timepoints)``
        — time (s), voltage (mV), current (pA) — plus the ABF object when
        ``return_obj``.
    """
    abf = pyabf.ABF(file_path)
    dataX = []
    dataY = []
    dataC = []
    for sweep in abf.sweepList:
        abf.setSweep(sweep)
        tempX = abf.sweepX
        tempY = abf.sweepY
        tempC = abf.sweepC
        dataX.append(tempX)
        dataY.append(tempY)
        dataC.append(tempC)
    npdataX = np.vstack(dataX)
    npdataY = np.vstack(dataY)
    npdataC = np.vstack(dataC)

    if return_obj == True:

        return npdataX, npdataY, npdataC, abf
    else:

        return npdataX, npdataY, npdataC

