import numpy as np
import pandas as pd

import pyaf.ForecastEngine as autof
import pyaf.TS.ModelSelection_Voting as tsvote

N = 80
df = pd.DataFrame({
    "Date" : pd.date_range("2000-01-01", periods = N, freq = "D"),
    "Signal" : 10.0 + np.arange(N) + np.sin(np.arange(N) / 3.0)
})

for lCriterion in ["MWU", "KendallTau"]:
    lEngine = autof.cForecastEngine()
    lEngine.mOptions.mModelSelection_Criterion = lCriterion

    lSelector = tsvote.cModelSelector_Condorcet()
    lSelector.mOptions = lEngine.mOptions
    lSelector.mHorizon = 2
    lSelector.mMaxCandidates = 1
    lSelector.mCriteriaValues = {"A" : {1 : 0.9, 2 : 0.5},
                                "B" : {1 : 0.5, 2 : 0.9},
                                "C" : {1 : 0.1, 2 : 0.1}}
    lSelector.filter_worst_criteria_values()
    assert(set(lSelector.mCriteriaValues) == {"A", "B"})

    lEngine.train(df, "Date", "Signal", 5)
    assert(lEngine.mSignalDecomposition.mBestModel is not None)
