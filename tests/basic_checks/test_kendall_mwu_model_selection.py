import numpy as np
import pandas as pd

import pyaf.ForecastEngine as autof
import pyaf.TS.ModelSelection_Voting as tsvote

N = 80
df = pd.DataFrame({
    "Date" : pd.date_range("2000-01-01", periods = N, freq = "D"),
    "Signal" : 10.0 + np.arange(N) + np.sin(np.arange(N) / 3.0)
})

lEngine = autof.cForecastEngine()
lPerfectKS = lEngine.computePerf(df.Signal, df.Signal, "perfect").mKS
lShiftedKS = lEngine.computePerf(df.Signal, df.Signal + 1000, "shifted").mKS
assert(lPerfectKS == 0.0)
assert(lShiftedKS == 1.0)
lEngine.mOptions.mModelSelection_Criterion = "KS"
lSelector = tsvote.cModelSelector_Condorcet()
lSelector.mOptions = lEngine.mOptions
assert(lSelector.isBetter(lPerfectKS, lShiftedKS) == 1)
assert(lSelector.isBetter(lShiftedKS, lPerfectKS) == 0)
lSelector.mHorizon = 2
lSelector.mMaxCandidates = 1
lSelector.mCriteriaValues = {"A" : {1 : lPerfectKS, 2 : 0.5},
                            "B" : {1 : 0.5, 2 : lPerfectKS},
                            "C" : {1 : lShiftedKS, 2 : lShiftedKS}}
lSelector.filter_worst_criteria_values()
assert(set(lSelector.mCriteriaValues) == {"A", "B"})

lLinearDF = pd.DataFrame({"Date" : np.arange(N), "Signal" : 10.0 + np.arange(N)})
for lVotingMethod in ["Condorcet", None]:
    lEngine = autof.cForecastEngine()
    lEngine.mOptions.mParallelMode = False
    lEngine.mOptions.mModelSelection_Criterion = "KS"
    lEngine.mOptions.mVotingMethod = lVotingMethod
    lEngine.mOptions.set_active_transformations(["None"])
    lEngine.mOptions.set_active_trends(["ConstantTrend", "LinearTrend"])
    lEngine.mOptions.set_active_periodics(["NoCycle"])
    lEngine.mOptions.set_active_autoregressions(["NoAR"])
    lEngine.mOptions.set_active_decomposition_types(["T+S+R"])
    lEngine.train(lLinearDF, "Date", "Signal", 5)
    lForecast = lEngine.forecast(lLinearDF, 5)
    assert(np.allclose(lForecast.Signal_Forecast.tail(5), 10.0 + np.arange(N, N + 5)))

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
