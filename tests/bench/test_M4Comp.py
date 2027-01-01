import warnings

import pyaf.Bench.TS_datasets as tsds

import pyaf.Bench.MComp as mcomp

# M4Comp_BUSINESS-INDUSTRY.csv.gz
# M4Comp_DEMOGRAPHICS.csv.gz
# M4Comp_FINANCE.csv.gz
# M4Comp_INVENTORY.csv.gz
# M4Comp_CLIMATE.csv.gz
# M4Comp_ECONOMICS.csv.gz
# M4Comp_INTERNET-TELECOM.csv.gz



tester1 = mcomp.cMComp_Tester(tsds.load_M4_comp("BUSINESS-INDUSTRY") , "M4_COMP");
with warnings.catch_warnings():
    warnings.simplefilter("error")
    # tester1.testAllSignals()
    tester1.run_multiprocessed();

tester2 = mcomp.cMComp_Tester(tsds.load_M4_comp("DEMOGRAPHICS") , "M4_COMP");
with warnings.catch_warnings():
    warnings.simplefilter("error")
    # tester2.testAllSignals()
    tester2.run_multiprocessed();

tester3 = mcomp.cMComp_Tester(tsds.load_M4_comp("FINANCE") , "M4_COMP");
with warnings.catch_warnings():
    warnings.simplefilter("error")
    # tester3.testAllSignals()
    tester3.run_multiprocessed();

tester4 = mcomp.cMComp_Tester(tsds.load_M4_comp("INVENTORY") , "M4_COMP");
with warnings.catch_warnings():
    warnings.simplefilter("error")
    # tester4.testAllSignals()
    tester4.run_multiprocessed();

tester5 = mcomp.cMComp_Tester(tsds.load_M4_comp("CLIMATE") , "M4_COMP");
with warnings.catch_warnings():
    warnings.simplefilter("error")
    # tester5.testAllSignals()
    tester5.run_multiprocessed();

tester6 = mcomp.cMComp_Tester(tsds.load_M4_comp("ECONOMICS") , "M4_COMP");
with warnings.catch_warnings():
    warnings.simplefilter("error")
    # tester6.testSignals('ECON0137')
    # tester6.testSignal('ECON0299')
    # tester6.testAllSignals()
    tester6.run_multiprocessed();

tester7 = mcomp.cMComp_Tester(tsds.load_M4_comp("INTERNET-TELECOM") , "M4_COMP");
with warnings.catch_warnings():
    warnings.simplefilter("error")
    # tester7.testAllSignals()
    tester7.run_multiprocessed();
