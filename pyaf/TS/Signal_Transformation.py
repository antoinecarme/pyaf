#     #####             ####   ######       PyAF
#     ##  ##  ##   ##  ##  ##  ##           Python Automatic Forecasting
#     #####    ## ##   ######  ####   
#     ##        ##     ##  ##  ##           Version 5.x
#     ##       ##      ##  ##  ##           https://github.com/antoinecarme/pyaf
#             ##
# SPDX-FileCopyrightText: Copyright (c) (2017-) Antoine CARME <Antoine.Carme@outlook.com>
# SPDX-License-Identifier: BSD-3-Clause ( https://spdx.org/licenses/BSD-3-Clause.html )


import pandas as pd
import numpy as np

from . import Utils as tsutil
from . import Complexity as tscomplex

import sklearn.preprocessing


def testTransform_one_seed(tr1 , seed_value):
    df = pd.DataFrame(index = None);
    np.random.seed(seed_value)
    df['A'] = np.random.normal(0, 1.0, 10);
    df['A'] = df['A'].abs()
    # df['A'] = range(1, 6000);
    sig = df['A'];

    tr1.mOriginalSignal = "selfTestSignal";
    tr1.fit(sig)
    sig_scaled = tr1.scale_signal(sig.values)
    sig1 = tr1.apply(sig);
    df['A_scaled'] = sig_scaled
    df['A_transformed'] = sig1
    sig2 = tr1.invert(df['A_transformed'])
    n = np.linalg.norm(sig2 - sig)
    lName = tr1.get_name("Test")
    lEps = 1e-6
    lNotOK = (not lName.startswith('Quantized_')) and (n > lEps)
    if (lNotOK):
        tsutil.print_pyaf_detailed_info("'" + lName + "'" , " : ", n)
        tsutil.print_pyaf_detailed_info("A = " , sig.values.tolist())
        tsutil.print_pyaf_detailed_info("A_SCALED = " , sig_scaled.tolist())
        tsutil.print_pyaf_detailed_info("A_TRANSFORMED = " , sig1.tolist())
        tsutil.print_pyaf_detailed_info("A_TRANSFORMED_TR = " , sig2.tolist())    

        assert(n <= lEps)    


def testTransform(tr1):
    for seed_value in range(0,10,100):
        testTransform_one_seed(tr1, seed_value)

class cAbstractSignalTransform:
    def __init__(self):
        self.mOriginalSignal = None;
        self.mComplexity = tscomplex.eModelComplexity.High;
        self.mScaler = sklearn.preprocessing.MinMaxScaler();
        self.mDebug = False;
        pass

    def is_applicable(self, sig):
        return True;


    def checkSignalType(self, sig):
        # tsutil.print_pyaf_detailed_info(df.info());
        type2 = sig.dtype
        if(type2.kind == 'O'):
            raise tsutil.PyAF_Error('Invalid Signal Column Type ' + sig.dtype);

    def fit_scaling_params(self, sig):
        self.mScaler.fit(sig.reshape(-1, 1))

    def scale_signal(self, sig):
        return self.mScaler.transform(sig.reshape(-1, 1)).ravel()

    def rescale_signal(self, sig1):
        return self.mScaler.inverse_transform(sig1.reshape(-1, 1)).ravel()
        
    def fit(self , sig):
        # tsutil.print_pyaf_detailed_info("FIT_START", self.mOriginalSignal, sig.values[1:5]);
        self.checkSignalType(sig)
        self.fit_scaling_params(sig.values);
        sig1 = self.scale_signal(sig.values);
        self.specific_fit(sig1);
        # tsutil.print_pyaf_detailed_info("FIT_END", self.mOriginalSignal, sig1.values[1:5]);
        pass

    def apply(self, sig):
        # tsutil.print_pyaf_detailed_info("APPLY_START", self.mOriginalSignal, sig.values[1:5]);
        self.checkSignalType(sig)
        scaled_sig = self.scale_signal(sig.values);
        applied_sig = self.specific_apply(scaled_sig);
        # tsutil.print_pyaf_detailed_info("APPLY_END", self.mOriginalSignal, sig2.values[1:5]);
        if(self.mDebug):
            self.check_not_nan(sig2 , "transform_apply");
        return {"scaled" : scaled_sig, "applied" : applied_sig}

    def invert(self, sig1):
        # tsutil.print_pyaf_detailed_info("INVERT_START", self.mOriginalSignal, sig1.values[1:5]);
        inverted_sig = self.specific_invert(sig1.values);
        rescaled_sig = self.rescale_signal(inverted_sig);
        # tsutil.print_pyaf_detailed_info("INVERT_END", self.mOriginalSignal, rescaled_sig.values[1:5]);
        return {"inverted" : inverted_sig, "rescaled" : rescaled_sig}

    def transformDataset(self, df):
        apply_result = self.apply(df[self.mOriginalSignal])
        df[self.mOriginalSignal + "_scaled"] = apply_result["scaled"]
        df[self.get_name(self.mOriginalSignal)] = apply_result["applied"]
        return df;

    def test(self):
        import copy;
        tr1 = copy.deepcopy(self);
        testTransform(tr1);
        pass

    def dump_apply_invert(self, sig_before_apply, sig_after_apply):
        sig = pd.Series(index = None);
        sig['before_apply'] = sig_before_apply;
        sig['after_apply'] = sig_after_apply;
        
    def check_not_nan(self, sig , name):
        if(np.isnan(sig).any()):
            tsutil.print_pyaf_detailed_info("TRANSFORMATION_RESULT_WITH_NAN_IN_SIGNAL" , sig);
            raise tsutil.Internal_PyAF_Error("Invalid transformation for column '" + name + "'");
        pass


class cSignalTransform_None(cAbstractSignalTransform):

    def __init__(self):
        cAbstractSignalTransform.__init__(self);
        self.mFormula = "NoTransf";
        self.mComplexity = tscomplex.eModelComplexity.Low;
        pass

    def get_name(self, iSig):
        return "_" + str(iSig);
    
    def specific_fit(self , sig):
        pass
    
    def specific_apply(self, sig):
        return sig;
    
    def specific_invert(self, sig):
        return sig;

    def dump_values(self):
        logger = tsutil.get_pyaf_logger();
        logger.info("SIGNAL_TRANSFORMATION_MODEL_VALUES " + self.mFormula + " " + str(None));
        

class cSignalTransform_Accumulate(cAbstractSignalTransform):

    def __init__(self):
        cAbstractSignalTransform.__init__(self);
        self.mFormula = "Integration";
        self.mComplexity = tscomplex.eModelComplexity.Medium;
        self.mFirstValue = None;        
        pass

    def get_name(self, iSig):
        return "CumSum_" + str(iSig);
    
    def specific_fit(self , sig):
        self.mFirstValue = sig[0]
        pass
    
    def specific_apply(self, sig):
        return sig.cumsum(axis = 0)
    
    def specific_invert(self, sig):
        sig_diff = np.diff(sig)
        sig_orig = np.append([ self.mFirstValue ], sig_diff);
        return sig_orig;

    def dump_values(self):
        logger = tsutil.get_pyaf_logger();
        logger.info("SIGNAL_TRANSFORMATION_MODEL_VALUES " + self.mFormula + " " + str(None));

class cSignalTransform_Quantize(cAbstractSignalTransform):

    def __init__(self, iQuantiles):
        cAbstractSignalTransform.__init__(self);
        self.mQuantiles = iQuantiles;
        self.mFormula = "Quantization";
        self.mComplexity = tscomplex.eModelComplexity.High;
        pass

    def get_name(self, iSig):
        return "Quantized_" + str(self.mQuantiles) + "_" + str(iSig);

    def get_optimal_bin_number(self, sig):
        # https://en.wikipedia.org/wiki/Histogram#Variable_bin_widths
        # This choice of bins is motivated by maximizing the power of a Pearson chi-squared
        # test testing whether the bins do contain equal numbers of samples.
        # Q = 2*n^(2/5)
        N = sig.shape[0]
        Q = 2.0 * np.power(N , 2.0/5.0)
        Q = max(1, int(Q))
        return Q
    
    def specific_fit(self , sig):
        Q_optimal = self.get_optimal_bin_number(sig)
        Q = self.mQuantiles;
        Q = min(Q, Q_optimal)
        # tsutil.print_pyaf_detailed_info(
        #    "TRANSFORMATION_QUANTIZATION_OPTIMAL_RULE" ,
        #    sig.shape[0], self.mQuantiles, Q_optimal, Q);
        q = pd.Series(range(0,Q)).apply(lambda x : np.quantile(sig, x/Q))
        self.mCurve = q.to_dict()
        (self.mMin, self.mMax) = (min(self.mCurve.keys()), max(self.mCurve.keys()))
        pass

    def signal2quant(self, x):
        curve = self.mCurve;
        return min(curve.keys(), key=lambda y:abs(float(curve[y])-x))
    
    def specific_apply(self, sig):
        lSignal_Q = np.array([self.signal2quant(x) for x in sig]);
        return lSignal_Q;

    def quant2signal(self, x):
         curve = self.mCurve;
         key = int(x);
         if(key >= self.mMax):
             key = self.mMax;
         if(key <= self.mMin):
             key = self.mMin;            
         val = curve[key]
         return val;

    def specific_invert(self, sig):
        lSignal = np.array([self.quant2signal(x) for x in sig])
        return lSignal;

    def dump_values(self):
        logger = tsutil.get_pyaf_logger();
        logger.info("QUANTIZE_TRANSFORMATION_MIN_MAX_CURVE " + self.mFormula + " " + str((self.mMin , self.mMax)) + " " + str(self.mCurve));



class cSignalTransform_BoxCox(cAbstractSignalTransform):

    def __init__(self, iLambda):
        cAbstractSignalTransform.__init__(self);
        self.mLambda = iLambda;
        self.mComplexity = tscomplex.eModelComplexity.High;
        self.mFormula = "BoxCox(Lambda=" + str(self.mLambda) + ")";
        self.mScaler = sklearn.preprocessing.MaxAbsScaler();
        pass

    def get_name(self, iSig):
        return "Box_Cox_" + str(self.mLambda) + "_" + str(iSig);

    def specific_fit(self, sig):
        pass
    

    def specific_apply(self, sig):
        lEps = 1e-3
        # assert(sig.min() > -lEps)
        log_sig = np.log(sig.clip(lEps, None))
        if(abs(self.mLambda) <= 0.001):
            return log_sig;
        lLimit = 5.0 / abs(self.mLambda)
        # log_sig = log_sig.clip(-lLimit , lLimit)
        sig1 = (np.exp(log_sig * self.mLambda) - 1) / self.mLambda
        return sig1;

    def invert_value(self, y):
        x = y;
        lEps = 1e-5
        x0 = self.mLambda * x + 1
        x1 = np.log(x0.clip(lEps, None)) / self.mLambda;
        return np.exp(x1).clip(0, 1) ;        
    
    def specific_invert(self, sig):
        if(abs(self.mLambda) <= 0.001):
            sig1 = sig.clip(-1.e2 , 1.e2)
            sig_orig = np.exp(sig1).clip(0, 1);
            return sig_orig;
        sig_pos = self.invert_value(sig)
        return sig_pos;

    def dump_values(self):
        logger = tsutil.get_pyaf_logger();
        logger.info("BOX_COX_TRANSFORMATION_LAMBDA " + self.mFormula + " " + str(self.mLambda));


class cSignalTransform_Differencing(cAbstractSignalTransform):

    def __init__(self):
        cAbstractSignalTransform.__init__(self);
        self.mFirstValue = None;
        self.mFormula = "Difference";
        self.mComplexity = tscomplex.eModelComplexity.Medium;
        pass

    def get_name(self, iSig):
        return "Diff_" + str(iSig);

    def specific_fit(self, sig):
        # tsutil.print_pyaf_detailed_info(sig.head());
        self.mFirstValue = sig[0];
        pass
    

    def specific_apply(self, sig):
        sig_diff = np.diff(sig)
        lResult = np.append([ sig[0] - self.mFirstValue ], sig_diff);
        return lResult
    
    def specific_invert(self, sig):
        sig_cumsum = pd.Series(sig).cumsum().values;
        sig_orig = sig_cumsum + self.mFirstValue;
        return sig_orig;

    def dump_values(self):
        logger = tsutil.get_pyaf_logger();
        logger.info("DIFFERENCING_TRANSFORMATION " + self.mFormula + " " + str(self.mFirstValue));


class cSignalTransform_RelativeDifferencing(cAbstractSignalTransform):

    def __init__(self):
        cAbstractSignalTransform.__init__(self);
        self.mFirstValue = None;
        self.mFormula = "RelativeDifference";
        self.mComplexity = tscomplex.eModelComplexity.Medium;
        self.mScaler = sklearn.preprocessing.MaxAbsScaler();
        pass

    def get_name(self, iSig):
        return "RelDiff_" + str(iSig);
    
    def specific_fit(self, sig):
        self.mFirstValue = sig[0];
        pass

    def specific_apply(self, sig):
        # tsutil.print_pyaf_detailed_info("RelDiff_apply_DEBUG_START" , self.mFirstValue, sig[0:10]);
        sig_diff = np.diff(sig);
        sig_shifted = sig[:-1]
        rate = np.divide(sig_diff, sig_shifted, out=np.zeros_like(sig_diff), where=sig_shifted!=0)
        rate = np.append([0.0], rate)
        # tsutil.print_pyaf_detailed_info("RelDiff_apply_DEBUG_END", rate[0:10]);
        return rate;


    def specific_invert(self, sig):
        # tsutil.print_pyaf_detailed_info("RelDiff_invert_DEBUG_START" , self.mFirstValue, sig[0:10]);
        rate = sig + 1;
        rate_cum = np.cumprod(rate).clip(-1e7, 1e7);
        sig_orig = self.mFirstValue * rate_cum;
        # tsutil.print_pyaf_detailed_info("RelDiff_invert_DEBUG_END", sig_orig[:10]);
        return sig_orig;

    def dump_values(self):
        logger = tsutil.get_pyaf_logger();
        logger.info("REALTIVE_DIFFERENCING_TRANSFORMATION " + self.mFormula + " " + str(self.mFirstValue));

class cSignalTransform_Logit(cAbstractSignalTransform):

    def __init__(self):
        cAbstractSignalTransform.__init__(self);
        self.mFormula = "Logit";
        self.mComplexity = tscomplex.eModelComplexity.Medium;
        pass

    def get_name(self, iSig):
        return "Logit_" + str(iSig);


    def is_applicable(self, sig):
        return True;

    def specific_fit(self, sig):
        pass

    def logit(self, x):
        eps = 1.0e-7;
        x1 = np.clip(x, eps, 1 - eps)
        y = np.log(x1) - np.log(1 - x1);
        return y;

    def inv_logit(self, y):
        y1 = np.clip(y, -20, 20)
        x = np.exp(y1);
        p = x / (1 + x);
        return p;

    def specific_apply(self, sig):
        # logit
        sig1 = self.logit(sig)
        return sig1;
    
    def specific_invert(self, sig):
        # logit
        sig1 = self.inv_logit(sig)
        return sig1;

    def dump_values(self):
        logger = tsutil.get_pyaf_logger();
        logger.info("LOGIT_TRANSFORMATION " + self.mFormula );

        

class cSignalTransform_Anscombe(cAbstractSignalTransform):
    '''
    More suitable for poissonnian signals (counts)
    See https://en.wikipedia.org/wiki/Anscombe_transform
    '''

    def __init__(self):
        cAbstractSignalTransform.__init__(self);
        self.mComplexity = tscomplex.eModelComplexity.High;
        self.mFormula = "Anscombe";
        self.mConstant = 3.0/ 8.0;
        pass

    def get_name(self, iSig):
        return "Anscombe_" + str(iSig);
    
    def specific_fit(self , sig):
        pass
    
    def specific_apply(self, sig):
        y = 2 * np.sqrt(sig + self.mConstant)
        return y;
    
    def specific_invert(self, sig):
        y1 = sig # .clip(1.22, 2.34)
        x = (y1/2 * y1/2) - self.mConstant
        return x;

    def dump_values(self):
        logger = tsutil.get_pyaf_logger();
        logger.info("ANSCOMBE_TRANSFORMATION " + self.mFormula + " " + str(self.mConstant));


class cSignalTransform_Fisher(cAbstractSignalTransform):
    '''
    https://en.wikipedia.org/wiki/Fisher_transformation
    '''

    def __init__(self):
        cAbstractSignalTransform.__init__(self);
        self.mFormula = "Fisher";
        self.mComplexity = tscomplex.eModelComplexity.High;
        pass

    def get_name(self, iSig):
        return "Fisher_" + str(iSig);
    
    def specific_fit(self , sig):
        pass
    
    def specific_apply(self, sig):
        eps = 1.0e-7;
        y = np.arctanh(np.clip(sig , -1 + eps , 1.0 - eps))
        return y;
    
    def specific_invert(self, sig):
        x = np.tanh(sig);
        return x;

    def dump_values(self):
        logger = tsutil.get_pyaf_logger();
        logger.info("FISCHER_TRANSFORMATION " + self.mFormula);


def create_tranformation(iName , arg):
    if(iName == 'None'):
        return cSignalTransform_None();

    if(iName == 'Difference'):
        return cSignalTransform_Differencing()
    
    if(iName == 'RelativeDifference'):
        return cSignalTransform_RelativeDifferencing()
            
    if(iName == 'Integration'):
        return cSignalTransform_Accumulate()
        
    if(iName == 'BoxCox'):
        return cSignalTransform_BoxCox(arg)
    
    if(iName == 'Quantization'):
        return cSignalTransform_Quantize(arg)
        
    if(iName == 'Logit'):
        return cSignalTransform_Logit()
        
    if(iName == 'Fisher'):
        return cSignalTransform_Fisher()
        
    if(iName == 'Anscombe'):
        return cSignalTransform_Anscombe()

    # assert(0)
    return None


class cTransformationEstimator:
    
    def __init__(self):
        self.mSignalFrame = None
        self.mTransformList = {}

    def validateTransformation(self , transf , df, iTime, iSignal):
        lName = transf.get_name("");
        lIsApplicable = transf.is_applicable(df[iSignal]);
        if(lIsApplicable):
            # tsutil.print_pyaf_detailed_info("Adding Transformation " , lName);
            # transf.test()
            self.mTransformList = self.mTransformList + [transf];


    
    def defineTransformations(self , df, iTime, iSignal):
        self.mTransformList = [];
        if(self.mOptions.mActiveTransformations['None']):
            self.validateTransformation(cSignalTransform_None() , df, iTime, iSignal);

        if(self.mOptions.mActiveTransformations['Difference']):
            self.validateTransformation(cSignalTransform_Differencing() , df, iTime, iSignal);

        if(self.mOptions.mActiveTransformations['RelativeDifference']):
            self.validateTransformation(cSignalTransform_RelativeDifferencing() , df, iTime, iSignal);
            
        if(self.mOptions.mActiveTransformations['Integration']):
            self.validateTransformation(cSignalTransform_Accumulate() , df, iTime, iSignal);

        if(self.mOptions.mActiveTransformations['BoxCox']):
            for i in self.mOptions.mBoxCoxOrders:
                self.validateTransformation(cSignalTransform_BoxCox(i) , df, iTime, iSignal);

        if(self.mOptions.mActiveTransformations['Quantization']):
            for q in self.mOptions.mQuantiles:
                self.validateTransformation(cSignalTransform_Quantize(q) , df, iTime, iSignal);
        
        if(self.mOptions.mActiveTransformations['Logit']):
            self.validateTransformation(cSignalTransform_Logit() , df, iTime, iSignal);
        
        if(self.mOptions.mActiveTransformations['Fisher']):
            self.validateTransformation(cSignalTransform_Fisher() , df, iTime, iSignal);
        
        if(self.mOptions.mActiveTransformations['Anscombe']):
            self.validateTransformation(cSignalTransform_Anscombe() , df, iTime, iSignal);
        
