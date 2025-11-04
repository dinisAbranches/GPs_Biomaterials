# -*- coding: utf-8 -*-
"""
Last edit: 2025-10-31
Authors: Lília Dias & Dinis Abranches
"""

# =============================================================================
# Imports
# =============================================================================

# General
import warnings
import os

# Specific
import numpy 
from sklearn import preprocessing
from sklearn import metrics
from sklearn.model_selection import train_test_split
import gpflow
from matplotlib import pyplot as plt
import pandas as pd

# =============================================================================
# Configuration
# =============================================================================

# Path to "Datasets" folder
datasetPath=r'/path/to/Datasets'
# Target Property
targetProp='D1' # One of 'D1','D2','D3','D4','D5','D6','D7','D8'
# Define normalization methods
featureNorm=None # None,'Standardization','MinMax','LogStand'
labelNorm='Standardization' # None,'Standardization','LogStand'
# GP Configuration
gpConfig={'kernel':'RBF',
          'useWhiteKernel':False,
          'trainLikelihood':True}

# =============================================================================
# Main Functions
# =============================================================================

def normalize(inputArray,skScaler=None,method='Standardization',reverse=False):
    """
    normalize() normalizes (or unnormalizes) inputArray using the method
    specified and the skScaler provided.

    Parameters
    ----------
    inputArray : numpy array
        Array to be normalized. If dim>1, array is normalized column-wise.
    skScaler : scikit-learn preprocessing object or None
        Scikit-learn preprocessing object previosly fitted to data. If None,
        the object is fitted to inputArray.
        Default: None
    method : string, optional
        Normalization method to be used.
        Methods available:
            . Standardization - classic standardization, (x-mean(x))/std(x)
            . MinMax - scale to range (0,1)
            . LogStand - standardization on the log of the variable,
                         (log(x)-mean(log(x)))/std(log(x))
            . Log - simply convert x to log(x)
        Defalt: 'StanLogStand
    Returns
    -------
    inputArray : numpy array
        Normalized (or unnormalized) version of inputArray.
    skScaler : scikit-learn preprocessing object
        Scikit-learn preprocessing object fitted to inputArray. It is the same
        as the inputted skScaler, if it was provided.

    """
    # If inputArray is a labels vector of size (N,), reshape to (N,1)
    if inputArray.ndim==1:
        inputArray=inputArray.reshape((-1,1))
        warnings.warn('Input to normalize() was of shape (N,). It was assumed'\
                      +' to be a column array and converted to a (N,1) shape.')
    # If skScaler is None, train for the first time
    if skScaler is None:
        # Check method
        if method=='Standardization' or method=='MinMax': aux=inputArray
        elif method=='LogStand' or method=='Log': aux=numpy.log(inputArray)
        else: raise ValueError('Could not recognize method in normalize().')
        if method=='MinMax':
            skScaler=preprocessing.MinMaxScaler().fit(aux)
        elif method=='Log':
            skScaler='NA'
        else:
            skScaler=preprocessing.StandardScaler().fit(aux) 
    # Do main operation (normalize or unnormalize)
    if reverse:
        # Rescale the data back to its original distribution
        if method!='Log':
            inputArray=skScaler.inverse_transform(inputArray)
        # Check method
        if method=='LogStand' or method=='Log':
            inputArray=numpy.exp(inputArray)
    elif not reverse:
        # Check method
        if method=='Standardization' or method=='MinMax': aux=inputArray
        elif method=='LogStand' or method=='Log': aux=numpy.log(inputArray)
        else: raise ValueError('Could not recognize method in normalize().')
        if method!='Log':
            inputArray=skScaler.transform(aux)
        else:
            inputArray=aux
    # Return
    return inputArray,skScaler

def buildGP(X_Train,Y_Train,gpConfig={}):
    """
    buildGP() builds and fits a GP model using the training data provided.

    Parameters
    ----------
    X_Train : numpy array (N,K)
        Training features, where N is the number of data points and K is the
        number of independent features (e.g., sigma profile bins).
    Y_Train : numpy array (N,1)
        Training labels (e.g., property of a given molecule).
    gpConfig : dictionary, optional
        Dictionary containing the configuration of the GP. If a key is not
        present in the dictionary, its default value is used.
        Keys:
            . kernel : string
                Kernel to be used. One of:
                    . 'RBF' - gpflow.kernels.RBF()
                    . 'RQ' - gpflow.kernels.RationalQuadratic()
                    . 'Matern32' - gpflow.kernels.Matern32()
                    . 'Matern52' - gpflow.kernels.Matern52()
                The default is 'RQ'.
            . useWhiteKernel : boolean
                Whether to use a White kernel (gpflow.kernels.White).
                The default is True.
            . trainLikelihood : boolean
                Whether to treat the variance of the likelihood of the modeal
                as a trainable (or fitting) parameter. If False, this value is
                fixed at 10^-5.
                The default is True.
        The default is {}.
    Raises
    UserWarning
        Warning raised if the optimization (fitting) fails to converge.

    Returns
    -------
    model : gpflow.models.gpr.GPR object
        GP model.

    """
    # Unpack gpConfig
    kernel=gpConfig.get('kernel','RQ')
    useWhiteKernel=gpConfig.get('useWhiteKernel','True')
    trainLikelihood=gpConfig.get('trainLikelihood','True')
    # Select and initialize kernel
    if kernel=='RBF':
        gpKernel=gpflow.kernels.SquaredExponential()
    if kernel=='RQ':
        gpKernel=gpflow.kernels.RationalQuadratic()
    if kernel=='Matern32':
        gpKernel=gpflow.kernels.Matern32()
    if kernel=='Matern52':
        gpKernel=gpflow.kernels.Matern52()
    # Add White kernel
    if useWhiteKernel: gpKernel=gpKernel+gpflow.kernels.White()
    # Build GP model    
    model=gpflow.models.GPR((X_Train,Y_Train),gpKernel,noise_variance=10**-5)
    # Select whether the likelihood variance is trained
    gpflow.utilities.set_trainable(model.likelihood.variance,trainLikelihood)
    # Build optimizer
    optimizer=gpflow.optimizers.Scipy()
    # Fit GP to training data
    aux=optimizer.minimize(model.training_loss,
                           model.trainable_variables,
                           method='L-BFGS-B')
    # Check convergence
    if aux.success==False:
        warnings.warn('GP optimizer failed to converge.')
    # Output
    return model

def gpPredict(model,X):
    """
    gpPredict() returns the prediction and standard deviation of the GP model
    on the X data provided.

    Parameters
    ----------
    model : gpflow.models.gpr.GPR object
        GP model.
    X : numpy array (N,K)
        Training features, where N is the number of data points and K is the
        number of independent features (e.g., sigma profile bins).

    Returns
    -------
    Y : numpy array (N,1)
        GP predictions.
    STD : numpy array (N,1)
        GP standard deviations.

    """
    # Do GP prediction, obtaining mean and variance
    GP_Mean,GP_Var=model.predict_f(X)
    # Convert to numpy
    GP_Mean=GP_Mean.numpy()
    GP_Var=GP_Var.numpy()
    # Prepare outputs
    Y=GP_Mean
    STD=numpy.sqrt(GP_Var)
    # Output
    return Y,STD

# =============================================================================
# Main Script
# =============================================================================

# Load dataset
file=os.path.join(datasetPath,targetProp+'.xlsx')
dataset=pd.read_excel(file)
dataset=dataset.iloc[2:,:].astype('double')
dataset.iloc[:,0]=dataset.iloc[:,0].round()
# Get number of unique samples
N_samples=dataset.iloc[:,0].max()
# Initialize average containers
X_avg=numpy.zeros((int(N_samples),4))
Y_avg=numpy.zeros((int(N_samples),1))
count_avg=numpy.zeros((int(N_samples),1))
# Fill average containers
for index,row in dataset.iterrows():
    n=int(row.iloc[0])-1
    X_avg[n,:]=row.iloc[1:5].copy()
    Y_avg[n,:]+=row.iloc[5].copy()
    count_avg[n,:]+=1
# Compute average containers
Y_avg=Y_avg/count_avg
Y_avg_std=numpy.zeros((int(N_samples),1))
for index,row in dataset.iterrows():
    n=int(row.iloc[0])-1
    Y_avg_std[n,:]+=(row.iloc[5].copy()-Y_avg[n,:].copy())**2
Y_avg_std=numpy.sqrt((1/(count_avg-1))*Y_avg_std)
# Check if duplicated rows exist
if X_avg.shape!=numpy.unique(X_avg,axis=0).shape:
    print('Duplicated rows.')
# Check that all samples were used
if (count_avg<1).any():
    print('Unused samples.')
    X_avg=X_avg[count_avg.reshape(-1,)!=0,:]
    Y_avg=Y_avg[count_avg.reshape(-1,)!=0,:]
    Y_avg_std=Y_avg_std[count_avg.reshape(-1,)!=0,:]
    count_avg=count_avg[count_avg.reshape(-1,)!=0,:]
    oldNumbering=dataset.iloc[:,0].unique()
    newNumbering=numpy.array(list(range(1,oldNumbering.shape[0]+1)))
    dataset.iloc[:,0]=dataset.iloc[:,0].replace(oldNumbering,newNumbering)

# Stratify Y_avg
# Iterate over number of bins, trying to find the larger number of bins that
# guarantees at least 5 values per bin
for n in range(1,100):
    # Bin Y using n bins
    stratifyVector=pd.cut(Y_avg.reshape(-1,),n,labels=False)
    # Define isValid (all bins have at least 5 values)
    isValid=True
    # Check that all bins have at least 5 values
    for k in range(n):
        if numpy.count_nonzero(stratifyVector==k)<5:
            isValid=False
    #If isValid is false, n is too large; nBins must be the previous iteration
    if not isValid:
        nBins=n-1
        break
# Generate vector for stratified splitting based on labels
stratifyVector=pd.cut(Y_avg.reshape(-1,),nBins,labels=False)
# Perform splitting
n_Train,n_Test=train_test_split(
    numpy.unique(dataset.iloc[:,0].values).reshape(-1,1),train_size=0.8,
    random_state=13,stratify=stratifyVector)
X_Train=dataset.loc[dataset['Descriptor'].isin(n_Train.reshape(-1,))]\
    .iloc[:,1:5].to_numpy()
Y_Train=dataset.loc[dataset['Descriptor'].isin(n_Train.reshape(-1,))]\
    .iloc[:,5].to_numpy().reshape(-1,1)
X_Test=dataset.loc[dataset['Descriptor'].isin(n_Test.reshape(-1,))]\
    .iloc[:,1:5].to_numpy()
Y_Test=dataset.loc[dataset['Descriptor'].isin(n_Test.reshape(-1,))]\
    .iloc[:,5].to_numpy().reshape(-1,1)
# Normalize
X_Train_N=X_Train.copy()
X_Test_N=X_Test.copy()
Y_Train_N=Y_Train.copy()
skScaler_X=None
skScaler_Y=None
if featureNorm is not None:
    X_Train_N,skScaler_X=normalize(X_Train,method=featureNorm)
    X_Test_N,__=normalize(X_Test,method=featureNorm,skScaler=skScaler_X)
if labelNorm is not None:
    Y_Train_N,skScaler_Y=normalize(Y_Train,method=labelNorm)
# Train GP
model=buildGP(X_Train_N,Y_Train_N,gpConfig=gpConfig)
# Define avg train/test
X_avg_Train=X_avg[(n_Train-1).reshape(-1,).astype('int'),:].copy()
X_avg_Test=X_avg[(n_Test-1).reshape(-1,).astype('int'),:].copy()
Y_avg_Train=Y_avg[(n_Train-1).reshape(-1,).astype('int'),:].copy()
Y_avg_Test=Y_avg[(n_Test-1).reshape(-1,).astype('int'),:].copy()
Y_avg_std_Train=Y_avg_std[(n_Train-1).reshape(-1,).astype('int'),:].copy()
Y_avg_std_Test=Y_avg_std[(n_Test-1).reshape(-1,).astype('int'),:].copy()
# Normalize
X_avg_Train_N=X_avg_Train.copy()
X_avg_Test_N=X_avg_Test.copy()
Y_Train_N=Y_Train.copy()
Y_Test_N=Y_Test.copy()
if featureNorm is not None:
    X_avg_Train_N,__=normalize(X_avg_Train,method=featureNorm,
                               skScaler=skScaler_X)
    X_avg_Test_N,__=normalize(X_avg_Test,method=featureNorm,
                              skScaler=skScaler_X)
# Get GP predictions
Y_avg_Train_Pred_N,STD_Train_N=gpPredict(model,X_avg_Train_N)
Y_avgTest_Pred_N,STD_Test_N=gpPredict(model,X_avg_Test_N)
# Unnormalize
Y_avg_Train_Pred=Y_avg_Train_Pred_N.copy()
Y_avg_Test_Pred=Y_avgTest_Pred_N.copy()
if labelNorm is not None:
    Y_avg_Train_Pred,__=normalize(Y_avg_Train_Pred_N,skScaler=skScaler_Y,
                                  method=labelNorm,reverse=True)
    Y_avg_Test_Pred,__=normalize(Y_avgTest_Pred_N,skScaler=skScaler_Y,
                                 method=labelNorm,reverse=True)
STD_Train=STD_Train_N.copy()
STD_Test=STD_Test_N.copy()
if labelNorm=='Standardization':
    STD_Train=STD_Train_N*skScaler_Y.scale_
    STD_Test=STD_Test_N*skScaler_Y.scale_
if labelNorm=='LogStand':
    STD_Train=STD_Train_N*Y_avg_Train_Pred*skScaler_Y.scale_
    STD_Test=STD_Test_N*Y_avg_Test_Pred*skScaler_Y.scale_

# =============================================================================
# Plots
# =============================================================================

# Pyplot Configuration
plt.rcParams['figure.dpi']=600
plt.rcParams['savefig.dpi']=600
plt.rcParams['text.usetex']=False
plt.rcParams['font.family']='serif'
plt.rcParams['font.serif']='Arial'
plt.rcParams['font.weight']='bold'
plt.rcParams['mathtext.rm']='serif'
plt.rcParams['mathtext.it']='serif:italic'
plt.rcParams['mathtext.bf']='serif:bold'
plt.rcParams['mathtext.fontset']='custom'
plt.rcParams['axes.titlesize']=8
plt.rcParams['axes.labelsize']=8
plt.rcParams['xtick.labelsize']=7
plt.rcParams['ytick.labelsize']=7
plt.rcParams['font.size']=8
plt.rcParams["savefig.pad_inches"]=0.02

# Set varLabel
if targetProp=='D1':
    varLabel='Yield %'
elif targetProp=='D2':
    varLabel='Swelling ratio (at 24h)'
elif targetProp=='D3':
    varLabel='Thickness'
elif targetProp=='D4':
    varLabel='Opacity'
elif targetProp=='D5':
    varLabel='Porosity'
elif targetProp=='D6':
    varLabel='Pore Size $/ \mu m$'
elif targetProp=='D7':
    varLabel='Release Constant'
elif targetProp=='D8':
    varLabel='Fluorescence at Plateau'

# Histogram
plt.figure(figsize=(2.3,2))  
plt.hist(Y_Train[1:,0],color='white', edgecolor='black',hatch='.',
         label='$N_{Train}$ = '+str(Y_Train.shape[0]))
plt.hist(Y_Test[1:,0],color='white', edgecolor='red',hatch='x',
         label='$N_{Test}$ = '+str(Y_Test.shape[0]))
plt.xlabel(varLabel,weight='bold')
plt.ylabel('Count',weight='bold')
plt.legend()
plt.show()

# Parity Plot
plt.figure(figsize=(2.3,2))

plt.errorbar(Y_avg_Train.reshape(-1,),Y_avg_Train_Pred.reshape(-1,),
             yerr=STD_Train.reshape(-1,),fmt='ko',markersize=4)
plt.errorbar(Y_avg_Test.reshape(-1,),Y_avg_Test_Pred.reshape(-1,),
             yerr=STD_Test.reshape(-1,),fmt='rx',markersize=4)

ax=plt.gca()
ymin, ymax = ax.get_ylim()
xmin, xmax = ax.get_xlim()
axis_max=max(xmax,ymax)
axis_min=min(xmin,ymin)
v=[axis_min,axis_max]
plt.plot(v,v, 'k', linestyle="--",linewidth=1)
plt.xlim(v)
plt.ylim(v)
plt.xlabel('Exp. '+varLabel,weight='bold')
plt.ylabel('Pred. '+varLabel,weight='bold')
# Get metrics
R2_Train=metrics.r2_score(Y_avg_Train,Y_avg_Train_Pred)
R2_Test=metrics.r2_score(Y_avg_Test,Y_avg_Test_Pred)
MAE_Train=metrics.mean_absolute_error(Y_avg_Train,Y_avg_Train_Pred)
MAE_Test=metrics.mean_absolute_error(Y_avg_Test,Y_avg_Test_Pred)
# Print metrics in plot
plt.text(0.03,0.93,'MAE='+'{:.2f}'.format(MAE_Train),
         horizontalalignment='left',transform=plt.gca().transAxes,c='k')
plt.text(0.03,0.85,'MAE='+'{:.2f}'.format(MAE_Test),
         horizontalalignment='left',transform=plt.gca().transAxes,c='r')
plt.text(0.97,0.11,'$R^2=$'+'{:.2f}'.format(R2_Train),
         horizontalalignment='right',transform=plt.gca().transAxes,c='k')
plt.text(0.97,0.03,'$R^2=$'+'{:.2f}'.format(R2_Test),
         horizontalalignment='right',transform=plt.gca().transAxes,c='r')
plt.show()

# Total figure
plt.figure(figsize=(5,2.5))

X_Train=dataset.loc[dataset['Descriptor'].isin(n_Train.reshape(-1,))]\
    .iloc[:,1:5].to_numpy()
Y_Train=dataset.loc[dataset['Descriptor'].isin(n_Train.reshape(-1,))]\
    .iloc[:,5].to_numpy().reshape(-1,1)
X_Test=dataset.loc[dataset['Descriptor'].isin(n_Test.reshape(-1,))]\
    .iloc[:,1:5].to_numpy()
Y_Test=dataset.loc[dataset['Descriptor'].isin(n_Test.reshape(-1,))]\
    .iloc[:,5].to_numpy().reshape(-1,1)

plt.plot(dataset.loc[dataset['Descriptor'].isin(n_Train.reshape(-1,))]\
    .iloc[:,0].to_numpy(),Y_Train,'.k',markersize=2)
plt.plot(dataset.loc[dataset['Descriptor'].isin(n_Test.reshape(-1,))]\
    .iloc[:,0].to_numpy(),Y_Test,'.r',markersize=2)

full_n=numpy.concatenate((n_Train,n_Test),axis=0)
full_Y_avg_Pred=numpy.concatenate((Y_avg_Train_Pred,Y_avg_Test_Pred),axis=0)
full_STD_Pred=numpy.concatenate((STD_Train,STD_Test),axis=0)
fullVar=numpy.concatenate((full_n,full_Y_avg_Pred,full_STD_Pred),axis=1)
fullVar=fullVar[fullVar[:,0].argsort()]
plt.plot(fullVar[:,0],fullVar[:,1],'xb',markersize=4)    
f_lower=fullVar[:,1]-1.96*fullVar[:,2]
f_upper=fullVar[:,1]+1.96*fullVar[:,2]
plt.fill_between(fullVar[:,0],f_lower, f_upper,color='C0',alpha=0.2)
plt.xlabel('Sample Number',weight='bold')
plt.ylabel(varLabel,weight='bold')
plt.show()