from utils import *

#################################### Define parameter ####################################

metric = 'euclidean' # what metric to use for persistence
numt = 120000 # number of points kept in time linear sampling
dim = 6 # PCA dimension
sig = 0.1 # smoothing widt spikes -> firing rates
perc = 0.5 # ratio most active population states kept
eps = 0.15 # radial dimension in downsampling
k0 = 0.05 # *100% number of neighbours 
n_points = 1600 # number of points kept
maxdim = 1 # maximal homological dimension 
coeff = 47 # homology coefficient
params = {'epoch': 10000, 'lr': 0.1, 'p_norm': 6} # parameters for circular smoothing of coordinates

#################################### Compute firing rate  - skip if not neural data ####################################
from statsmodels.tsa.api import SimpleExpSmoothing 
spikes1_bu = []
for i in range(len(min_time)):                        
    spikes1_tmp = spk_count(spikes, res = 100000, dt_orig = 0.01, 
        min_time = min_time[i], max_time = max_time[i])[0]
    spikes1_bu.append(spikes1_tmp)
spikes1_bu = np.vstack(spikes1_bu)

if sig == 0:
    smoothed_time_series = SimpleExpSmoothing(np.sum(spikes1_bu,1)).fit(method="basinhopping")
    alpha = smoothed_time_series.params['smoothing_level']
else:
    alpha = sig
sspikes1_bu = np.zeros(np.shape(spikes1_bu))
for i in range(len(spikes1_bu[0])):
    sspikes1_bu[:,i] = SimpleExpSmoothing(spikes1_bu[:,i]).fit(smoothing_level = alpha, optimized = False).fittedvalues
data = np.sqrt(sspikes1_bu)

#################################### Downsample and dimension reduce ####################################
spksum = np.mean(data,1)
# Note, speed filtering before this if relevant 
movetimes_speed_red = np.unique(np.round(np.linspace(0,len(movetimes_speed)-1,numt), 0).astype(int))
movetimes0 = movetimes_speed_red[np.argsort(spksum[movetimes_speed_red])[-int(perc*len(movetimes_speed_red)):]]
data_red = data[movetimes0,:]

data_dim_red = preprocessing.scale(data_red,axis = 0)
data_dim_red, e1, e2, var_exp = pca(data_dim_red, dim = dim)
data_dim_red /= np.sqrt(e2[:dim])
data_dim_red /= np.sqrt(np.sum(np.square(data_dim_red),1) )[:, None]
data_dim_red = np.real(data_dim_red)

startindex = np.argmax(np.sum(np.abs(data_dim_red),1))
movetimes1 = radial_downsampling(data_dim_red, epsilon = eps, startindex = startindex)
if (len(movetimes1)<n_points):
    n_points = len(movetimes1)

k1 = int(k0*len(movetimes1))
indstemp = sample_denoising(data_dim_red[movetimes1,:],  k = k1, num_sample = n_points, omega = 1, 
    metric = metric, bSmooth = True, bProd = False, bNorm = False)[0]

#################################### Compute persistent homology ####################################
X = squareform(pdist(data_dim_red[movetimes1[indstemp],:], metric))
thresh = np.percentile(X[~np.isinf(X)], 40)
if maxdim >1:
    hom_dims = list(range(maxdim+1))
    VR = VietorisRipsPersistence(
    homology_dimensions=hom_dims,
    metric='precomputed',
    coeff=47,
    max_edge_length= thresh,
    collapse_edges=False,  
    n_jobs=None  
    )
    diagrams = VR.fit_transform([X])
    dgms = from_giotto_to_ripser(diagrams[0])
persistence = ripser(X, maxdim=1, coeff=47, do_cocycles= True, distance_matrix = True, thresh = thresh)    
diagrams = persistence["dgms"] # the multiset describing the lives of the rips_real classes
if maxdim == 1:
    dgms  = diagrams

#################################### Compute Circular coordinates ####################################
cocycles = persistence["cocycles"][1] # the cocycle representatives for the 1-dim classes
num_cocycles = len(cocycles)
births1 = diagrams[1][:, 0] #the time of birth for the 1-dim classes
deaths1 = diagrams[1][:, 1] #the time of death for the 1-dim classes
lives1 = deaths1-1 # the lifetime for the 1-dim classes
iMax = np.argsort(lives1)

try:
    __, coords_ds, cb, g1 = get_coords_consistent(diagrams, X, cocycles, coeff = 47, ph_classes = [0,1], bConsistent = True, corr_thr = 1)
except:
    cb = np.eye(2)
    g1 = np.eye(2)
coords_ds = (cb@coords_ds)%1

#################################### Compute toroidal statistics ####################################
sspikes = data_red[movetimes1[indstemp]]
coords_mod2 = coords_ds.T.copy()*2*np.pi
phases_1 = get_phases(sspikes, coords_mod2, np.arange(n_points), [[i] for i in np.arange(n_points)])  
pcorr1 = match_phases(coords_mod2, sspikes, phases_1)
coords_mod1 = coords_mod2.copy()
coords_mod1[:,0] = 2*np.pi - coords_mod1[:,0]
phases_2 = get_phases(sspikes, coords_mod1, np.arange(n_points), [[i] for i in np.arange(n_points)])  
pcorr2 = match_phases(coords_mod1, sspikes, phases_2)
bRot = False
if np.median(pcorr2)> np.median(pcorr1):
    pcorr1 = pcorr2
    bRot = True
    phases_1 = phases_2
else:
    coords_mod1 = coords_mod2
pcorr2 = match_phases(coords_mod1, sspikes, phases_1, bSqr = True)
numbins = 10
nums = 1
bSqr = False
ts = np.linspace(0.01, 0.5, 50)
times = np.arange(len(coords_mod1))
num_neurons = len(sspikes[0,:])
coords = coords_mod1[times,:]
coords_tmp = np.random.rand(len(coords),2)*2*np.pi
pcorrs_all = np.zeros((len(ts), num_neurons))
for it, t in enumerate(ts):
    spk_sim = simulate_spk_hex(coords_tmp, phases_1, t = t, nums = nums)
    for i in range(num_neurons):
        mtot1 = binned_statistic_2d(coords_mod1[times,0], coords_mod1[times,1], sspikes[times,i], bins = numbins)[0]
        nans = np.isnan(mtot1)
        mtot1[nans] = np.mean(mtot1[~nans])
        mtot2 = binned_statistic_2d(coords_tmp[:,0], coords_tmp[:,1], spk_sim[:,i], bins = numbins)[0]
        nans = np.isnan(mtot2)
        mtot2[nans] = np.mean(mtot2[~nans])
        mtot2 = gaussian_filter(mtot2, sigma = 1)                
        pcorrs_all[it, i] = pearsonr(mtot1.flatten(), mtot2.flatten())[0]

np.savez('toroidal_stats', pcorrs_all = pcorrs_all, dgms = {'dgms': dgms}, movetimes0 = movetimes0, 
        movetimes1 = movetimes1, indstemp =  indstemp, coords_ds = coords_ds, gram_matrix = g1, 
        rot90 = bRot, phases = phases_1, pcorr_hex = pcorr1, pcorr_sqr = pcorr2)                                
