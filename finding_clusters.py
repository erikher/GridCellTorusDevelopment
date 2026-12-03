from utils import *

# First load data (spiketimes and start and end of session)

####################################### compute xcorrelation and spiking statistics  #######################################
num_neurons = len(spikes)
rs2_all  = []
meanRate0_all = []
cv0_all = []
spk_f = np.zeros((0, num_neurons))
spk_c = np.zeros((0, num_neurons))
spk1 = np.zeros((0, num_neurons))
spk_tmp, __ = firing_rate(spikes, res = 10000, sigma = 1, dt_orig=0.1, min_time = min_time, max_time = max_time, bBoth = True, type = 'gauss')    
spk_f = np.concatenate((spk_f, spk_tmp),0)
spk_tmp = spk_count(spikes, res = 10000, dt_orig = 0.1, min_time = min_time, max_time = max_time)[0]
spk_c = np.concatenate((spk_c, spk_tmp),0)
spk_tmp = spk_count(spikes, res = 1000, dt_orig = 100, min_time = min_time-50, max_time = max_time+50)[0][1:-1,:]
spk1 = np.concatenate((spk1, spk_tmp),0)

rs2 = np.zeros(num_neurons)
stds2 = np.zeros(num_neurons)
pcs2 = np.zeros(num_neurons)
slope2 = np.zeros(num_neurons)
intercepts2 = np.zeros(num_neurons)
intercepts_err2 = np.zeros(num_neurons)
mean_spk = np.mean(spk_f, axis = 1)
for n in range(num_neurons):    
    lin1 = linregress(mean_spk, spk_f[:,n])
    rs2[n] = lin1.rvalue
    stds2[n] = lin1.stderr
    pcs2[n] = lin1.pvalue
    slope2[n] = lin1.slope
    intercepts2[n] = lin1.intercept
    intercepts_err2[n] = lin1.intercept_stderr
meanRate0 = np.mean(spk_c,0)/0.1
del spk_c


N = len(spk1[0])
cv0 = np.zeros(N)
for i in range(N):
    cv0[i] = sum(spk1[:,i]<np.std(spk1[:,i]))
cv0 /= len(spk1)
del spk1

rs2_all.append(rs2)
cv0_all.append(cv0)
meanRate0_all.append(meanRate0)

Xcorr = get_cross_corr(np.sqrt(spk_f), lencorr = 30, bNorm = False, bRand = False) + 1
Xcorr_min = np.min(Xcorr,axis = -1)
Xcorr_max = np.max(Xcorr,axis = -1)
xmin = np.min(np.concatenate((Xcorr_min.flatten()[None, :], Xcorr_min.T.flatten()[None, :]),0),0).reshape(Xcorr_min.shape)
xmax = np.max(np.concatenate((Xcorr_max.flatten()[None, :], Xcorr_max.T.flatten()[None, :]),0),0).reshape(Xcorr_max.shape)
nz = xmax==0
xmax[nz] = 1
Xcorr3 = xmin/xmax
Xcorr3[nz] = 1

####################################### Remove neurons  #######################################
meanRate_threshold_min = 0.2
cv_threshold = 0.5
num_stds = 2
num_neurons = len(Xcorr3)
indskeep = np.ones(num_neurons, dtype = bool)
for sess in range(len(rs2_all)): 
    rs_params, gm = fit_bimodal(rs2_all[sess], bPlot = False)
    rtol = rs_params[np.argmin([rs_params[0],rs_params[3]])*3] + num_stds*rs_params[np.argmin([rs_params[0],rs_params[3]])*3+1]
    meanRate_threshold_max = 4

    indskeep = (indskeep & (cv0_all[sess]<cv_threshold) & 
                (rs2_all[sess]<rtol) &
                (meanRate0_all[sess]>meanRate_threshold_min) & 
                (meanRate0_all[sess]<meanRate_threshold_max))
indskeep = np.where(indskeep)[0]
indskeep = indskeep[np.sum(Xcorr3[indskeep],1)>0]

####################################### Cluster neurons  #######################################
start = 0
send = 40
s3 = 0.5
d1 = Xcorr3[indskeep][:, indskeep].copy()
d1[np.isnan(d1)] = 1
k = int(len(d1)*1)
knn_indices = np.argsort(1-d1)[:, :k]
knn_dists = d1[np.arange(d1.shape[0])[:, None], knn_indices].copy()
d1[:] = 0
for i in range(len(d1)):
    d1[i, knn_indices[i]] = knn_dists[i]
d1 -= np.mean(d1,1)[:, None]
d1 = (d1@d1.T)
d1 /= np.sqrt(np.diagonal(d1)[:, None]@np.diagonal(d1)[None,:])
sumd1 = np.sum(d1,1)[:, None]
d1 /= sumd1
mat = {'d1': d1.T}
sio.savemat( '~/d1.mat', mat)
U, S, Vh = np.linalg.svd(np.eye(len(d1)) - d1.T, full_matrices=True)
mtmp = np.flip(1-S)[start:send]
knee = KneeLocator(np.arange(len(mtmp)), mtmp, curve='convex', direction='decreasing', S = 1, interp_method = 'interp1d')
tol = (1-mtmp[knee.knee]) + (mtmp[knee.knee]-mtmp[knee.knee+1])*0.5,
mat = {'tol': tol}
sio.savemat('~/tol.mat', mat)
os.system("export PATH=/Applications/MATLAB_R2025a.app/bin:$PATH\nmatlab -batch saveclusters; exit")  
clusters = sio.loadmat(results_folder  + '/cluster_inds.mat')['clusters'][0]
clusters = [np.array(cl,dtype = int) for cl in clusters]
ind1 = np.zeros(len(indskeep))
for ii, i in enumerate(clusters):
    if len(i.shape) == 0:
        ind1[i-1] = ii
    else:
        ind1[i[0]-1] = ii
ind1 = ind1.astype(int)
np.savez(folder + '_clusters', indskeep = indskeep, Sthrs = Sthrs)