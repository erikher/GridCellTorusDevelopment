import os
import numpy as np
import scipy.io as sio
from kneed import KneeLocator
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d, gaussian_filter
from scipy.stats import linregress, binned_statistic_2d, pearsonr
import numba
import matplotlib.pyplot as plt
from gtda.homology import VietorisRipsPersistence
from ripser import ripser
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsqr
from scipy.spatial.distance import pdist, squareform
from sklearn import preprocessing


def pca(data, dim=2):
    if dim < 1:
        return data, [0]
    m, n = data.shape
    R = np.cov(data, rowvar=False)
    evals, evecs = np.linalg.eig(R)
    idx = np.argsort(evals)[::-1]
    evecs = evecs[:, idx]
    evals = evals[idx]
    evecs = evecs[:, :dim]

    tot = np.sum(evals)
    var_exp = [(i / tot) * 100 for i in sorted(evals[:], reverse=True)]
    cum_var_exp = np.cumsum(var_exp)
    components = np.dot(evecs.T, data.T).T
    return components, evecs, evals[:dim], var_exp


@numba.njit(parallel=False, fastmath=True)
def radial_downsampling(data_in, epsilon=0.1, startindex=-1):
    n = data_in.shape[0]
    epsilon *= epsilon
    if startindex == -1:
        np.random.seed(0)
        startindex = np.random.randint(n)
    i = startindex
    j = 1
    inds = np.zeros(n,)
    inds1 = np.arange(n,)
    dists = np.zeros(n,)
    dists[i] = -1
    while len(inds1) > 0:
        i = inds1[np.argmin(dists[inds1])]
        disttemp = np.sum(np.square(data_in[i, :] - data_in[inds1, :]), 1) - epsilon
        d1 = dists[inds1]
        dw = d1 - disttemp < 0
        d1[dw] = disttemp[dw]
        dists[inds1] = d1
        inds[i] = 1
        inds1 = inds1[disttemp > 0]
    inds = np.where(inds)[0]
    return inds


def from_giotto_to_ripser(dgm):
    dgm_ret = []
    for i in range(int(np.max(dgm[:, 2])) + 1):
        dgm_ret.append(dgm[dgm[:, 2] == i, :2])
    if np.sum(np.isinf(dgm_ret[0])) == 0:
        dgm_ret[0] = np.concatenate((dgm_ret[0], np.array([0, np.inf])[np.newaxis, :]))
    return dgm_ret


def gs_cofficient(v1, v2):
    return np.dot(v2, v1) / np.dot(v1, v1)


def proj(v1, v2):
    return gs_cofficient(v1, v2) * v1


def GS(B):
    n = len(B)
    A = np.zeros((n, n))
    A[:, 0] = B[:, 0]
    for i in range(1, n):
        Ai = B[:, i]
        for j in range(0, i):
            Aj = B[:, j]
            Ai = Ai - proj(Aj, Ai)
        A[:, i] = Ai
    return A


def LLL(B, delta=3 / 4, thr=0.5):
    B = B.copy()
    Q = GS(B)
    change = np.eye(B.shape[0])

    def mu(i, j):
        v = B[:, i]
        u = Q[:, j]
        return np.dot(v, u) / np.dot(u, u)

    n, k = len(B), 1
    while k < n:
        # length reduction step
        for j in reversed(range(k)):
            if abs(mu(k, j)) > thr:
                mu_kj = mu(k, j)
                B[:, k] = B[:, k] - round(mu_kj) * B[:, j]
                change[:, k] = change[:, k] - round(mu_kj) * change[:, j]
                Q = GS(B)

        # swap step
        if np.dot(Q[:, k], Q[:, k]) > (delta - mu(k, k - 1) ** 2) * (np.dot(Q[:, k - 1], Q[:, k - 1])):
            k = k + 1
        else:
            B_k = B[:, k].copy()
            B_k1 = B[:, k - 1].copy()
            B[:, k], B[:, k - 1] = B_k1, B_k
            change_k = change[:, k].copy()
            change_k1 = change[:, k - 1].copy()
            change[:, k], change[:, k - 1] = change_k1, change_k

            Q = GS(B)
            k = max(k - 1, 1)

    return B, change


def reduce_circular_coordinates(circ_coords, gram_matrix, thr=0.5):
    lattice_red_input = np.linalg.cholesky(gram_matrix)
    new_vectors, change_basis = LLL(lattice_red_input.T, thr=thr)
    change_basis = change_basis.T
    new_gram_matrix = new_vectors.T @ new_vectors
    new_circ_coords = (change_basis @ circ_coords) % 1
    return new_circ_coords, new_gram_matrix, change_basis


def get_coords_consistent(diagrams, X, cocycles, coeff, ph_classes=[0, 1], cthr=0.99, bConsistent=False, bTogether=False, corr_thr=0.5):
    n_landmarks = len(X)
    edges1 = []
    if bConsistent & ~bTogether & (len(ph_classes) > 1):
        bTogether = True
        print('bTogether = True')
    if bTogether:
        d = X.copy()
        cpick = np.max(ph_classes) + 1
        lives1 = np.diff(diagrams[1], axis=1)[:, 0]
        maxb = 0
        mind = np.inf
        for cc in np.argsort(lives1)[-cpick:]:
            maxb = max(maxb, diagrams[1][cc][0])
            mind = min(mind, diagrams[1][cc][1])
        eps = maxb + (mind - maxb) * cthr
        if eps < 0:
            return 0, 0
        if np.isinf(eps):
            eps = np.max(d[~np.isinf(d)])
        d[np.tril_indices(n_landmarks)] = np.inf
        edges1 = np.array(np.where(d <= eps)).T
        verts = np.array(np.unique(edges1))
    num_edges1 = len(edges1)
    num_circ = len(ph_classes)
    births1 = diagrams[1][:, 0]
    deaths1 = diagrams[1][:, 1]
    lives1 = deaths1 - births1
    iMax = np.argsort(lives1)
    Ys = []
    coords1 = np.zeros((num_circ, n_landmarks))
    for it, c in enumerate(ph_classes):
        cocycle = cocycles[iMax[-(c + 1)]].copy()
        zint = np.where(coeff - cocycle[:, 2] < cocycle[:, 2])
        cocycle[zint, 2] = cocycle[zint, 2] - coeff
        if not bTogether:
            d = X.copy()
            eps = births1[iMax[-(c + 1)]] + (deaths1[iMax[-(c + 1)]] - births1[iMax[-(c + 1)]]) * cthr
            if eps < 0:
                return 0, 0
            if np.isinf(eps):
                eps = np.max(d[~np.isinf(d)])
            d[np.tril_indices(n_landmarks)] = np.inf
            edges1 = np.array(np.where(d <= eps)).T
            num_edges1 = len(edges1)
            verts = np.array(np.unique(edges1))
        values = np.zeros(num_edges1)
        for i in cocycle:
            ii = np.where((edges1[:, 0] == i[0]) & (edges1[:, 1] == i[1]))[0]
            if len(ii) == 0:
                ii = np.where((edges1[:, 1] == i[0]) & (edges1[:, 0] == i[1]))[0]
                if len(ii) == 0:
                    continue
                values[ii[0]] = -i[2]
            else:
                values[ii[0]] = i[2]
        col = np.zeros(num_edges1 * 2, dtype=int)
        row = np.zeros(num_edges1 * 2, dtype=int)
        val = np.zeros(num_edges1 * 2, dtype=int)

        for i in range(num_edges1):
            j = i * 2
            col[j] = np.where(verts == edges1[i, 0])[0][0]
            col[j + 1] = np.where(verts == edges1[i, 1])[0][0]
            row[j:j + 2] = i
            val[j] = -1
            val[j + 1] = 1
        A = coo_matrix((val, (row, col)), shape=(num_edges1, len(verts)))
        coords1[it, verts] = lsqr(A, values)[0]
        Ys.append(values - A.dot(coords1[it, verts]))
        coords1[it, :] = coords1[it, :] % 1

    if bConsistent & bTogether:
        W = coo_matrix(
            (np.ones(num_edges1), (np.arange(num_edges1), np.arange(num_edges1))),
            shape=(num_edges1, num_edges1),
        ).tocsr()
        gram_matrix = np.zeros((len(Ys), len(Ys)))
        for i in range(len(Ys)):
            for j in range(len(Ys)):
                gram_matrix[i, j] = Ys[i].T @ W @ Ys[j]
        circ_coords_consistent, ngm_consistent, cb = reduce_circular_coordinates(coords1, gram_matrix, thr=corr_thr)
        return coords1, circ_coords_consistent, cb, gram_matrix
    else:
        return coords1


def get_phases(sspikes, coords_mod1, inds, inds_label):
    dspk = sspikes.copy() - np.mean(sspikes, 0)
    num_neurons = len(dspk[0, :])
    masscenters_1 = np.zeros((num_neurons, 2))
    for neurid in range(num_neurons):
        centcosall = np.zeros(2)
        centsinall = np.zeros(2)
        for i in inds:
            centcosall += np.mean(
                np.multiply(np.cos(coords_mod1[i:i + 1, :].T), dspk[inds_label[i], neurid]),
                axis=1,
            )
            centsinall += np.mean(
                np.multiply(np.sin(coords_mod1[i:i + 1, :].T), dspk[inds_label[i], neurid]),
                axis=1,
            )
        masscenters_1[neurid] = np.arctan2(centsinall, centcosall) % (2 * np.pi)
    return masscenters_1


@numba.njit(fastmath=True, parallel=False)
def simulate_spk_hex(cc, mcstemp, t=0.1, nums=4):
    _2_PI = 2 * np.pi
    _t_pi_sqrt_3_2 = -np.pi / t * 2 / np.sqrt(3)
    num_neurons = len(mcstemp)
    spk_sim = np.zeros((len(cc), num_neurons))
    nums_all = np.arange(-nums, nums + 1)
    num_numsall = nums * 2 + 1
    for i in range(num_neurons):
        cctmp = ((cc - mcstemp[i, :]) % (_2_PI)) / (_2_PI)
        k_all = [(k + cctmp[:, 0]) for k in nums_all]
        l_all = [(l + cctmp[:, 1]) for l in nums_all]
        for k in range(num_numsall):
            for l in range(num_numsall):
                spk_sim[:, i] += np.exp(_t_pi_sqrt_3_2 * (k_all[k] ** 2 + k_all[k] * l_all[l] + l_all[l] ** 2))
    return spk_sim


@numba.njit(fastmath=True, parallel=False)
def simulate_spk_sqr(cc, mcstemp, t=0.1, nums=4):
    num_neurons = len(mcstemp)
    spk_sim = np.zeros((len(cc), num_neurons))
    numsall = np.arange(-nums, nums + 1)
    for i in range(num_neurons):
        cctmp = ((cc - mcstemp[i, :]) % (2 * np.pi)) / (2 * np.pi)
        for k in numsall:
            for l in numsall:
                spk_sim[:, i] += np.exp(-np.pi / t * ((k + cctmp[:, 0]) ** 2 + (l + cctmp[:, 1]) ** 2))
    return spk_sim


def match_phases(coords1, sspikes, mc, times=[], numbins=10, lentmp=0, t=0.1, nums=1, sig=0, bPlot=False, bSqr=False):
    if len(times) == 0:
        times = np.arange(len(coords1))
    num_neurons = len(sspikes[0, :])
    coords = coords1[times, :]

    if lentmp == 0:
        lentmp = len(coords)
    coords_tmp = np.random.rand(lentmp, 2) * 2 * np.pi
    if bSqr:
        spk_sim = simulate_spk_sqr(coords_tmp, mc, t=t, nums=nums)
    else:
        spk_sim = simulate_spk_hex(coords_tmp, mc, t=t, nums=nums)
    pcorr = np.zeros(num_neurons)

    for i in range(num_neurons):
        mtot1 = binned_statistic_2d(coords1[times, 0], coords1[times, 1], sspikes[times, i], bins=numbins)[0]
        nans = np.isnan(mtot1)
        mtot1[nans] = np.mean(mtot1[~nans])

        mtot2 = binned_statistic_2d(coords_tmp[:, 0], coords_tmp[:, 1], spk_sim[:, i], bins=numbins)[0]
        nans = np.isnan(mtot2)
        mtot2[nans] = np.mean(mtot2[~nans])
        if sig > 0:
            mtot2 = gaussian_filter(mtot2, sigma=sig)
        pcorr[i] = pearsonr(mtot1.flatten(), mtot2.flatten())[0]
        if bPlot:
            if i < 10:
                fig, ax = plt.subplots(1, 2)
                ax[0].imshow(mtot1.T, origin='lower', extent=[0, 2 * np.pi, 0, 2 * np.pi])
                ax[1].imshow(mtot2.T, origin='lower', extent=[0, 2 * np.pi, 0, 2 * np.pi])
                ax[0].scatter(mc[i, 0], mc[i, 1], c='r', s=100, marker='X')
                ax[1].scatter(mc[i, 0], mc[i, 1], c='r', s=100, marker='X')
                print(pcorr[i])
                plt.show()
    return pcorr

def sample_denoising(data,  k = 10, num_sample = 500, omega = 1, metric = 'euclidean', bSmooth = False, bProd = True, bNorm = True):    
    n = data.shape[0]
    leftinds = np.arange(n)
    F_D = np.zeros(n)
    X = squareform(pdist(data, metric))
    knn_indices = np.argsort(X)[:, :k]
    knn_dists = X[np.arange(X.shape[0])[:, None], knn_indices].copy()
    if bSmooth:
        sigmas, rhos = smooth_knn_dist(knn_dists, k, local_connectivity=0)
    else:
        sigmas = np.ones(n)
        rhos = np.zeros(n)
    rows, cols, vals = compute_membership_strengths(knn_indices, knn_dists, sigmas, rhos)
    result = coo_matrix((vals, (rows, cols)), shape=(n, n)).toarray()
    if bNorm:
        result /= np.sum(result,1)[:, None]
    if bProd:
        X = result*result.T
    else:
        X = result + result.T - result*result.T
    F = np.sum(X,1)
    print(np.mean(F),np.median(F))
    Fs = np.zeros(num_sample)
    Fs[0] = np.max(F)
    i = np.argmax(F)
    inds_all = np.arange(n)
    inds_left = inds_all>-1
    inds_left[i] = False
    inds = [i]
    j = 0
    for j in np.arange(1,num_sample):
        F -= omega*X[i,:]
        Fmax = np.argmax(F[inds_left])
        Fs[j] = F[inds_left][Fmax]
        i = inds_all[inds_left][Fmax]
        
        inds_left[i] = False   
        inds.extend([i])
    return inds, Fs


def firing_rate(spikeTimes, res = 100000, dt_orig = 0.01,
                sigma = 30, min_time = None, max_time = None, bBoth = False, type = 'gauss',):
    """
    Compute firing rate matrix
    
    res = time resolution 1/res seconds
    dt_orig = bin size in seconds 
    sigma = smoothing width in bins
    
    """
    dt = int(dt_orig*res)
    if min_time<0:
        min_time = np.floor(spikeTimes[0][0])*res-dt
    if not max_time:
        max_time = np.ceil(spikeTimes[0][-1])*res+dt

    tt = np.arange(np.floor(min_time*res), np.ceil(max_time*res)+1, dt)/res
    if type == 'gauss':
        sigma *= dt
        thresh = int(sigma)*6
        sig2 = 1/(2*(sigma/res)**2)    
        ker = np.exp(-np.power(np.arange(thresh+1)/res, 2)*sig2)
    elif type == 'exp':
        thresh = int(dt/sigma)*3
        ker = np.power(1-sigma, np.arange(thresh+1)/(dt/2))
    num_thresh = int(thresh/dt)

    if bBoth:
        num2_thresh = int(2*num_thresh)
        kerwhere = np.arange(-num_thresh,num_thresh, dtype = int)*dt
    else:
        num2_thresh = num_thresh
        kerwhere = np.arange(0,num_thresh, dtype = int)*dt
        

    sspikes = np.zeros((1,len(spikeTimes)))
    sspikes = np.zeros((len(tt)+num2_thresh, len(spikeTimes)))    
    for n, spk in enumerate(spikeTimes):
        spk = spikeTimes[spk]
        spike_times = np.array(spk*res-min_time*res, dtype = int)
        spike_times = spike_times[(spike_times < (max_time-min_time)*res) & (spike_times > 0)]
        spikes_mod = dt-spike_times%dt
        spike_times= np.array(spike_times/dt, int)
        for m, j in enumerate(spike_times):
            sspikes[j:j+num2_thresh, n] += ker[np.abs(kerwhere+spikes_mod[m])]
    if bBoth:      
        sspikes = sspikes[num_thresh-1:-(num_thresh+1),:]
    else:      
        sspikes = sspikes[:-(num_thresh),:]
    if type == 'gauss':
        sspikes *= 1/np.sqrt(2*np.pi*(sigma/res)**2)
    return sspikes, tt


def spk_count(spikeTimes, res = 100000, dt_orig = 0.01, min_time = -1, max_time = None):
    """
    Compute spike count matrix
    
    res = time resolution 1/res seconds
    dt_orig = bin size in seconds 
    
    """
    dt = dt_orig*res
    if not min_time:
        min_time = np.floor(spikeTimes[0][0])*res-dt
    else:
        min_time*=res

    if not max_time:
        max_time = np.ceil(spikeTimes[0][-1])*res+dt
    else:
        max_time*=res
    tt = np.arange(np.floor(min_time), np.ceil(max_time)+1, dt)/res
    spikes = np.zeros((len(tt), len(spikeTimes)))    
    for n, spk in enumerate(spikeTimes):
        spk = spikeTimes[spk]
        spike_times = np.array(spk*res-min_time, dtype = int)
        spike_times = spike_times[(spike_times < (max_time-min_time)) & (spike_times > 0)]
        spikes_mod = dt-spike_times%dt
        spike_times= np.array(spike_times/dt, int)
        for m, j in enumerate(spike_times):
            spikes[j, n] += 1
    return spikes, tt


def get_cross_corr(sspikes, lencorr = 30, bNorm = False, bRand = False):
    """
    Compute cross correlation across 'lencorr' time bins between columns of 'sspikes' 
    Normalize if necessary    
    """
    lenspk,num_neurons = np.shape(sspikes)
    crosscorrs = np.zeros((num_neurons, num_neurons, lencorr))
    for i in range(num_neurons):
        spk_tmp0 = np.concatenate((sspikes[:,i].copy(), np.zeros(lencorr)))
        spk_tmp = np.array([np.roll(spk_tmp0, t1)[:lenspk] for t1 in range(lencorr)])
        crosscorrs[i,:,:] = np.dot(spk_tmp, sspikes).T   
    if bRand:
        crosscorrs_rand = np.zeros((num_neurons, num_neurons, lencorr))
        for i in range(num_neurons):
            np.random.seed(i)
            randcorr = np.arange(lenspk)
            np.random.shuffle(randcorr)
            randcorr = randcorr[:lencorr]
            spk_tmp0 = np.concatenate((sspikes[:,i].copy(), np.zeros(lencorr)))
            spk_tmp = np.array([np.roll(spk_tmp0, t1)[:lenspk] for t1 in randcorr])
            crosscorrs_rand[i,:,:] = np.dot(spk_tmp, sspikes).T   
        return crosscorrs, crosscorrs_rand
    if bNorm:
        norm_spk = np.ones((num_neurons))
        for i in range(num_neurons):
            norm_spk[i] = np.sum(np.square(sspikes[:,i]))
        for i in range(num_neurons):
            crosscorrs[i,:,:] /= (norm_spk[i]*norm_spk[:, np.newaxis])
    return crosscorrs