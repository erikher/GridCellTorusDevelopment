from utils import * 

################################################################ Load Data ##########################################################
folder = sys.argv[1]
folder =  'Data_pups/' + folder
bAdult = False
for day in ['P15','P16','P17','P18','P19','P20','P21','P22','P23','P24','P25', 'P26', 'P27']:
        if (folder.find(day)>-1):
            bAdult = True    

rat_name = folder.replace('Data_pups/', '').replace('/','_').lower()
inds_folder = 'Pups_final/' + rat_name
if inds_folder.find('taro')>-1:
    inds_folder = inds_folder.replace('p14_', 'p14')
    inds_folder = inds_folder.replace('p15_', 'p15')
    inds_folder = inds_folder.replace('p16_', 'p16')

f = np.load(inds_folder  + '_inds_1.npz', allow_pickle = True)
indskeep = f['indskeep']
ind1 = f['ind1']
f.close()
print(np.bincount(ind1))
rel_inds = np.flip(np.argsort(np.bincount(ind1)))
mod_inds_curr1 = np.unique(rel_inds)

if bAdult:
    (tt1, xx1, yy1, aa1, speed1, min_time1, max_time1, spikes1, depth1, shank1, meanRate1, burstScore151, tacorrs1, tacorrs_coarse1, 
        tacorrs_fine1, ks2Label1, ids1, indskeep01, indskeep001, indskeep11, sspikes_of11, Xcorr21, rs1, stds1, scores1) = load_data_pup(folder, bAdult)
    spikes = spikes1[0]
    sess_sleep = 0
    sess_awake = 1
    minspeed = np.inf
    for ss, s in enumerate(speed1):
        s = speed1[s]
        s[np.isnan(s)] = 0
        if np.mean(s) < minspeed:
            sess_sleep = ss
            minspeed = np.mean(s)
    if (sess_sleep > 0) | (len(speed1)==1):
        sess_awake = 0
    min_time = min_time1[sess_awake]
    max_time = max_time1[sess_awake]
    speed = speed1[sess_awake]
else:
    (tt, xx, yy, aa, speed, min_time, max_time, spikes, depth, shank, meanRate, burstScore15, tacorrs, tacorrs_coarse, 
    tacorrs_fine, ks2Label, ids, indskeep0, indskeep00, indskeep1, sspikes_of1, Xcorr2, rs, stds, scores) = load_data_pup(folder, bAdult)



############################################################### Set Parameters ###########################################################
folder_save = 'Dev_torus_final' 
metric = 'euclidean' # what metric to use for persistence
dim = 6
sig = 0.05
perc = 0.5
eps = 0.15
k0 = 0.05
n_points = 1600
n_points_all = [1600, 800]
n_points_max = np.max(n_points_all)
maxdim = 1
coeff = 47
if bAdult:
    sp = 0.025
    movetimes_speed = np.where((speed>sp))[0]
else:
    sp = 0.001
    movetimes_speed = np.where((speed<sp))[0]
numt = 120000
movetimes_speed_red = movetimes_speed[np.unique(np.round(np.linspace(0,len(movetimes_speed)-1,numt), 0).astype(int))]
params = {'epoch': 10000, 'lr': 0.1, 'p_norm': 6}
print(rat_name)
for si, ind_curr in enumerate(mod_inds_curr1):
    #################################### Compute firing rate of selected cluster ####################################
    mod_name = 'mod_' + str(ind_curr)
    mod_ind1s = indskeep[ind1==ind_curr]
    if (len(mod_ind1s)<30):
        continue
    spktimes_tmp = {}
    for ii, i in enumerate(mod_ind1s):
        spktimes_tmp[ii] = spikes[i]
    if sig > 1:
        sspikes1_bu, __ = firing_rate(spktimes_tmp, res = 100000, sigma = sig, dt_orig=0.01, min_time = min_time, max_time = max_time, bBoth = True, type = 'gauss')    
    else:
        spikes1_bu = spk_count(spktimes_tmp, res = 100000, dt_orig = 0.01, min_time = int(min_time), max_time = int(max_time))[0]
        if sig == 0:
            smoothed_time_series = SimpleExpSmoothing(np.sum(spikes1_bu,1)).fit(method="basinhopping")
            alpha = smoothed_time_series.params['smoothing_level']
        else:
            alpha = sig
        sspikes1_bu = np.zeros(np.shape(spikes1_bu))
        for i in range(len(spikes1_bu[0])):
            sspikes1_bu[:,i] = SimpleExpSmoothing(spikes1_bu[:,i]).fit(smoothing_level = alpha, optimized = False).fittedvalues
    sspikes1_bu = np.sqrt(sspikes1_bu)

    #################################### Downsample and dimension reduce ####################################
    spksum = np.mean(sspikes1_bu,1)
    movetimes0 = movetimes_speed_red[np.argsort(spksum[movetimes_speed_red])[-int(perc*len(movetimes_speed_red)):]]
    sspikes1 = sspikes1_bu[movetimes0,:]

    dim_red_spikes_move_scaled = preprocessing.scale(sspikes1,axis = 0)
    dim_red_spikes_move_scaled, e1, e2, var_exp = pca(dim_red_spikes_move_scaled, dim = dim)
    dim_red_spikes_move_scaled /= np.sqrt(e2[:dim])
    dim_red_spikes_move_scaled /= np.sqrt(np.sum(np.square(dim_red_spikes_move_scaled),1) )[:, None]
    dim_red_spikes_move_scaled = np.real(dim_red_spikes_move_scaled)
    print(dim_red_spikes_move_scaled.shape, sspikes1_bu.shape)
    startindex = np.argmax(np.sum(np.abs(dim_red_spikes_move_scaled),1))
    movetimes1 = radial_downsampling(dim_red_spikes_move_scaled, epsilon = eps, startindex = startindex)
    if (len(movetimes1)<n_points):
        n_points = len(movetimes1)
        print(mod_name, len(movetimes1))
#            continue
    k1 = int(k0*len(movetimes1))
    for n_points in n_points_all:
        if n_points == n_points_max:
            indstemp = sample_denoising1(dim_red_spikes_move_scaled[movetimes1,:],  k = k1, num_sample = n_points, omega = 1, 
                metric = metric, bSmooth = True, bProd = False, bNorm = False)[0]
        else:
            indstemp = indstemp[:n_points]
        #################################### Compute persistent homology ####################################
        X = squareform(pdist(dim_red_spikes_move_scaled[movetimes1[indstemp],:], metric))
        thresh = np.percentile(X[~np.isinf(X)], 40)
        if maxdim >1:
            hom_dims = list(range(maxdim+1))
            VR = VietorisRipsPersistence(
            homology_dimensions=hom_dims,
            metric='precomputed',
            coeff=47,
            max_edge_length= thresh,
            collapse_edges=False,  # True faster?
            n_jobs=None  # -1 faster?
            )
            diagrams = VR.fit_transform([X])
            dgms = from_giotto_to_ripser(diagrams[0])
        persistence = ripser(X, maxdim=1, coeff=47, do_cocycles= True, distance_matrix = True, thresh = thresh)    

        #################################### Compute Circular coordinates ####################################
        diagrams = persistence["dgms"] # the multiset describing the lives of the rips_real classes
        if maxdim == 1:
            dgms  = diagrams
        cocycles = persistence["cocycles"][1] # the cocycle representatives for the 1-dim classes
        num_cocycles = len(cocycles)
        births1 = diagrams[1][:, 0] #the time of birth for the 1-dim classes
        deaths1 = diagrams[1][:, 1] #the time of death for the 1-dim classes
        lives1 = deaths1-1 # the lifetime for the 1-dim classes
        iMax = np.argsort(lives1)


        try:
            __, coords_ds, cb, g1 = get_coords_consistent(diagrams, X, cocycles, coeff = 47, ph_classes = [0,1], bConsistent = True, corr_thr = 1)
        except:
            coords_ds = get_coords_consistent(diagrams, X, cocycles, coeff = 47, ph_classes = [0,1], bConsistent = False)
            cb = np.eye(2)
            g1 = np.eye(2)
        coords_ds = (cb@coords_ds)%1



        coords_ds = np.zeros((2, n_points))
        ccl = CircCoordLn(dim_red_spikes_move_scaled[movetimes1[indstemp]], prime=coeff)
        ccl.setup(0)
        orig_1 = ccl.cc_original()
        ccl.f_reset_L2()
        coords_ds[0,:] = np.mod(ccl.cc_Lp(**params, delta_thr=1e-7, max_count=500)[0], 1.0)
        ccl.setup(1)                               
        orig_2 = ccl.cc_original()
        ccl.f_reset_L2()
        coords_ds[1,:] = np.mod(ccl.cc_Lp(**params, delta_thr=1e-7, max_count=500)[0], 1.0)

        coords_ds = (cb@coords_ds)%1

        #################################### Compute toroidal statistics ####################################
        sspikes = sspikes1[movetimes1[indstemp]]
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
        ts = np.linspace(0.01, 0.5, 50)
        times = np.arange(len(coords_mod1))
        num_neurons = len(sspikes[0,:])
        coords = coords_mod1[times,:]
        coords_tmp = np.random.rand(len(coords),2)*2*np.pi
        nr = 1
        pcorrs_all = np.zeros((len(ts), nr, num_neurons))
        mtot1s = []
        for i in range(num_neurons):
            mtot1 = binned_statistic_2d(coords_mod1[times,0], coords_mod1[times,1], sspikes[times,i], bins = numbins)[0]
            nans = np.isnan(mtot1)
            mtot1[nans] = np.mean(mtot1[~nans])
            mtot1s.append(mtot1.flatten())

        for it, t in enumerate(ts):
            for r in range(nr):
                np.random.seed(r + it*len(ts))
                spk_sim = simulate_spk_hex(coords_tmp, phases_1, t = t, nums = nums)
                for i in range(num_neurons):
                    mtot2 = binned_statistic_2d(coords_tmp[:,0], coords_tmp[:,1], spk_sim[:,i], bins = numbins)[0]
                    nans = np.isnan(mtot2)
                    mtot2[nans] = np.mean(mtot2[~nans])
                    m1 = mtot1s[i] 
                    m1 -= m1.mean()
                    m2 = mtot2.flatten() 
                    m2 -= m2.mean()
                    pcorrs_all[it,r, i] = np.dot(m1,m2)/np.sqrt(np.dot(m1,m1)*np.dot(m2,m2))

        #################################### Compute toroidal statistics ####################################
        coords_mod2 = coords_ds.T.copy()*2*np.pi
        phases_hd1 = get_phases1d(sspikes, coords_mod2[:,0:1], np.arange(n_points), [[i] for i in np.arange(n_points)])  
        pcorr_hd1 = match_phases1d(coords_mod2, sspikes, phases_hd1, t = 0.05, numbins = 30)

        phases_hd2 = get_phases1d(sspikes, coords_mod2[:,1:2], np.arange(n_points), [[i] for i in np.arange(n_points)])  
        pcorr_hd2 = match_phases1d(coords_mod2, sspikes, phases_hd2, t = 0.05, numbins = 30)



        np.savez(folder_save + '/' + rat_name + '_' + mod_name + '_stats_coords_hd_' + str(n_points), pcorrs_all = pcorrs_all, 
            dgms = {'dgms': dgms}, movetimes0 = movetimes0, movetimes1 = movetimes1, indstemp =  indstemp, 
            coords_ds = coords_ds, gram_matrix = g1, rot90 = bRot, phases = phases_1, pcorr_hex = pcorr1, pcorr_sqr = pcorr2,
            phases_hd1 = phases_hd1, phases_hd2 = phases_hd2, pcorr_hd1 = pcorr_hd1, pcorr_hd2 = pcorr_hd2
            )                                


