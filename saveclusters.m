function saveclusters()
    load('~/d1.mat');
    load('~/tol.mat');
    addpath('~/clustered-markov-master');  // From https://github.com/smpcole/clustered-markov
    [Tperms, perms, minindices, w] = svdAlg(d1, tol);
    m = minindices(end);
    clusters = origIndices(perms, m{1});
    c = length(clusters);
    save("~/cluster_inds", 'clusters');
end