"""Similarity definitions fixed in 00_preregistered_rules.md section 7."""
from common import *

class Sim:
    def __init__(self, seed):
        v = load(D4 / f'seed_{seed}/visible/common_visible.npz'); st = stats(seed)
        sc = np.array(st['input']); z = (v['values'] - sc[None, None, :, 0]) / sc[None, None, :, 1]
        m = v['observed_mask']; zz = np.where(m, z, 0.0)
        self.cs = np.concatenate([np.zeros((500, 1, 5)), np.cumsum(zz, axis=1)], axis=1)  # cs[:, t+1] = sum up to t
        self.cn = np.concatenate([np.zeros((500, 1, 5)), np.cumsum(m, axis=1)], axis=1)
        cfg = v['configuration']; self.env, self.cover, self.mat = cfg[:, 0], cfg[:, 1], cfg[:, 2]
        self.cover_sd = float(np.array(st['static'])[1, 1])
        lat = source(seed)['latent']; self.lat = (lat - sc[None, None, :, 0]) / sc[None, None, :, 1]
        self.cell = v['cell']; self.partition = v['partition']

    def window_means(self, ids, o):
        """window [o-59, o] mean of visible standardized values and counts, per channel."""
        s = self.cs[ids, o + 1] - self.cs[ids, o - 59]; n = self.cn[ids, o + 1] - self.cn[ids, o - 59]
        with np.errstate(invalid='ignore', divide='ignore'): return np.where(n > 0, s / np.maximum(n, 1), np.nan), n > 0

    def hist(self, i, ds, o):
        """S_hist for target i vs array of donors ds; NaN where no common visible channel in window."""
        mi, hi = self.window_means(np.array([i]), o); md, hd = self.window_means(np.asarray(ds), o)
        common = hi & hd
        d2 = np.where(common, (mi - md) ** 2, 0.0); nc = common.sum(1)
        with np.errstate(invalid='ignore', divide='ignore'): return np.where(nc > 0, -np.sqrt(d2.sum(1) / np.maximum(nc, 1)), np.nan)

    def cfg(self, i, ds):
        ds = np.asarray(ds)
        return -(np.abs(self.cover[i] - self.cover[ds]) / self.cover_sd + (self.env[i] != self.env[ds]) + (self.mat[i] != self.mat[ds]))

    def latent(self, i, ds, o):
        """Post-hoc only: -RMS standardized latent difference over 5 channels, months [o-59, o]."""
        a = self.lat[i, o - 59:o + 1]; b = self.lat[np.asarray(ds), o - 59:o + 1]
        return -np.sqrt(((b - a[None]) ** 2).mean(axis=(1, 2)))

def basket(ids):
    ids = np.asarray(ids).ravel(); return np.unique(ids[ids >= 0])
