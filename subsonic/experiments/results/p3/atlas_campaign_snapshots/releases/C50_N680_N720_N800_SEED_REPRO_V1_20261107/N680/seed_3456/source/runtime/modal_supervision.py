"""Supervised complex (p,q) eigenmodes on FROZEN, ACCEPTED N720 TRAIN anchors only.

Designed for PRIMARY and JOINT; PREFIT is c_i-only. Does not query classical
solvers, add (M,eta) labels or touch TEST. Profiles are phase/gauge normalised
by their *classical* p(0), and q is always the physical dp/dy (not scaled Q).
"""
from __future__ import annotations
import numpy as np
import torch

class ModalReferenceBatch:
    def __init__(self, accepted_labels, anchor_ids, *, profiles_per_step=2,
                 y_per_profile=128, central_ymax=12.0):
        by = {a['anchor_id']: a for a in accepted_labels}
        assert len(anchor_ids) > 0 and len(set(anchor_ids)) == len(anchor_ids)
        assert all(aid in by for aid in anchor_ids)
        assert profiles_per_step >= 1 and y_per_profile >= 16
        self.profiles_per_step = int(profiles_per_step)
        self.y_per_profile = int(y_per_profile)
        self.central_ymax = float(central_ymax)
        self.profiles = []
        for aid in anchor_ids:
            label = by[aid]
            with np.load(label['npz_path'], allow_pickle=False) as z:
                assert str(z['anchor_id'].item()) == aid
                y = z['y'].astype(np.float64, copy=True)
                p = z['p'].astype(np.complex128, copy=True)
                q = z['q'].astype(np.complex128, copy=True)
            assert y.ndim == 1 and len(y) >= 100 and np.all(np.diff(y)>0)
            assert all(np.isfinite(v).all() for v in [y,p,q])
            # CLASSICAL p(0) fixes the shared complex scale and phase of p and q.
            p0 = np.interp(0., y, p.real) + 1j * np.interp(0., y, p.imag)
            if not np.isfinite(p0) or abs(p0) < 1e-10:
                raise ValueError(f'{aid}: p(0) cannot fix a modal gauge')
            p = p / p0
            q = q / p0
            central = np.flatnonzero(np.abs(y) <= self.central_ymax)
            if len(central) < 16:
                raise ValueError(f'{aid}: inadequate central reference grid')
            self.profiles.append({
                'id':aid, 'y':y, 'p':p, 'q':q, 'central':central,
                'mach':float(label['Mach']), 'alpha':float(label['alpha'])
            })

    def loss(self, field, family, device):
        # Sampling only the y positions contained in the precomputed classical
        # profiles. No new supervised (Mach,eta) points are created.
        chosen = torch.randperm(len(self.profiles))[:min(self.profiles_per_step,len(self.profiles))].tolist()
        losses_p, losses_q = [], []
        for idx in chosen:
            rec = self.profiles[idx]
            ncentral = self.y_per_profile // 2
            nwide = self.y_per_profile - ncentral
            sel_core = torch.randint(len(rec['central']), (ncentral,)).numpy()
            sel_full = torch.randint(len(rec['y']), (nwide,)).numpy()
            selection = np.concatenate([rec['central'][sel_core], sel_full])
            y = torch.as_tensor(rec['y'][selection].copy(),device=device,dtype=torch.float64).reshape(-1,1)
            a = torch.full_like(y, rec['alpha'])
            m = torch.full_like(y, rec['mach'])
            p_pred,q_raw = field(y,a,m)
            q_pred = a*q_raw if family == 'pQscaled' else q_raw
            p_ref = torch.as_tensor(rec['p'][selection].copy(),device=device,dtype=torch.complex128).reshape(-1,1)
            q_ref = torch.as_tensor(rec['q'][selection].copy(),device=device,dtype=torch.complex128).reshape(-1,1)
            # Relative complex losses; one shared classical gauge p(0)=1.
            den_p = p_ref.abs().square().mean().clamp_min(1e-10)
            den_q = q_ref.abs().square().mean().clamp_min(1e-10)
            losses_p.append(((p_pred - p_ref).abs().square().mean()) / den_p)
            losses_q.append(((q_pred - q_ref).abs().square().mean()) / den_q)
        lp = torch.stack(losses_p).mean()
        lq = torch.stack(losses_q).mean()
        return lp,lq
