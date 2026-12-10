#!/usr/bin/env python3
"""TOUGH-M1 外部验证：在同一批官方 pair 上给 A / B / C 打分。

设计（与 pocket_search 内部评测保持同一表示）：
  - 口袋 = `tough_poc/<T>.poc`（最佳 fpocket 口袋 5 Å 内蛋白原子，已由 tough_pockets.py 导出）
  - A 描述子 = `descriptor_eval.descriptor`（20 AA one-hot + 元素 + 距离直方图）
  - B 嵌入   = `runs_b_geo2/pointnet.pt`（PocketNet，35 维节点特征，与训练完全同构）
  - C 嵌入   = ESM2-33-650M 逐链嵌入，口袋残基 mean+max 池化（同 esm_pocket_v2.py）
  - 比较：A / B / C / AB / BC 的 pair AUC + 原子数比值基线

阶段（可分步跑，产物落盘可续）：
  feats : 解析 .poc → coords/feats/rid → 保存 tough_feats.npz
  b     : PocketNet 前向 → tough_emb_b.npz
  c     : ESM 逐链 → tough_emb_c.npz（需要 TOUGH 原始 _out.pdb）
  eval  : 读 pairs（官方负集），算 AUC

用法：
  python tough_abc.py --stage feats
  python tough_abc.py --stage b --gpu 5
  python tough_abc.py --stage c --gpu 5
  python tough_abc.py --stage eval
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

AA = 'ACDEFGHIKLMNPQRSTVWY'
AA_IDX = {a: i for i, a in enumerate(AA)}
ELEM = ['C', 'N', 'O', 'S', 'P', 'SE']
AA3 = {'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C', 'GLN': 'Q', 'GLU': 'E',
       'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F',
       'PRO': 'P', 'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V',
       'MSE': 'M', 'SEC': 'U', 'PYL': 'O'}
AA3FULL = {'A': 'ALA', 'R': 'ARG', 'N': 'ASN', 'D': 'ASP', 'C': 'CYS', 'Q': 'GLN', 'E': 'GLU',
           'G': 'GLY', 'H': 'HIS', 'I': 'ILE', 'L': 'LEU', 'K': 'LYS', 'M': 'MET', 'F': 'PHE',
           'P': 'PRO', 'S': 'SER', 'T': 'THR', 'W': 'TRP', 'Y': 'TYR', 'V': 'VAL'}
_CHG = {
    ('ASP', 'OD1'): -0.5, ('ASP', 'OD2'): -0.5, ('GLU', 'OE1'): -0.5, ('GLU', 'OE2'): -0.5,
    ('LYS', 'NZ'): 1.0, ('ARG', 'NH1'): 0.5, ('ARG', 'NH2'): 0.5, ('ARG', 'NE'): 0.5,
    ('HIS', 'ND1'): 0.25, ('HIS', 'NE2'): 0.25,
}


def geo_feats(P, rid, aa_idx, atom_names):
    from scipy.spatial import cKDTree
    n = len(P)
    out = np.zeros((n, 5), dtype=np.float32)
    if n < 5:
        return out
    c0 = P.mean(0)
    tree = cKDTree(P)
    nb = tree.query_ball_point(P, 10.0)
    u, inv = np.unique(rid, return_inverse=True)
    cnt = np.bincount(inv, minlength=len(u)).astype(np.float32)
    rc = np.stack([np.bincount(inv, weights=P[:, j], minlength=len(u)) / cnt for j in range(3)], 1)
    for i in range(n):
        Q = P[nb[i]]
        if len(Q) >= 4:
            Qc = Q - Q.mean(0)
            C = Qc.T @ Qc / len(Q)
            w, v = np.linalg.eigh(C)
            lam = np.maximum(w, 0)
            s = lam.sum() + 1e-9
            nrm = v[:, 0]
            d = P[i] - c0
            nd = np.linalg.norm(d) + 1e-9
            out[i, 0] = abs(float(nrm @ d) / nd)
            out[i, 1] = float(lam[0] / s)
            out[i, 2] = float(lam[0] / (lam[2] + 1e-9))
        out[i, 3] = _CHG.get((AA3FULL.get(AA[int(aa_idx[i])] if int(aa_idx[i]) < 20 else 'X', 'X'),
                              atom_names[i]), 0.0)
        out[i, 4] = float(np.linalg.norm(P[i] - rc[inv[i]]) / 6.0)
    return out


def parse_poc(path):
    """→ keys(chain|resnum), aa_idx, elem_idx, xyz, atom_names, resname3"""
    keys, aa, elem, xyz, anames, rn3 = [], [], [], [], [], []
    for ln in open(path):
        if not ln.startswith('ATOM'):
            continue
        rn = ln[17:20].strip()
        if rn not in AA3:
            continue
        atom = ln[12:16].strip()
        ch, rs = ln[21], ln[22:26].strip()
        try:
            p = (float(ln[30:38]), float(ln[38:46]), float(ln[46:54]))
        except ValueError:
            continue
        a1 = AA3[rn]
        aa.append(AA_IDX.get(a1, 20))
        e = atom[:2] if atom[:2] in ELEM else atom[:1]
        elem.append(ELEM.index(e) if e in ELEM else len(ELEM))
        anames.append(atom)
        rn3.append(rn)
        keys.append(f'{ch}|{rs}')
        xyz.append(p)
    return keys, np.array(aa), np.array(elem), np.array(xyz, dtype=np.float32), anames, rn3


def feats_from_atoms(keys, aa, elem, xyz, anames):
    rk = {k: i for i, k in enumerate(sorted(set(keys)))}
    rid = np.array([rk[k] for k in keys], dtype=np.int32)
    NF = 20 + (len(ELEM) + 1) + 3 + 5
    f = np.zeros((len(xyz), NF), dtype=np.float32)
    n = len(xyz)
    f[np.arange(n), aa] = 1
    f[np.arange(n), 20 + elem] = 1
    c0 = xyz.mean(0)
    d0 = np.linalg.norm(xyz - c0, axis=1)
    base = 20 + len(ELEM) + 1
    f[:, base] = (d0 / (d0.max() + 1e-6)).astype(np.float32)
    from scipy.spatial import cKDTree
    dens = np.array([len(x) - 1 for x in cKDTree(xyz).query_ball_point(xyz, 8.0)], dtype=np.float32)
    f[:, base + 1] = (dens / (dens.max() + 1e-6)).astype(np.float32)
    hyd = np.array([1.0 if (a < len(AA) and AA[int(a)] in set('AVILMFWPC')) else 0.0
                    for a in aa], dtype=np.float32)
    f[:, base + 2] = hyd
    f[:, base + 3:base + 8] = geo_feats(xyz, rid, aa, anames)
    return xyz, f, rid, len(rk), len(keys)


def build_one(name, mode='atom'):
    path = f'{HERE}/tough_poc/{name}.poc'
    if mode == 'atom':
        keys, aa, elem, xyz, anames, rn3 = parse_poc(path)
        if len(xyz) < 20:
            return name, None
        return name, feats_from_atoms(keys, aa, elem, xyz, anames)
    # residue-complete：取 .poc 里出现的残基，在完整 PDB 里拿这些残基的全部原子
    res = set()
    for ln in open(path):
        if ln.startswith('ATOM') and ln[17:20].strip() in AA3:
            res.add((ln[21], ln[22:26].strip()))
    pdb = f'{HERE}/tough/data/TOUGH-M1/TOUGH-M1_dataset/{name}/{name}_out/{name}_out.pdb'
    if not os.path.exists(pdb):
        return name, None
    keys, aa, elem, xyz, anames = [], [], [], [], []
    for ln in open(pdb):
        if not ln.startswith('ATOM'):
            continue
        rn = ln[17:20].strip()
        if rn not in AA3:
            continue
        if (ln[21], ln[22:26].strip()) not in res:
            continue
        atom = ln[12:16].strip()
        a1 = AA3[rn]
        aa.append(AA_IDX.get(a1, 20))
        e = atom[:2] if atom[:2] in ELEM else atom[:1]
        elem.append(ELEM.index(e) if e in ELEM else len(ELEM))
        anames.append(atom)
        keys.append(f'{ln[21]}|{ln[22:26].strip()}')
        try:
            xyz.append((float(ln[30:38]), float(ln[38:46]), float(ln[46:54])))
        except ValueError:
            continue
    xyz = np.array(xyz, dtype=np.float32)
    if len(xyz) < 20:
        return name, None
    aa = np.array(aa); elem = np.array(elem)
    return name, feats_from_atoms(keys, aa, elem, xyz, anames)


def stage_feats(a):
    names = sorted(f[:-4] for f in os.listdir(f'{HERE}/tough_poc') if f.endswith('.poc'))
    if a.limit:
        names = names[:a.limit]
    suf = '' if a.pocket_mode == 'atom' else '_res'
    out_coords, out_feats, out_rid, out_keys, out_nres = [], [], [], [], []
    from functools import partial
    from multiprocessing import Pool
    bad = 0
    fn = partial(build_one, mode=a.pocket_mode)
    with Pool(a.jobs) as pool:
        for i, (name, r) in enumerate(pool.imap_unordered(fn, names, chunksize=8), 1):
            if r is None:
                bad += 1
                continue
            coords, feats, rid, nres, natoms = r
            out_coords.append(coords); out_feats.append(feats); out_rid.append(rid)
            out_keys.append(name); out_nres.append(nres)
            if i % 1000 == 0:
                print(f'  {i}/{len(names)} ok={len(out_keys)} bad={bad}', flush=True)
    np.savez(f'{HERE}/tough_feats{suf}.npz', coords=np.array(out_coords, dtype=object),
             feats=np.array(out_feats, dtype=object), rid=np.array(out_rid, dtype=object),
             names=np.array(out_keys), nres=np.array(out_nres))
    print(f'feats{suf} done ok={len(out_keys)} bad={bad}')


def stage_b(a):
    os.environ['CUDA_VISIBLE_DEVICES'] = a.gpu
    suf = '' if a.pocket_mode == 'atom' else '_res'
    import torch
    from train_pointnet import PocketNet, collate
    z = np.load(f'{HERE}/tough_feats{suf}.npz', allow_pickle=True)
    coords_l, feats_l = list(z['coords']), list(z['feats'])
    names = list(z['names'])
    model = PocketNet(in_dim=feats_l[0].shape[1]).cuda()
    model.load_state_dict(torch.load(f'{HERE}/runs_b_geo2/pointnet.pt'))
    model.eval()
    embs = []
    with torch.no_grad():
        for s in range(0, len(coords_l), 256):
            idx = list(range(s, min(s + 256, len(coords_l))))
            x, m_ = collate([(coords_l[i], feats_l[i]) for i in idx])
            embs.append(model(x.cuda(), m_.cuda()).cpu().numpy())
    E = np.vstack(embs).astype(np.float32)
    E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-8)
    np.savez(f'{HERE}/tough_emb_b{suf}.npz', names=np.array(names), emb=E)
    print(f'B embeddings {E.shape}')


def read_chain_seqs(pdb):
    """→ {chain: (seq, {resnum: idx})}"""
    rows = defaultdict(list)
    for ln in open(pdb):
        if not ln.startswith('ATOM'):
            continue
        rn = ln[17:20].strip()
        if rn not in AA3:
            continue
        if ln[12:16].strip() != 'CA':
            continue
        ch, rs = ln[21], ln[22:26].strip()
        rows[ch].append((int(rs) if rs.lstrip('-').isdigit() else 0, AA3[rn]))
    out = {}
    for ch, items in rows.items():
        items.sort()
        seq = ''.join(x[1] for x in items)
        out[ch] = (seq, {num: i for i, (num, _) in enumerate(items)})
    return out


def stage_c(a):
    os.environ['CUDA_VISIBLE_DEVICES'] = a.gpu
    import torch
    import esm
    dev = torch.device('cuda')
    z = np.load(f'{HERE}/tough_feats.npz', allow_pickle=True)
    names = list(z['names'])
    if a.pairs and os.path.exists(a.pairs):
        need = set()
        for ln in open(a.pairs):
            f = ln.rstrip('\n').split('\t')
            need.add(os.path.basename(f[0])[:-4]); need.add(os.path.basename(f[1])[:-4])
        names = [n for n in names if n in need]
        print(f'C: 只算 pair 里的 {len(names)} 个口袋')
    root = f'{HERE}/tough/data/TOUGH-M1/TOUGH-M1_dataset'
    model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    model = model.to(dev).eval()
    bc = alphabet.get_batch_converter()
    vecs = {}
    miss = 0
    with torch.inference_mode():
        for i, name in enumerate(names):
            pdb = f'{root}/{name}/{name}_out/{name}_out.pdb'
            poc = f'{HERE}/tough_poc/{name}.poc'
            if not os.path.exists(pdb):
                miss += 1
                continue
            chseq = read_chain_seqs(pdb)
            # 口袋残基
            pres = defaultdict(set)
            for ln in open(poc):
                if ln.startswith('ATOM'):
                    pres[ln[21]].add(int(ln[22:26]) if ln[22:26].strip().lstrip('-').isdigit() else 0)
            ids = []
            for ch, seq in chseq.items():
                s = seq[0][:1022]
                idx_map = seq[1]
                if not s:
                    continue
                _, _, toks = bc([('x', s)])
                out = model(toks.to(dev), repr_layers=[33], return_contacts=False)
                E = out['representations'][33][0, 1:1 + len(s)].float().cpu().numpy()
                for num in pres.get(ch, []):
                    j = idx_map.get(num)
                    if j is not None and j < len(E):
                        ids.append(E[j])
            if not ids:
                miss += 1
                continue
            V = np.stack(ids)
            v = np.concatenate([V.mean(0), V.max(0)])
            vecs[name] = (v / max(np.linalg.norm(v), 1e-8)).astype(np.float32)
            if i % 500 == 0:
                print(f'  {i}/{len(names)} ok={len(vecs)} miss={miss}', flush=True)
    keys = sorted(vecs)
    np.savez(f'{HERE}/tough_emb_c.npz', names=np.array(keys), emb=np.vstack([vecs[k] for k in keys]))
    print(f'C embeddings ok={len(keys)} miss={miss}')


def l2n(V):
    return V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-8)


def auc(lab, sc):
    from scipy.stats import rankdata
    rk = rankdata(sc)
    npos = int(lab.sum()); nneg = len(lab) - npos
    return float((rk[lab == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def stage_eval(a):
    import descriptor_eval as DE
    suf = '' if a.pocket_mode == 'atom' else '_res'
    z = np.load(f'{HERE}/tough_feats{suf}.npz', allow_pickle=True)
    names = list(z['names'])
    coords_l, feats_l, rid_l = list(z['coords']), list(z['feats']), list(z['rid'])
    posn = {n: i for i, n in enumerate(names)}
    A = l2n(np.vstack([DE.descriptor(coords_l[i], feats_l[i], rid_l[i])
                       for i in range(len(names))]))
    Bz = np.load(f'{HERE}/tough_emb_b{suf}.npz', allow_pickle=True)
    Bn = list(Bz['names']); B = l2n(Bz['emb'])
    C = None
    try:
        Cz = np.load(f'{HERE}/tough_emb_c.npz', allow_pickle=True)
        Cn = list(Cz['names']); C = l2n(Cz['emb'])
    except FileNotFoundError:
        pass
    natoms = np.array([len(coords_l[i]) for i in range(len(names))], dtype=np.float32)

    comp = l2n(np.vstack([feats_l[i][:, :20].sum(0) for i in range(len(names))]).astype(np.float32))

    V = {'A': A, 'B': B, 'comp': comp}
    idx = {'A': posn, 'B': posn, 'comp': posn}
    if C is not None:
        V['C'] = C; idx['C'] = {n: i for i, n in enumerate(Cn)}
        V['AB'] = l2n(np.hstack([A, B])); idx['AB'] = posn
        Bc = B[[posn[n] for n in Cn]]
        Ac = A[[posn[n] for n in Cn]]
        V['BC'] = l2n(np.hstack([Bc, C]))
        V['AC'] = l2n(np.hstack([Ac, C]))
        idx['BC'] = {n: i for i, n in enumerate(Cn)}
        idx['AC'] = {n: i for i, n in enumerate(Cn)}

    lab, sc = [], defaultdict(list)
    for ln in open(a.pairs):
        f = ln.rstrip('\n').split('\t')
        q, t, y = os.path.basename(f[0])[:-4], os.path.basename(f[1])[:-4], int(f[4])
        lab.append(y)
        for k, M in V.items():
            i, j = idx[k].get(q), idx[k].get(t)
            if i is None or j is None:
                sc[k].append(np.nan); continue
            sc[k].append(float(M[i] @ M[j]))
        i, j = posn.get(q), posn.get(t)
        sc['natom'].append(float(min(natoms[i], natoms[j]) / max(natoms[i], natoms[j]))
                           if i is not None and j is not None else np.nan)
    lab = np.array(lab)
    print(f'pairs={len(lab)} pos={int(lab.sum())} neg={int((lab==0).sum())}')
    out = {}
    for k in ['natom', 'comp', 'A', 'B', 'C', 'AB', 'AC', 'BC']:
        if k not in sc:
            continue
        v = np.array(sc[k]); m = np.isfinite(v)
        auc_v = auc(lab[m], v[m])
        out[k] = auc_v
        print(f'  {k:6s} AUC={auc_v:.4f}  (n={int(m.sum())}, pos={int(lab[m].sum())})')
    json.dump(out, open(f'{HERE}/tough_abc_auc{suf}.json', 'w'), indent=1)
    np.savez(f'{HERE}/tough_scores{suf}.npz', lab=lab,
             **{k: np.array(sc[k], dtype=np.float32) for k in sc})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['feats', 'b', 'c', 'eval'])
    ap.add_argument('--jobs', type=int, default=24)
    ap.add_argument('--gpu', default='5')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--pocket-mode', default='atom', choices=['atom', 'residue'])
    ap.add_argument('--pairs', default=f'{HERE}/pps/tough_pairs_off.tsv')
    a = ap.parse_args()
    {'feats': stage_feats, 'b': stage_b, 'c': stage_c, 'eval': stage_eval}[a.stage](a)


if __name__ == '__main__':
    main()
