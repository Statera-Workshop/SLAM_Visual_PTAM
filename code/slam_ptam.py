"""
PTAM - parallel tracking and mapping (Klein and Murray, ISMAR 2007).

Before PTAM, camera and map were estimated in one filter. PTAM splits the work:
  TRACKING (every frame, fast): the map is taken as correct, only the 6 camera numbers are estimated.
     a. Predict the pose. b. Search the patches of some large-scale points in a wide radius, solve the pose.
     c. Search many points in a small radius, solve again. Robust weights (Tukey) remove wrong matches.
  MAPPING (only at keyframes, slow): new points are triangulated by a search along the epipolar line, then all keyframes and points are
     refined together by bundle adjustment. Keyframes are added when the camera has moved far enough.
Start: the user moves the camera sideways, two views give the essential matrix and the first points (scale is arbitrary).
Both parts run one after the other here, not in two threads.
"""
import cv2
import numpy as np
from slam_core import Room, bundle_adjust, camera, exp_so3, motion_only, orthonormal, project, reproj_jac, sweep, triangulate

HALF = 5


def fast_corners(im, n, mask=None):
    """FAST corners, spread over the image by taking the strongest one per cell."""
    k = sorted(cv2.FastFeatureDetector_create(8).detect((im * 255).astype(np.uint8), mask), key=lambda a: -a.response)
    cell, out = set(), []
    for a in k:
        c = (int(a.pt[0]) // 14, int(a.pt[1]) // 14)
        if c not in cell and 10 < a.pt[0] < im.shape[1] - 10 and 10 < a.pt[1] < im.shape[0] - 10:
            cell.add(c)
            out.append(a.pt)
        if len(out) == n:
            break
    return np.array(out).reshape(-1, 2)


def warp_patch(ref, u, A):
    """Patch around u in the reference image as it looks after the affine change A (current pixel -> reference pixel)."""
    M = np.c_[A, np.array(u) - A @ [HALF, HALF]].astype(np.float32)
    return cv2.warpAffine(ref, M, (2 * HALF + 1, 2 * HALF + 1), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


def find(im, tpl, u, r, limit=.8):
    """Search a patch in a square of radius r around u: normalised correlation, sub-pixel by a parabola."""
    x, y = int(round(u[0])), int(round(u[1]))
    x0, x1, y0, y1 = x - r - HALF, x + r + HALF + 1, y - r - HALF, y + r + HALF + 1
    if x0 < 0 or y0 < 0 or x1 > im.shape[1] or y1 > im.shape[0]:
        return None
    c = cv2.matchTemplate(im[y0:y1, x0:x1], tpl, cv2.TM_CCOEFF_NORMED)
    j, i = np.unravel_index(c.argmax(), c.shape)
    if c[j, i] < limit or i in (0, 2 * r) or j in (0, 2 * r):
        return None
    a, b = c[j, i - 1], c[j, i + 1]
    d, e = c[j - 1, i], c[j + 1, i]
    return np.array([x - r + i + .5 * (a - b) / min(a - 2 * c[j, i] + b, -1e-6), y - r + j + .5 * (d - e) / min(d - 2 * c[j, i] + e, -1e-6)])


class Map:
    """Points with their first keyframe, keyframes with images, list of measurements (keyframe, point, pixel)."""

    def __init__(s, K):
        s.K, s.X, s.src, s.pose, s.im, s.obs = K, np.zeros((0, 3)), [], [], [], []
        s.n = np.zeros((0, 3))                               # viewing direction, used to describe the change of the patch
        s.miss, s.seen = np.zeros(0, int), np.zeros(0, int)

    def affine(s, i, R, p):
        """How a small step in the current image maps to the image where point i was first seen (surface assumed to face the first camera)."""
        k, u0 = s.src[i]
        R0, p0 = s.pose[k]
        c = R0.T @ (s.X[i] - p0)
        e = c[2] / s.K[0, 0]                                 # one pixel of the keyframe in metres on the surface
        P = s.X[i] + R0[:, :2].T * e
        a = project(R, p, np.r_[s.X[i][None], P], s.K)[0]
        B = (a[1:] - a[0]).T
        return u0, np.linalg.inv(B) if abs(np.linalg.det(B)) > .1 else np.eye(2)

    def measure(s, im, R, p, ids, r):
        u, z = project(R, p, s.X[ids], s.K)
        w = np.array([im.shape[1], im.shape[0]])
        ok = (z > .05) & (u > 8).all(1) & (u < w - 8).all(1)
        out, px = [], []
        for i, a in zip(ids[ok], u[ok]):
            u0, A = s.affine(i, R, p)
            s.seen[i] += 1
            m = find(im, warp_patch(s.im[s.src[i][0]], u0, A), a, r)
            if m is not None:
                out.append(i)
                px.append(m)
            else:
                s.miss[i] += 1
        return np.array(out, int), np.array(px).reshape(-1, 2)

    def add_points(s, X, k, u):
        n = len(s.X)
        s.X = np.r_[s.X, X]
        s.src += [(k, a) for a in u]
        s.miss, s.seen = np.r_[s.miss, np.zeros(len(X), int)], np.r_[s.seen, np.zeros(len(X), int)]
        return np.arange(n, n + len(X))

    def adjust(s, window=None, it=8):
        """Bundle adjustment of all keyframes (or of the newest ones; older ones that see the same points stay fixed)."""
        n = len(s.pose)
        free = set(range(max(2, n - window) if window else 2, n)) | ({1} if n == 2 else set())
        pts = {i for k, i, _ in s.obs if k in free or not window}
        o = [(k, i, u) for k, i, u in s.obs if i in pts]
        ks, ps = sorted({a[0] for a in o}), sorted(pts)
        ki, pi = {k: a for a, k in enumerate(ks)}, {i: a for a, i in enumerate(ps)}
        cam, pt, z = np.array([ki[a[0]] for a in o]), np.array([pi[a[1]] for a in o]), np.array([a[2] for a in o])
        P, X, e = bundle_adjust([s.pose[k] for k in ks], s.X[ps], cam, pt, z, s.K, fixed=[ki[k] for k in ks if k not in free], it=it, d=1.5)
        for k in ks:
            s.pose[k] = P[ki[k]]
        s.X[ps] = X
        bad = {id(a) for a, q in zip(o, e) if q > 4}
        s.obs = [a for a in s.obs if id(a) not in bad]


def start(ims, K, rng):
    """Two-view start: corners are followed through the first frames, the essential matrix gives the motion."""
    u0 = fast_corners(ims[0], 260)
    a, idx = u0.astype(np.float32).reshape(-1, 1, 2), np.arange(len(u0))
    g = [(i * 255).astype(np.uint8) for i in ims]
    for k in range(1, len(ims)):
        b, st, _ = cv2.calcOpticalFlowPyrLK(g[k - 1], g[k], a, None, winSize=(15, 15), maxLevel=3)
        c, st2, _ = cv2.calcOpticalFlowPyrLK(g[k], g[k - 1], b, None, winSize=(15, 15), maxLevel=3)
        ok = (st[:, 0] > 0) & (st2[:, 0] > 0) & (np.linalg.norm(a - c, axis=2)[:, 0] < .5)
        a, idx = b[ok], idx[ok]
        if np.median(np.linalg.norm(a[:, 0] - u0[idx], axis=1)) > 22:
            break
    z0, z1 = u0[idx], a[:, 0].astype(float)
    cv2.setRNGSeed(1)
    E, m = cv2.findEssentialMat(z0, z1, K, cv2.RANSAC, .999, .7)
    _, R, t, _ = cv2.recoverPose(E, z0, z1, K, mask=m.copy())
    k_ = m[:, 0] > 0
    pose = (R.T, -R.T @ t[:, 0])
    X, ang = triangulate(np.eye(3), np.zeros(3), *pose, z0[k_], z1[k_], K)
    good = (X[:, 2] > .1) & (ang > .5)
    return k, pose, X[good], z0[k_][good], z1[k_][good]


def epipolar_points(m, a, b, n=70):
    """Mapping: new corners of keyframe b are searched along their epipolar line in keyframe a."""
    (Ra, pa), (Rb, pb), K = m.pose[a], m.pose[b], m.K
    im = m.im[b]
    mask = np.full(im.shape, 255, np.uint8)
    u, z = project(Rb, pb, m.X, K)
    for q in u[(z > 0) & (abs(u) < 2000).all(1)]:
        cv2.circle(mask, (int(q[0]), int(q[1])), 9, 0, -1)
    c = fast_corners(im, n, mask)
    d = z[(z > .05) & (u > 0).all(1) & (u < [im.shape[1], im.shape[0]]).all(1)]
    lo, hi = np.percentile(d, 5) * .6, np.percentile(d, 95) * 1.6
    X, ub, ua = [], [], []
    for q in c:
        ray = Rb @ np.array([(q[0] - K[0, 2]) / K[0, 0], (q[1] - K[1, 2]) / K[1, 1], 1.])
        Y = pb + ray * (1 / np.linspace(1 / hi, 1 / lo, 90))[:, None]
        v, zz = project(Ra, pa, Y, K)
        ok = (zz > .05) & (v > 9).all(1) & (v < [im.shape[1] - 9, im.shape[0] - 9]).all(1)
        if ok.sum() < 5:
            continue
        cc = cv2.matchTemplate(m.im[a], cv2.getRectSubPix(im, (2 * HALF + 1, 2 * HALF + 1), (float(q[0]), float(q[1]))), cv2.TM_CCOEFF_NORMED)
        xy = np.round(v[ok]).astype(int) - HALF
        s = cc[xy[:, 1], xy[:, 0]]
        j = s.argmax()
        far = np.linalg.norm(v[ok] - v[ok][j], axis=1) > 5
        if s[j] < .85 or (far.any() and s[far].max() > s[j] - .08):            # unique match required
            continue
        w = find(m.im[a], cv2.getRectSubPix(im, (2 * HALF + 1, 2 * HALF + 1), (float(q[0]), float(q[1]))), v[ok][j], 3)
        if w is not None:
            X.append(Y[ok][j])
            ub.append(q)
            ua.append(w)
    if not X:
        return
    T, ang = triangulate(Rb, pb, Ra, pa, np.array(ub), np.array(ua), K)
    e = np.linalg.norm(project(Ra, pa, T, K)[0] - ua, axis=1) + np.linalg.norm(project(Rb, pb, T, K)[0] - ub, axis=1)
    good = (ang > .8) & (e < 2.5) & (((T - pb) @ Rb)[:, 2] > .05)
    ids = m.add_points(T[good], b, np.array(ub)[good])
    m.obs += [(b, i, z_) for i, z_ in zip(ids, np.array(ub)[good])] + [(a, i, z_) for i, z_ in zip(ids, np.array(ua)[good])]


def run(seed):
    rng = np.random.RandomState(seed)
    room, (K, wh), gt = Room(seed), camera(), sweep(200)
    ims = [room.render(R, p, K, wh, .01, rng)[0] for R, p in gt]
    k1, pose, X, z0, z1 = start(ims[:40], K, rng)
    m = Map(K)
    m.pose, m.im = [(np.eye(3), np.zeros(3)), pose], [ims[0], ims[k1]]
    ids = m.add_points(X, 0, z0)
    m.obs = [(0, i, u) for i, u in zip(ids, z0)] + [(1, i, u) for i, u in zip(ids, z1)]
    m.adjust()
    epipolar_points(m, 0, 1)
    m.adjust()
    R, p = np.eye(3), np.zeros(3)
    vR, vp = np.eye(3), np.zeros(3)
    est, lost, lastkey = [], 0, 0
    for k, im in enumerate(ims):
        R0, p0 = R, p
        R, p = orthonormal(R @ vR), p + R @ vp                                 # a. prediction with constant velocity
        alive = np.where(~((m.seen > 8) & (m.miss > .6 * m.seen)))[0]
        some = rng.permutation(alive)[:60]
        for ids, r in ((some, 14), (rng.permutation(alive)[:350], 4)):          # b. few points, wide search   c. many points, narrow search
            i, u = m.measure(im, R, p, ids, r)
            if len(i) >= 8:
                R, p, e = motion_only(R, p, m.X[i], u, K, d=1.)
        ok = len(i) >= 20 and (e < 3).mean() > .5
        lost += not ok
        vR, vp = R0.T @ R, R0.T @ (p - p0)
        if not ok:
            vR, vp = np.eye(3), np.zeros(3)
        est.append(p.copy())
        near = min(np.linalg.norm(p - q[1]) for q in m.pose)
        depth = np.median(((m.X[i] - p) @ R)[:, 2]) if len(i) else 1
        if ok and k > k1 and k - lastkey > 6 and near > .07 * depth:            # new keyframe
            lastkey = k
            m.pose.append((R, p))
            m.im.append(im)
            b = len(m.pose) - 1
            m.obs += [(b, a, q) for a, q, w in zip(i, u, e) if w < 3]
            a = min(range(b), key=lambda c: abs(np.linalg.norm(m.pose[c][1] - p) - .1 * depth))
            epipolar_points(m, a, b)
            m.adjust(window=5)
            if b % 4 == 0:
                m.adjust(it=4)
            R, p = m.pose[b]
    return est, [q for _, q in gt], dict(keyframes=len(m.pose), points=len(m.X), frames_with_few_matches=int(lost), start_frame=k1)
