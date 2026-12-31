"""
Common tools of the PAI-SG Phase 11 SLAM study files (numpy + OpenCV only).

Conventions used in every file
  * A pose is a pair (R, p): R rotates camera (or body) coordinates into the world, p is the camera position in the world.
        X_world = R @ X_cam + p          X_cam = R.T @ (X_world - p)
  * Small rotations are applied on the RIGHT: R <- R @ exp(phi). Positions are updated by addition: p <- p + dp.
  * Camera axes: x right, y down, z forward. World axis z points up.

Contents
  1. rotations                 hat, exp_so3, log_so3, jac_right
  2. evaluation                align (Umeyama), ate
  3. textured room             Room.render -> grey image and depth, Room.ranges -> LiDAR ranges
  4. trajectories              look_at, orbit, sweep
  5. projection and residuals  project, reproj_jac
  6. optimisation              motion_only (one camera), bundle_adjust (cameras + points, Schur complement)
  7. direct methods            epipolar_search (inverse depth of many pixels at once)
"""
import numpy as np
import cv2


# ------------------------------------------------------------------ 1. rotations
def hat(v):
    """3-vector -> skew-symmetric matrix, hat(a) @ b = a x b."""
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0.]])


def exp_so3(w):
    """Rodrigues formula: rotation vector -> rotation matrix."""
    a = np.linalg.norm(w)
    K = hat(w)
    if a < 1e-8:
        return np.eye(3) + K
    return np.eye(3) + np.sin(a) / a * K + (1 - np.cos(a)) / a ** 2 * K @ K


def log_so3(R):
    """Rotation matrix -> rotation vector."""
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    a = np.arccos(c)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if a < 1e-6:
        return w / 2
    if a > np.pi - 1e-4:                         # near 180 degrees: take the axis from the symmetric part
        i = np.argmax(np.diag(R))
        v = (R[:, i] + np.eye(3)[:, i]) / np.sqrt(2 * (1 + R[i, i]))
        return a * v
    return a / (2 * np.sin(a)) * w


def orthonormal(R):
    """Nearest true rotation. Products of many rotations slowly lose orthogonality; when a motion model feeds its own output back,
    this error grows quickly and the image alignment then settles at a wrong pose."""
    U, _, Vt = np.linalg.svd(R)
    return U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt


def jac_right(w):
    """Right Jacobian of SO(3): exp(w + dw) ~ exp(w) exp(jac_right(w) dw)."""
    a = np.linalg.norm(w)
    K = hat(w)
    if a < 1e-6:
        return np.eye(3) - K / 2
    return np.eye(3) - (1 - np.cos(a)) / a ** 2 * K + (a - np.sin(a)) / a ** 3 * K @ K


# ------------------------------------------------------------------ 2. evaluation
def align(est, gt, scale=False):
    """Umeyama: best rotation, translation (and scale) that maps estimated positions onto the true ones."""
    est, gt = np.asarray(est, float), np.asarray(gt, float)
    me, mg = est.mean(0), gt.mean(0)
    A, B = est - me, gt - mg
    U, S, Vt = np.linalg.svd(B.T @ A)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = (S * np.diag(D)).sum() / max((A ** 2).sum(), 1e-12) if scale else 1.
    return s * (est - me) @ R.T + mg


def ate(est, gt, scale=False):
    """Absolute trajectory error: RMS distance after alignment."""
    d = align(est, gt, scale) - np.asarray(gt)
    return float(np.sqrt((d ** 2).sum(1).mean()))


def spread(gt):
    """RMS distance of the true positions from their mean = the ATE of an estimator that never moves."""
    g = np.asarray(gt)
    return float(np.sqrt(((g - g.mean(0)) ** 2).sum(1).mean()))


# ------------------------------------------------------------------ 3. textured room
class Room:
    """An axis-aligned room with a few boxes. Every face has its own random texture. Rays are intersected analytically."""
    PX = 60                                      # texture pixels per metre

    def __init__(s, seed=0, size=(9., 9., 3.2), boxes=6):
        r = np.random.RandomState(seed)
        s.lo, s.hi = np.array([-size[0] / 2, -size[1] / 2, 0.]), np.array([size[0] / 2, size[1] / 2, size[2]])
        s.b = []
        for k in range(boxes):                   # boxes stand near the walls, the middle stays free
            a = 2 * np.pi * (k + r.rand() * .5) / boxes
            c = np.array([np.cos(a), np.sin(a)]) * r.uniform(3.1, 3.6)
            h = r.uniform(.25, .5, 2)
            z = r.uniform(.6, 2.)
            s.b.append((np.array([*(c - h), 0.]), np.array([*(c + h), z])))
        s.tex = [s._texture(r) for _ in range(6 * (1 + boxes))]

    @staticmethod
    def _texture(r, n=560):
        t = np.zeros((n, n), np.float32)
        for cells, w in ((8, .9), (24, .8), (70, .9), (190, .45)):
            t += w * cv2.resize(r.rand(cells, cells).astype(np.float32), (n, n), interpolation=cv2.INTER_NEAREST if cells in (24, 70) else cv2.INTER_LINEAR)
        t = cv2.GaussianBlur(t, (0, 0), 1.)
        return (t - t.min()) / (t.max() - t.min()) * .85 + .08

    def _hit(s, o, d):
        """Origins o (N,3), directions d (N,3) -> distance along d, face index, hit point."""
        d = np.where(abs(d) < 1e-9, 1e-9, d)
        t = np.where(d > 0, s.hi - o, s.lo - o) / d
        ax = t.argmin(1)
        z = t[np.arange(len(t)), ax]
        face = ax * 2 + (d[np.arange(len(t)), ax] > 0)
        for k, (lo, hi) in enumerate(s.b):
            a, b = (lo - o) / d, (hi - o) / d
            near, far = np.minimum(a, b), np.maximum(a, b)
            ta = near.max(1)
            m = (ta < far.min(1)) & (ta > 1e-3) & (ta < z)
            z = np.where(m, ta, z)
            q = near.argmax(1)
            face = np.where(m, 6 * (k + 1) + q * 2 + (d[np.arange(len(t)), q] > 0), face)
        return z, face, o + d * z[:, None]

    def render(s, R, p, K, wh, noise=0., rng=None):
        """Grey image in 0..1 and depth along the optical axis."""
        w, h = wh
        u, v = np.meshgrid(np.arange(w), np.arange(h))
        c = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, float)], -1).reshape(-1, 3)
        z, f, X = s._hit(np.broadcast_to(p, c.shape), c @ R.T)
        im = np.zeros(w * h, np.float32)
        for k in np.unique(f):
            m = f == k
            ax = (k % 6) // 2
            q = X[m][:, [i for i in range(3) if i != ax]] * s.PX
            n = s.tex[k].shape[0]
            im[m] = np.nan_to_num(bilinear(s.tex[k], q[:, 0] % (n - 1), q[:, 1] % (n - 1)), nan=.5)
        im = im.reshape(h, w)
        if noise:
            im = np.clip(im + rng.normal(0, noise, im.shape).astype(np.float32), 0, 1)
        return im, z.reshape(h, w)

    def ranges(s, o, d):
        return s._hit(o, d)[0]


# ------------------------------------------------------------------ 4. trajectories
def look_at(p, target, up=(0, 0, 1.)):
    """Rotation of a camera at p that looks at target."""
    z = np.asarray(target, float) - p
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z], 1)


def orbit(n, turns=1., r=1.3, h=1.4):
    """The camera walks on a circle and looks outwards."""
    out = []
    for a in np.linspace(0, 2 * np.pi * turns, n):
        p = np.array([r * np.cos(a), r * np.sin(a), h + .12 * np.sin(3 * a)])
        q = np.array([4 * np.cos(a + .25), 4 * np.sin(a + .25), 1.3 + .3 * np.sin(2 * a)])
        out.append((look_at(p, q), p))
    return out


def sweep(n, amp=1.):
    """The camera faces one wall and moves sideways, up and down, forwards and back (good for monocular methods)."""
    out = []
    for a in np.linspace(0, 2 * np.pi, n):
        p = np.array([-.8 + .35 * amp * np.sin(1.5 * a), 1.1 * amp * np.sin(a), 1.4 + .35 * amp * np.sin(2 * a)])
        q = np.array([4.5, .5 * amp * np.sin(a), 1.4 + .15 * np.sin(2 * a)])
        out.append((look_at(p, q), p))
    return out


# ------------------------------------------------------------------ 5. projection and residuals
def camera(f=220., wh=(320, 240)):
    return np.array([[f, 0, wh[0] / 2 - .5], [0, f, wh[1] / 2 - .5], [0, 0, 1]]), wh


def with_disparity(u, z, bf):
    """Third image coordinate for stereo or RGB-D: disparity bf / z of a virtual right camera (ORB-SLAM2). It fixes the scale."""
    return np.c_[u, bf / np.maximum(z, 1e-3)]


def project(R, p, X, K):
    """World points (N,3) -> pixels (N,2) and depth (N,)."""
    c = (X - p) @ R
    z = np.where(abs(c[:, 2]) < 1e-6, 1e-6, c[:, 2])
    return np.stack([K[0, 0] * c[:, 0] / z + K[0, 2], K[1, 1] * c[:, 1] / z + K[1, 2]], 1), c[:, 2]


def reproj_jac(R, p, X, K, bf=0.):
    """d(pixel)/d(phi, dp) with shape (N,2,6) and d(pixel)/d(X) with shape (N,2,3); with bf > 0 a third row for the disparity."""
    c = (X - p) @ R
    x, y, z = c.T
    z = np.where(abs(z) < 1e-6, 1e-6, z)
    o = np.zeros_like(x)
    dpi = np.stack([np.stack([K[0, 0] / z, o, -K[0, 0] * x / z ** 2], 1), np.stack([o, K[1, 1] / z, -K[1, 1] * y / z ** 2], 1)], 1)
    if bf:
        dpi = np.concatenate([dpi, np.stack([o, o, -bf / z ** 2], 1)[:, None]], 1)
    skew = np.stack([np.stack([o, -c[:, 2], y], 1), np.stack([c[:, 2], o, -x], 1), np.stack([-y, x, o], 1)], 1)   # d(c)/d(phi) = hat(c)
    JX = dpi @ R.T
    return np.concatenate([dpi @ skew, -JX], 2), JX


def huber(e, d):
    """Weights of the Huber cost for residual norms e."""
    return np.where(e < d, 1., d / np.maximum(e, 1e-12))


# ------------------------------------------------------------------ 6. optimisation
def motion_only(R, p, X, z, K, it=10, d=2., w=None, bf=0.):
    """Pose of one camera from known 3D points X and their pixels z (Gauss-Newton with Huber weights). z has a third column if bf > 0."""
    w = np.ones(len(X)) if w is None else w

    def residual(R, p):
        u, dep = project(R, p, X, K)
        r = z - (with_disparity(u, dep, bf) if bf else u)
        return np.nan_to_num(r), dep                         # a missing depth (nan) gives no third residual
    for _ in range(it):
        r, dep = residual(R, p)
        e = np.linalg.norm(r, axis=1)
        W = w * huber(e, d) * (dep > .1)
        J, _ = reproj_jac(R, p, X, K, bf)
        if bf:
            J = J * np.isfinite(z)[..., None]
        H = np.einsum("nij,n,nik->jk", J, W, J) + 1e-6 * np.eye(6)
        dx = np.linalg.solve(H, np.einsum("nij,n,ni->j", J, W, r))
        R, p = R @ exp_so3(dx[:3]), p + dx[3:]
        if np.linalg.norm(dx) < 1e-7:
            break
    r, dep = residual(R, p)
    return R, p, np.linalg.norm(r, axis=1) + 1e3 * (dep < .1)


def bundle_adjust(poses, X, cam, pt, z, K, fixed=(0,), it=10, d=2., prior=None, lam=1e-4, bf=0.):
    """
    Bundle adjustment: observation n says that point pt[n] was seen by camera cam[n] at pixel z[n].
    Points are eliminated with the Schur complement, the small camera system is solved, the points follow by back-substitution.
    prior: optional function (poses) -> (H, b, cost) that adds terms between cameras (e.g. odometry or depth).
    """
    poses, X = [(R.copy(), p.copy()) for R, p in poses], X.copy()
    full = lambda u, dep: with_disparity(u, dep, bf) if bf else u
    nc, n = len(poses), len(X)
    free = np.array([c not in fixed for c in range(nc)])

    def cost(P_, X_):
        e = np.zeros(len(cam))
        for c in range(nc):
            m = cam == c
            if m.any():
                u, dep = project(*P_[c], X_[pt[m]], K)
                e[m] = np.linalg.norm(np.nan_to_num(z[m] - full(u, dep)), axis=1) + 50 * (dep < .05)
        rho = np.where(e < d, e ** 2 / 2, d * (e - d / 2)).sum()
        return rho + (prior(P_)[2] if prior else 0), e
    c0, e = cost(poses, X)
    for _ in range(it):
        Hcc, bc = np.zeros((6 * nc, 6 * nc)), np.zeros(6 * nc)
        Hpp, bp = np.zeros((n, 3, 3)), np.zeros((n, 3))
        Hcp = np.zeros((nc, n, 6, 3))
        W = huber(e, d) * (e < 40)
        for c in range(nc):
            m = np.where(cam == c)[0]
            if not len(m):
                continue
            r = np.nan_to_num(z[m] - full(*project(*poses[c], X[pt[m]], K)))
            Jc, Jp = reproj_jac(*poses[c], X[pt[m]], K, bf)
            if bf:                                           # observations without a depth have no third row
                has = np.isfinite(z[m])[..., None]
                Jc, Jp = Jc * has, Jp * has
            i = slice(6 * c, 6 * c + 6)
            Hcc[i, i] += np.einsum("nij,n,nik->jk", Jc, W[m], Jc)
            bc[i] += np.einsum("nij,n,ni->j", Jc, W[m], r)
            np.add.at(Hpp, pt[m], np.einsum("nij,n,nik->njk", Jp, W[m], Jp))
            np.add.at(bp, pt[m], np.einsum("nij,n,ni->nj", Jp, W[m], r))
            np.add.at(Hcp[c], pt[m], np.einsum("nij,n,nik->njk", Jc, W[m], Jp))
        if prior:
            H, b, _ = prior(poses)
            Hcc, bc = Hcc + H, bc + b
        ok = False
        for _ in range(6):                       # Levenberg-Marquardt: raise the damping until the cost falls
            Hi = np.linalg.inv(Hpp * (1 + lam * np.eye(3)) + 1e-6 * np.eye(3))
            A = Hcc + np.diag(np.diag(Hcc)) * lam + 1e-8 * np.eye(6 * nc)
            Y = np.einsum("cnij,njk->cnik", Hcp, Hi)
            S = A - np.einsum("anij,bnkj->aibk", Y, Hcp).reshape(6 * nc, 6 * nc)
            g = bc - np.einsum("cnij,nj->ci", Y, bp).reshape(-1)
            k = np.repeat(free, 6)
            dc = np.zeros(6 * nc)
            dc[k] = np.linalg.solve(S[np.ix_(k, k)], g[k])
            dX = np.einsum("nij,nj->ni", Hi, bp - np.einsum("cnij,ci->nj", Hcp, dc.reshape(nc, 6)))
            P2 = [(R @ exp_so3(dc[6 * c:6 * c + 3]), p + dc[6 * c + 3:6 * c + 6]) for c, (R, p) in enumerate(poses)]
            c1, e1 = cost(P2, X + dX)
            if c1 < c0:
                ok = True
                break
            lam = max(lam, 1e-6) * 10
        if not ok:
            break
        done = c0 - c1 < 1e-6 * c0
        poses, X, c0, e, lam = P2, X + dX, c1, e1, lam / 5
        if done:
            break
    return poses, X, e


def triangulate(Ra, pa, Rb, pb, za, zb, K):
    """Two-view triangulation of pixel pairs (closest point between the two rays, least squares)."""
    f = lambda R, z: np.stack([(z[:, 0] - K[0, 2]) / K[0, 0], (z[:, 1] - K[1, 2]) / K[1, 1], np.ones(len(z))], 1) @ R.T
    a, b = f(Ra, za), f(Rb, zb)
    a, b = a / np.linalg.norm(a, axis=1, keepdims=True), b / np.linalg.norm(b, axis=1, keepdims=True)
    A = 2 * np.eye(3) - a[:, :, None] * a[:, None] - b[:, :, None] * b[:, None]
    rhs = np.einsum("nij,j->ni", np.eye(3) - a[:, :, None] * a[:, None], pa) + np.einsum("nij,j->ni", np.eye(3) - b[:, :, None] * b[:, None], pb)
    return np.linalg.solve(A + 1e-9 * np.eye(3), rhs[..., None])[..., 0], np.degrees(np.arccos(np.clip((a * b).sum(1), -1, 1)))


def bilinear(im, u, v):
    """Image values at sub-pixel positions of any shape; outside the image -> nan. (cv2.remap needs rows shorter than 32767.)"""
    n = u.size
    pad = lambda a: np.r_[a.ravel(), np.full(-n % 1024, -9.)].astype(np.float32).reshape(-1, 1024)
    o = cv2.remap(im.astype(np.float32), pad(u), pad(v), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=float("nan"))
    return o.ravel()[:n].reshape(u.shape)


def pyramid(im, levels):
    o = [im.astype(np.float32)]
    for _ in range(levels - 1):
        a = o[-1]
        o.append((a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2]) / 4)
    return o


def level_K(K, l):
    """Intrinsics of pyramid level l (pixel centres at integer coordinates)."""
    s = 2. ** l
    return np.array([[K[0, 0] / s, 0, (K[0, 2] + .5) / s - .5], [0, K[1, 1] / s, (K[1, 2] + .5) / s - .5], [0, 0, 1]])


def levenberg(f, x, S, it=30, huber_d=2.):
    """
    Levenberg-Marquardt for f(x) = residual vector with a known sparsity pattern S (residual x unknown).
    Unknowns that never share a residual are disturbed together, so the numerical Jacobian needs only a few calls of f.
    The normal equations are solved exactly: long drift modes of a trajectory converge badly with approximate solvers.
    """
    S = np.asarray(S, bool)
    group, used = np.full(S.shape[1], -1), []
    for j in np.argsort(-S.sum(0)):                          # greedy colouring of the columns
        for g, u in enumerate(used):
            if not (u & S[:, j]).any():
                break
        else:
            g = len(used)
            used.append(np.zeros(len(S), bool))
        used[g] |= S[:, j]
        group[j] = g
    rho = lambda r: np.where(abs(r) < huber_d, r ** 2 / 2, huber_d * (abs(r) - huber_d / 2)).sum()
    r = f(x)
    c, lam, h = rho(r), 1e-4, 1e-6
    for _ in range(it):
        J = np.zeros(S.shape)
        for g in range(len(used)):
            k = np.where(group == g)[0]
            d = np.zeros(len(x))
            d[k] = h
            df = (f(x + d) - f(x - d)) / (2 * h)
            i, j = np.where(S[:, k])
            J[i, k[j]] = df[i]
        w = np.where(abs(r) < huber_d, 1., huber_d / np.maximum(abs(r), 1e-12))
        H, b = (J * w[:, None]).T @ J, -(J * w[:, None]).T @ r
        for _ in range(8):
            dx = np.linalg.solve(H + np.diag(np.diag(H) * lam + 1e-9), b)
            r1 = f(x + dx)
            c1 = rho(r1)
            if c1 < c:
                break
            lam *= 8
        else:
            break
        done = c - c1 < 1e-5 * c
        x, r, c, lam = x + dx, r1, c1, lam / 6
        if done:
            break
    return x


# ------------------------------------------------------------------ 7. epipolar search for direct methods
def epipolar_search(I0, u, pattern, I1, R, t, K, lo, hi, n=40):
    """
    For every pixel u of image I0 the inverse depth between lo and hi is found whose projection into I1 (X1 = R X0 + t) looks most similar.
    pattern: offsets (N,m,2) of the compared pixels around u. Returns inverse depth, mean squared difference, second best / best, pixels per unit of inverse depth.
    """
    f = lambda q: np.stack([(q[..., 0] - K[0, 2]) / K[0, 0], (q[..., 1] - K[1, 2]) / K[1, 1], np.ones(q.shape[:-1])], -1)
    q = u[:, None] + pattern
    ref = bilinear(I0, q[..., 0], q[..., 1])                      # N,m
    a = f(q) @ R.T                                                # N,m,3: direction, the point is a + rho t (scaled by rho)
    c = f(u) @ R.T
    s = np.linspace(0, 1, n)
    rho = lo[:, None] + (hi - lo)[:, None] * s                    # N,n
    y = a[:, None] + rho[..., None, None] * t                     # N,n,m,3
    z = np.where(y[..., 2] > 1e-3, y[..., 2], np.nan)
    v = bilinear(I1, np.nan_to_num(K[0, 0] * y[..., 0] / z + K[0, 2], nan=-9), np.nan_to_num(K[1, 1] * y[..., 1] / z + K[1, 2], nan=-9))
    e = np.nan_to_num(((v - ref[:, None]) ** 2).mean(-1), nan=9.)
    i = np.arange(len(u))
    b = e.argmin(1)
    m = np.clip(b, 1, n - 2)
    e0, e1, e2 = e[i, m - 1], e[i, m], e[i, m + 1]
    d = np.where((e0 < 5) & (e2 < 5) & (b == m), .5 * (e0 - e2) / np.maximum(e0 - 2 * e1 + e2, 1e-9), 0).clip(-1, 1)      # parabola
    best = lo + (hi - lo) * (b + d) / (n - 1)
    far = abs(np.arange(n)[None] - b[:, None]) > 3
    second = np.where(far, e, 9.).min(1) / np.maximum(e[i, b], 1e-6)
    h = 1e-3
    px = lambda r: (lambda w: np.stack([K[0, 0] * w[:, 0] / w[:, 2], K[1, 1] * w[:, 1] / w[:, 2]], 1))(c + r[:, None] * t)
    gain = np.linalg.norm(px(best + h) - px(best - h), axis=1) / (2 * h)
    return best, e[i, b], second, gain
