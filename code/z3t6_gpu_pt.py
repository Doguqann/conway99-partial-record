import numpy as np, torch, time, os
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
print('device', dev)
N, M = 33, 3          # 33 orbits of size 3, sigma: (a,k)->(a,k+1); vertex index a*3+k
B = 1024 if dev == 'cuda' else 128
rng = np.random.default_rng(int(time.time()))

def init_chain():
    while True:
        tri = np.zeros(N, np.int8); tri[rng.choice(N, 6, replace=False)] = 1
        need = 14 - 2 * tri.astype(int)
        X = np.zeros((N, N, M), np.int8)
        stubs = np.repeat(np.arange(N), need)
        ok = True
        for _ in range(2000):
            rng.shuffle(stubs)
            X[:] = 0; ok = True
            for i in range(0, len(stubs), 2):
                a, b = stubs[i], stubs[i + 1]
                if a == b: ok = False; break
                free = [d for d in range(M) if X[a, b, d] == 0]
                if not free: ok = False; break
                d = rng.choice(free); X[a, b, d] = 1; X[b, a, (-d) % M] = 1
            if ok: break
        if ok: return X, tri

P = torch.zeros(M, M, M)
for d in range(M):
    for k in range(M): P[d, k, (k + d) % M] = 1
P = P.to(dev)
J3 = (torch.ones(M, M) - torch.eye(M)).to(dev)
eyeN = torch.eye(N, device=dev)

def build(X, T):
    A = torch.einsum('nabd,dkm->nakbm', X, P)
    A = A + torch.einsum('na,ab,km->nakbm', T, eyeN, J3)
    return A.reshape(X.shape[0], N * M, N * M)

offd = (1 - torch.eye(N * M, device=dev))
def score(X, T):
    A = build(X, T).half()
    C = torch.bmm(A, A).float(); A = A.float()
    ok = ((A > 0) & (C == 1)).float() + ((A == 0) & (C == 2)).float() * offd
    deg = A.sum(2)
    return (deg == 14).float().sum(1) + ok.sum((1, 2)) / 2

Xs, Ts = zip(*[init_chain() for _ in range(B)])
X = torch.tensor(np.array(Xs), dtype=torch.float32, device=dev)
T = torch.tensor(np.array(Ts), dtype=torch.float32, device=dev)
S = score(X, T)
assert (build(X, T).sum(2) == 14).all()
temps = torch.tensor(np.geomspace(0.3, 6.0, B), dtype=torch.float32, device=dev)
best = S.max().item(); bestX = X[S.argmax()].clone(); bestT = T[S.argmax()].clone()
ar = torch.arange(B, device=dev)
t0 = time.time(); it = 0
while time.time() - t0 < float(os.environ.get('RUN_SEC', '10800')):
    it += 1
    flat = X.reshape(B, -1)
    e = torch.multinomial(flat + 1e-9, 2)                 # two present edge-orbits
    a, b, d = e[:, 0] // (N * M), (e[:, 0] // M) % N, e[:, 0] % M
    c, f, g = e[:, 1] // (N * M), (e[:, 1] // M) % N, e[:, 1] % M
    h1 = torch.randint(0, M, (B,), device=dev); h2 = torch.randint(0, M, (B,), device=dev)
    valid = (a != b) & (c != f) & (a != c) & (b != f) & (a != f) & (b != c)
    valid &= (X[ar, a, c, h1] == 0) & (X[ar, b, f, h2] == 0)
    Y = X.clone()
    Y[ar, a, b, d] = 0; Y[ar, b, a, (-d) % M] = 0
    Y[ar, c, f, g] = 0; Y[ar, f, c, (-g) % M] = 0
    Y[ar, a, c, h1] = 1; Y[ar, c, a, (-h1) % M] = 1
    Y[ar, b, f, h2] = 1; Y[ar, f, b, (-h2) % M] = 1
    S2 = score(Y, T)
    acc = valid & ((S2 >= S) | (torch.rand(B, device=dev) < torch.exp((S2 - S) / temps)))
    X = torch.where(acc[:, None, None, None], Y, X); S = torch.where(acc, S2, S)
    if it % 200 == 0:   # replica exchange between neighbours
        i = torch.arange(it // 200 % 2, B - 1, 2, device=dev)
        p = torch.exp((S[i + 1] - S[i]) * (1 / temps[i] - 1 / temps[i + 1])).clamp(max=1)
        sw = torch.rand(len(i), device=dev) < p
        ii, jj = i[sw], i[sw] + 1
        X[torch.cat([ii, jj])] = X[torch.cat([jj, ii])].clone()
        T[torch.cat([ii, jj])] = T[torch.cat([jj, ii])].clone()
        S[torch.cat([ii, jj])] = S[torch.cat([jj, ii])].clone()
    m = S.max().item()
    if m > best:
        best = m; bestX = X[S.argmax()].clone(); bestT = T[S.argmax()].clone()
        A = build(bestX[None], bestT[None])[0].cpu().numpy().astype(np.int8)
        np.save(os.path.join(os.environ.get('OUT', '.'), f'colab_z3t6_{int(best)}.npy'), A)
    if it % 500 == 0:
        print(f'it={it} t={time.time()-t0:.0f}s best={best:.0f} ({best/49.5:.2f}%) mean={S.mean().item():.1f}', flush=True)
print('FINAL best', best)
