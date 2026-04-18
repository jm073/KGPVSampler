import numpy as np

#Generate random matrix with size m x n
def random_matrix(m, n):

    A = np.zeros((m,n))
    for i in range(m):
        for j in range(n):
            A[i, j] = np.random.randint(-10, 10)

    return A

#Basis of lattice {g*x = 0 mod q| x ∊ Z^k}
def T_g(q):

    k = int(np.ceil(np.log2(q)))
    T = np.zeros((k, k))

    if np.floor(k == np.log2(q)):
        for i in range(k):
            T[i, i] = 2
            if i != k - 1:
                T[i + 1, i] = -1
    else:
        for i in range(k - 1):
            T[i, i] = 2
            T[i + 1, i] = -1

        for i in range(k):
            T[i, k - 1] = int(((q >> i) & 1 > 0))

    return T

#Basic rejection sampling
def BRS(t, s, c, sigma_max):

    if not type(c) == int:
        c = c.item()

    h = -1 / (2 * (s ** 2))
    
    while True:
        x = np.random.randint(int(np.ceil(c - t*sigma_max)), int(np.floor(c + t*sigma_max)) + 1)
        r = np.random.rand()
        p = np.exp(h * ((x - c) ** 2))
        if r < p:
            break

    return x

def pmass(x, s, c):
    return np.exp((-np.linalg.norm(x - c) ** 2) / (2 * (s **2)))

def pmass_Z(s, c):
    max_num = int(20 * s)

    if not type(c) == int:
        c = c.item()

    total = pmass(int(c), s, c)

    for i in range(1, max_num):
        total += pmass(int(c) + i, s, c)
        total += pmass(int(c) - i, s, c)

    return total

def generate_vectors(k, l):
    if k == 1:
        v = []
        v.append(np.array([[0]]))
        for i in range(1, l):
            v.append([[i]])
            v.append([[-i]])

        return v

    v = []
    for v0 in generate_vectors(k - 1, l):
        v.append(np.hstack((v0, np.array([[0]]))))
        for i in range(1, l):
            v.append(np.hstack((v0, np.array([[i]]))))
            v.append(np.hstack((v0, np.array([[-i]]))))

    return v


def pmass_g_u(q, u, s, l):
    k = np.ceil(np.log2(q))
    g = (1 << np.arange(k, dtype=np.int64))

    total = 0
    v = generate_vectors(k, l)
    for v0 in v:
        if np.dot(v0, g) % q == u:
            total += pmass(v0, s, 0)

    return total

#gram-schmidt's orthogonalization
def gso(B):

    (m, n) = B.shape

    D = np.zeros((m, n))
    R = np.zeros((n, n))

    for j in range(n):

        R[j, j] = 1

        if j > 0:
            D[:, j] += B[:, j]
            for k in range(j):
                R[k, j] = np.dot(B[:, j], D[:, k]) / np.dot(D[:, k], D[:, k])
                D[:, j] -= R[k, j] * D[:, k]
        else:
            D[:, j] = B[:, j]

    return D, R

#KGPV sampler
def KGPV_sampler(B, B_GS, s, c):
    m, n = B.shape

    while True:
        v = np.zeros((m, 1)).T
        c1 = c
        delta = 1

        for i in range(n):
            i = n - i - 1

            c2 = np.dot(c1, B_GS[:, i]) / np.dot(B_GS[:, i], B_GS[:, i])
            s1 = s / np.linalg.norm(B_GS[:, i])
            z = BRS(20, s1, c2, s1)

            delta *= pmass_Z(s1, c2) / pmass_Z(s1, 0)

            c1 = c1 - z * B[:, i]
            v = v + z * B[:, i]

        r = np.random.random()
        if r <= delta:
            break

    return v

def main():

    n_sample = 20000

    #sample  from {[1, 2, 4] * x = 1 mod 3 | x ∊ Z^3} with variance 1.69
    #for each x ∊　{[1, 2, 4] * x = 1 mod 3 | x ∊ Z^3}, the probability of sampling x is exp(-x*x / 2 * s ** 2) / Σ(z ∊ {[1, 2, 4] * z = 1 mod 3 | z ∊ Z^3})exp(-z*z / 2 * s ** 2)

    target = np.array([[0, 2, 1]])

    q = 7
    Tg = T_g(q)
    Tg_GS, _ = gso(Tg)
    s = 1.3
    u = 1
    p = np.array([[1, 0, 0]])



    count = 0
    for i in range(n_sample):
        x = KGPV_sampler(Tg, Tg_GS, s, -p)
        y = x + p
        if np.array_equal(target, y):
            count += 1

    p = pmass(target, s, 0) / pmass_g_u(q, u, s, 10)
    print(f"Expected probability: {p}")
    print(f"Result: {count / n_sample}")

if __name__ == "__main__":
   main()
