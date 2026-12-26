import math
import os
import sys
import numpy as np
from scipy.linalg import eigh
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import LinearOperator, eigsh

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from verify_artigo1_theorems import build_cross_sparse_shift_h, V_three_regime


def exp1_rough_expander_injectivity():
    """
    ACAO #1: Verifica numericamente:
      (a) Injetividade exata (d1, p) -> d1*p e cota ||c_tilde||_2^2 <= (sum 1/d1) ||c||_2^2;
      (b) Decaimento da norma espectral do operador cruzado ponderado por crivo de aspereza
          w_n = (sum_{d1|n, d1<=D} mu(d1)) * (sum_{d2|n+2, d2<=D} mu(d2)) (ou indicador exato P^-(n(n+2)) > y)!
    """
    print("=" * 104)
    print("EXP 1 (ACAO #1): INJETIVIDADE (d1, p) -> d1*p E NORMA ESPECTRAL EM COLUNAS y-ASPERAS")
    print("=" * 104)
    for X in [40000, 150000, 400000]:
        u = 1.50
        z = int(round(X ** (1.0 / u)))
        p0 = int(math.sqrt(2.0 * X)) + 1
        N_tot = X + 2
        spf = np.arange(N_tot + 1, dtype=np.int32)
        for p in range(2, int(N_tot ** 0.5) + 1):
            if spf[p] == p:
                spf[p * p : N_tot + 1 : p] = np.minimum(spf[p * p : N_tot + 1 : p], p)
        primes = np.array([p for p in range(p0, z + 1) if spf[p] == p], dtype=np.int64)
        M = len(primes)

        # Checa injetividade exata para D = int(X^0.15) < sqrt(2X)
        D = int(round(X ** 0.15))
        d_vals = [d for d in range(1, D + 1) if d % 2 == 1]
        prods = set()
        collisions = 0
        for d in d_vals:
            for p in primes:
                val = int(d) * int(p)
                if val in prods:
                    collisions += 1
                prods.add(val)
        assert collisions == 0

        # Checa a norma espectral da matriz cruzada restrita as colunas y-asperas P^-(n(n+2)) > y
        # (usando y = 7 e y = 13: densidade c_y = prod_{3<=l<=y} (1 - 2/l) * (1/2) ou sobre todos n impares/pares)
        for y in [5, 11]:
            # Indicador exato de colunas y-asperas: nenhum primo impar <= y divide n(n+2)
            # Densidade esperada sobre n <= X: rho_y = prod_{3 <= ell <= y} (1 - 2/ell)
            rho_y = 1.0
            for ell in range(3, y + 1):
                if spf[ell] == ell:
                    rho_y *= (1.0 - 2.0 / ell)

            # Encontra todos n <= X com P^-(n(n+2), odd) > y e extrai o unico fator primo em (sqrt(2X), z] (se houver)
            # Como p > sqrt(2X), cada n <= X+2 tem NO MAXIMO 1 fator primo em [p0, z]!
            big_p = np.full(N_tot + 1, -1, dtype=np.int32)
            for idx, p in enumerate(primes):
                big_p[p : N_tot + 1 : p] = idx

            ns = np.arange(1, X + 1, dtype=np.int32)
            # Checa aspereza mod primos impares 3 <= ell <= y
            rough = np.ones(X, dtype=bool)
            for ell in range(3, y + 1):
                if spf[ell] == ell:
                    rough &= ((ns % ell) != 0) & (((ns + 2) % ell) != 0)

            ia = big_p[ns]
            ib = big_p[ns + 2]
            hit = rough & (ia >= 0) & (ib >= 0) & (ia != ib)
            r_h = ia[hit]
            c_h = ib[hit]
            r_sym = np.concatenate([r_h, c_h])
            c_sym = np.concatenate([c_h, r_h])
            C_y = coo_matrix((np.ones(len(r_sym), dtype=np.float64), (r_sym, c_sym)), shape=(M, M)).tocsr()
            C_y.sum_duplicates()

            # Matriz normalizada Delta_cruz^(y): (sqrt(pq)/(2X)) * (C_y[p,q] - rho_y * 2X/(pq))
            # (escala por 1/rho_y para comparar com o operador nao-restrito!)
            sq_p = np.sqrt(primes.astype(np.float64))
            inv_sq_p = 1.0 / sq_p
            coo = C_y.tocoo()
            S_y = coo_matrix((coo.data * sq_p[coo.row] * sq_p[coo.col] / (2.0 * X * rho_y),
                              (coo.row, coo.col)), shape=(M, M)).tocsr()
            # Rank-1 mean = inv_sq_p * inv_sq_p^T (com diagonal zerada)
            d_diag = inv_sq_p ** 2

            def mv(v):
                return S_y.dot(v) - float(np.dot(inv_sq_p, v)) * inv_sq_p + d_diag * v

            op = LinearOperator((M, M), matvec=mv, rmatvec=mv, dtype=np.float64)
            ev_max, _ = eigsh(op, k=1, which='LA', tol=1e-5)
            ev_min, _ = eigsh(op, k=1, which='SA', tol=1e-5)
            op_norm = max(abs(float(ev_max[0])), abs(float(ev_min[0])))
            wig_y = math.sqrt(2.0 * M / (X * rho_y))
            print(f"  X={X:7,d}, z={z:5,d}, M={M:4,d}, D={D:2d} (inj=OK) | y={y:2d} (rho={rho_y:.4f}): "
                  f"||Delta^(y)||_2 = {op_norm:.5f} | Wigner_y = {wig_y:.5f} | ratio = {op_norm/wig_y:.3f}x")


def exp2_antithetic_well_precision():
    """
    ACAO #6: Calcula exatamente a supressao de variancia no poco antitetico pq in (X, 2X]
    e compara o excesso da matriz de precisao u^T ((G^(2))^-1 - G_same^-1) u na banda
    antitetica (sqrt(X), sqrt(2X)] vs banda super-hiperbolica (sqrt(2X), 2*sqrt(X)]!
    """
    print("\n" + "=" * 104)
    print("EXP 2 (ACAO #6): SUPRESSAO NO POCO ANTITETICO V(t) E EXCESSO NA MATRIZ DE PRECISAO G^-1")
    print("=" * 104)
    # 1. Integral exata no quadrado [1, sqrt(2)]^2 (poco antitetico puro) vs [sqrt(2), 2]^2 (regime MP > 2X)
    grid = np.linspace(0.0, 1.0, 500)
    # Poco [1, sqrt(2)]^2:
    x1 = 1.0 + (math.sqrt(2.0) - 1.0) * grid
    X1, Y1 = np.meshgrid(x1, x1)
    avg_V_well = float(np.mean(V_three_regime(X1 * Y1)))
    # Banda [sqrt(2), 2]^2 (t in [2, 4]):
    x2 = math.sqrt(2.0) + (2.0 - math.sqrt(2.0)) * grid
    X2, Y2 = np.meshgrid(x2, x2)
    avg_V_above = float(np.mean(V_three_regime(X2 * Y2)))
    # Banda [2, 4]^2 (t in [4, 16]):
    x3 = 2.0 + 2.0 * grid
    X3, Y3 = np.meshgrid(x3, x3)
    avg_V_far = float(np.mean(V_three_regime(X3 * Y3)))
    print(f"  Media teorica de V(t) no quadrado:")
    print(f"    Poco antitetico [1, sqrt(2)]^2  (t in [1, 2]) : avg V(t) = {avg_V_well:.5f}  (reducao de {100*(1-avg_V_well):.2f}% vs MP=1!)")
    print(f"    Banda imediata  [sqrt(2), 2]^2  (t in [2, 4]) : avg V(t) = {avg_V_above:.5f}")
    print(f"    Banda distante  [2, 4]^2        (t in [4,16]) : avg V(t) = {avg_V_far:.5f}")

    # 2. Calculo EXATO de G^(2)^-1 - G_same^-1 em X = 50,000, z = 1,200 (M = 195 -> inversao densa exata!)
    X = 50000
    z = 1200  # sqrt(X) = 223.6, sqrt(2X) = 316.2, 2*sqrt(X) = 447.2, z/sqrt(X) = 5.37
    N_tot = X + 2
    spf = np.arange(N_tot + 1, dtype=np.int32)
    for p in range(2, int(N_tot ** 0.5) + 1):
        if spf[p] == p:
            spf[p * p : N_tot + 1 : p] = np.minimum(spf[p * p : N_tot + 1 : p], p)
    primes = np.array([p for p in range(3, z + 1) if spf[p] == p], dtype=np.int64)
    M = len(primes)

    # Constroi indicadores exatos A_p(n) e B_p(n)
    ns = np.arange(1, X + 1, dtype=np.int64)
    X_A = np.zeros((M, X), dtype=np.float64)
    X_B = np.zeros((M, X), dtype=np.float64)
    for i, p in enumerate(primes):
        p_int = int(p)
        mu_p = 2.0 / p_int
        sig_p = math.sqrt(mu_p * (1.0 - mu_p))
        X_A[i, p_int - 1 :: p_int] = 1.0 / sig_p
        # n + 2 divisible by p => n == p - 2 mod p
        start_b = (p_int - 2) % p_int
        if start_b == 0:
            start_b = p_int
        X_B[i, start_b - 1 :: p_int] = 1.0 / sig_p
        X_A[i] -= (1.0 / p_int) / sig_p
        X_B[i] -= (1.0 / p_int) / sig_p

    G_same = (X_A @ X_A.T + X_B @ X_B.T) / float(X)
    G_tot = ((X_A + X_B) @ (X_A + X_B).T) / float(X)
    Dc = G_tot - G_same
    G_same_inv = np.linalg.inv(G_same)
    G_tot_inv = np.linalg.inv(G_tot)
    Diff_inv = G_tot_inv - G_same_inv
    # Aproximacao de Neumann de 2a ordem: -G_s^-1 Dc G_s^-1 + G_s^-1 Dc G_s^-1 Dc G_s^-1
    Neum2 = -G_same_inv @ Dc @ G_same_inv + G_same_inv @ Dc @ G_same_inv @ Dc @ G_same_inv

    # Compara excesso de traco por primo nas 3 bandas: sub-hiperbolica, poco antitetico, e super-hiperbolica > 2*sqrt(X)
    b_sub = primes <= math.sqrt(X)
    b_well = (primes > math.sqrt(X)) & (primes <= math.sqrt(2.0 * X))
    b_far = primes > 2.0 * math.sqrt(X)
    for lbl, mask in [("Sub-hiperb. p<=sqrt(X)        ", b_sub),
                      ("Poco antitetico (sqrtX,sqrt2X]", b_well),
                      ("Super-hiperb. p > 2*sqrt(X)   ", b_far)]:
        idx = np.nonzero(mask)[0]
        tr_ex = float(np.sum(np.diag(Diff_inv)[idx]))
        tr_n2 = float(np.sum(np.diag(Neum2)[idx]))
        # Tambem testa vetor uniforme u_band na banda!
        u_b = np.zeros(M)
        u_b[idx] = 1.0 / math.sqrt(len(idx))
        quad_ex = float(u_b @ Diff_inv @ u_b)
        print(f"  {lbl} (n={len(idx):3d}): Tr_excesso/n = {tr_ex/len(idx):+.6f} (Neum2/n = {tr_n2/len(idx):+.6f}) | u^T(Diff_inv)u = {quad_ex:+.6f}")


def exp3_commutative_square_perfect_square_cycles():
    """
    ACAO #2: Verifica EXATAMENTE a identidade do quadrado perfeito nos quadrados comutativos
    de colunas (6k-1, 6k+1) com b1, b2 == 5 (mod 6) e m = 6*m':
      1) Todas as 4 colunas tem n_i == 5 (mod 6) (100% exato!);
      2) prod_{i=1}^4 n_i*(n_i + 2) == (b1*b2*(b1+2)*(b2+2)*L1*L2*L3*L4)^2 (100% exato!);
      3) Conta quantas quadruplas tem TODOS os 4 L_i y-asperos (e quantas tem todos 4 primos!) ate X = 1,000,000!
    """
    print("\n" + "=" * 104)
    print("EXP 3 (ACAO #2): CICLOS F2 EXATOS DE 4 COLUNAS (6k-1, 6k+1) VIA QUADRADOS COMUTATIVOS (X = 1,000,000)")
    print("=" * 104)
    X = 1000000
    spf = np.arange(X + 10, dtype=np.int32)
    for p in range(2, int((X + 10) ** 0.5) + 1):
        if spf[p] == p:
            spf[p * p : X + 10 : p] = np.minimum(spf[p * p : X + 10 : p], p)

    for b1, b2 in [(5, 11), (11, 17), (17, 29)]:
        assert b1 % 6 == 5 and b2 % 6 == 5
        # Maximo n_4 + 2 = b1 * L4 = b1 * (b1+2)*(b2+2)*m - b1 <= X + 2
        # e n_3 = (b2+2)*(b1+2)*b2*m - (b2+2) <= X, n_4 = (b1+2)*b1*(b2+2)*m - (b1+2) <= X
        coef_max = max((b1 + 2) * b1 * b2, (b2 + 2) * b1 * b2, (b2 + 2) * (b1 + 2) * b2, (b1 + 2) * b1 * (b2 + 2), b1 * (b1 + 2) * (b2 + 2))
        m_max = X // coef_max
        total_sq = 0
        rough_10 = 0
        rough_30 = 0
        all_prime = 0
        for m_p in range(1, m_max // 6 + 1):
            m = 6 * m_p
            L1 = b1 * b2 * m - 1
            L2 = (b1 + 2) * b2 * m - 1
            L3 = b1 * (b2 + 2) * m - 1
            L4 = (b1 + 2) * (b2 + 2) * m - 1
            n1 = (b1 + 2) * L1
            n2 = (b2 + 2) * L1
            n3 = (b2 + 2) * L2
            n4 = (b1 + 2) * L3
            if max(n1, n2, n3, n4) > X:
                break
            # Checa identidade exata em inteiros arbitrarios do Python!
            assert n1 % 6 == 5 and n2 % 6 == 5 and n3 % 6 == 5 and n4 % 6 == 5
            assert n1 + 2 == b1 * L2 and n2 + 2 == b2 * L3 and n3 + 2 == b2 * L4 and n4 + 2 == b1 * L4
            prod4 = (n1 * (n1 + 2)) * (n2 * (n2 + 2)) * (n3 * (n3 + 2)) * (n4 * (n4 + 2))
            root = b1 * b2 * (b1 + 2) * (b2 + 2) * L1 * L2 * L3 * L4
            assert prod4 == root * root
            total_sq += 1
            min_pf = min(int(spf[L1]), int(spf[L2]), int(spf[L3]), int(spf[L4]))
            if min_pf > 10:
                rough_10 += 1
            if min_pf > 30:
                rough_30 += 1
            if spf[L1] == L1 and spf[L2] == L2 and spf[L3] == L3 and spf[L4] == L4:
                all_prime += 1
        print(f"  (b1={b1:2d}, b2={b2:2d}): {total_sq:4d} quadrados perfeitos EXATOS (100% n_i==5 mod 6) | "
              f"P^-(L_i)>10: {rough_10:3d} | P^-(L_i)>30: {rough_30:3d} | todos 4 primos: {all_prime:2d}")


def exp4_verify_F3_elimination():
    """
    ACAO #5: Verifica a precisao de maquina a identidade que ELIMINA F_3 = v^T S^3 v:
      Tr(A^4) = (Tr(S^4) - L^4) - 4 * r^T A r - 4*L*||r||^2 - 2*(F1 - L^2)^2 - 4*L^2*(F1 - L^2)
    onde A = S - v v^T e r = A v = S v - L v, e compara |4 r^T A r| vs 4 ||A||_{S_4} ||r||^2!
    """
    print("\n" + "=" * 104)
    print("EXP 4 (ACAO #5): VERIFICACAO EXATA DA IDENTIDADE DE ELIMINACAO DE F_3 EM Tr((S - v v^T)^4)")
    print("=" * 104)
    for u, X in [(1.50, 100000), (1.50, 300000), (1.35, 100000), (1.35, 300000)]:
        z = int(round(X ** (1.0 / u)))
        primes, S_sp, _, _, _, _, _ = build_cross_sparse_shift_h(X, z, h=2)
        idx_sup = np.nonzero(primes > math.sqrt(2.0 * X))[0]
        p_sup = primes[idx_sup]
        mu = 2.0 / p_sup.astype(np.float64)
        corr = np.sqrt(1.0 - mu)
        S = (corr[:, None] * S_sp[idx_sup, :][:, idx_sup].toarray()) * corr[None, :]
        np.fill_diagonal(S, 0.0)
        v = 1.0 / np.sqrt(p_sup.astype(np.float64))
        L = float(np.dot(v, v))
        A = S - np.outer(v, v)
        r = A @ v
        F1 = float(v @ (S @ v))
        trA4 = float(np.sum((A @ A) ** 2))
        trS4 = float(np.sum((S @ S) ** 2))
        rAr = float(r @ (A @ r))
        r2 = float(np.dot(r, r))
        rhs = (trS4 - L**4) - 4.0 * rAr - 4.0 * L * r2 - 2.0 * (F1 - L**2)**2 - 4.0 * (L**2) * (F1 - L**2)
        err = abs(trA4 - rhs)
        assert err < 1e-13
        s4_norm = trA4 ** 0.25
        bound_rAr = 4.0 * s4_norm * r2
        print(f"  [u={u:.2f}, X={X:7,d}] err_ident = {err:.2e} | Tr(A^4) = {trA4:.6f} | ||r||^2 = {r2:.6f} | "
              f"|4 r^T A r| = {abs(4*rAr):.6f} <= 4||A||_S4 ||r||^2 = {bound_rAr:.6f}")


if __name__ == "__main__":
    exp1_rough_expander_injectivity()
    exp2_antithetic_well_precision()
    exp3_commutative_square_perfect_square_cycles()
    exp4_verify_F3_elimination()
