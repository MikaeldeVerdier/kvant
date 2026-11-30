"""
Tillämpning 3.3 (fördröjning): brunn följd av ett steg V0 > E.
"""
import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla
import matplotlib.pyplot as plt

hbar = 0.6582119569   # eV*fs
C = 0.0380998         # hbar^2/(2 m_e) i eV*nm^2


def hamiltonian(x, V):
    """H = -hbar^2/2m * D2 + V, D2 enligt (12)."""
    n, dx = len(x), x[1] - x[0]
    D2 = sps.diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(n, n)) / dx**2
    return -C * D2 + sps.diags(V)


def make_step(H, dt):
    """Returnerar step(psi) som tar ett tidssteg enligt (9)."""
    I = sps.identity(H.shape[0])
    A = (I + 1j * dt / (2 * hbar) * H).tocsc()   # vänsterled
    B = (I - 1j * dt / (2 * hbar) * H).tocsr()   # högerled
    lu = spla.splu(A)                            # motsvarar A\B i MATLAB
    return lambda psi: lu.solve(B @ psi)


def gaussian(x, x0, W, k0):
    """Initial vågpuls (13), normerad."""
    psi = np.exp(-(x - x0)**2 / (4 * W**2)) * np.exp(1j * k0 * x)
    return psi / np.sqrt(np.trapezoid(abs(psi)**2, x))


def return_time(x, V, E, W=5.0, x0=-30.0, xd=-15.0, dt=0.1, tmax=1000.0):
    """Tid tills halva sannolikheten har kommit tillbaka till x < xd."""
    psi = gaussian(x, x0, W, np.sqrt(E / C))     # E = hbar^2 k^2 / 2m
    step = make_step(hamiltonian(x, V), dt)
    left, gone = x < xd, False
    for n in range(1, int(tmax / dt)):
        psi = step(psi)
        P = np.sum(abs(psi[left])**2) * (x[1] - x[0])
        gone = gone or P < 0.5                   # pulsen har passerat xd
        if gone and P > 0.5:                     # ... och kommit tillbaka
            return n * dt
    return np.nan


def evolve(x, V, E, T, W=5.0, x0=-30.0, dt=0.1, every=10):
    """Tidsutveckla pulsen till tiden T. Returnerar tider och |psi|^2 var every:e steg."""
    psi = gaussian(x, x0, W, np.sqrt(E / C))
    step = make_step(hamiltonian(x, V), dt)
    ts, dens = [0.0], [abs(psi)**2]
    for n in range(1, int(T / dt) + 1):
        psi = step(psi)
        if n % every == 0:
            ts.append(n * dt); dens.append(abs(psi)**2)
    return np.array(ts), np.array(dens)


if __name__ == "__main__":
    from matplotlib.animation import FuncAnimation, PillowWriter

    x = np.arange(-120, 25, 0.02)                # nm
    Vw, a, V0 = 10.0, 10.0, 1.0                  # brunnsdjup, -bredd, steghöjd

    V = np.where(x < a, 0.0, V0)                 # referens: bara steget
    V_well = V.copy()
    V_well[(x >= 0) & (x < a)] = -Vw             # 3.3: brunn + steg

    # --- 1. Energisvep ---
    SWEEP = True
    if SWEEP:
        Es = np.linspace(0.05, 0.95, 37)         # eV, alla under V0
        delay = [return_time(x, V_well, E) - return_time(x, V, E) for E in Es]
        for E, d in zip(Es, delay):
            print(f"E = {E:.2f} eV   fördröjning = {d:6.1f} fs")
        plt.figure()
        plt.plot(Es, delay, "o-")
        plt.xlabel("E [eV]"); plt.ylabel("Fördröjning [fs]")
        plt.title(f"Brunn {Vw} eV, {a} nm  +  steg {V0} eV")

    # --- 2. Resonans vs. icke-resonans ---
    E_res, E_off, T = 0.50, 0.65, 250.0          # eV, eV, fs
    ts, d_res = evolve(x, V_well, E_res, T)
    _,  d_off = evolve(x, V_well, E_off, T)
    well = (x >= 0) & (x < a)
    dx = x[1] - x[0]
    view = (x > -60) & (x < 20)

    # Överlagda ögonblicksbilder + sannolikhet i brunnen
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 7))
    for i in range(0, len(ts), 50):
        ax1.plot(x[view], d_res[i][view], label=f"t = {ts[i]:.0f} fs")
    axV = ax1.twinx(); axV.plot(x[view], V_well[view], "k", lw=1)
    axV.set_ylabel("V [eV]")
    ax1.set_xlabel("x [nm]"); ax1.set_ylabel(r"$|\psi|^2$")
    ax1.set_title(f"Resonans, E = {E_res} eV"); ax1.legend(fontsize=8)
    ax2.plot(ts, d_res[:, well].sum(1) * dx, label=f"E = {E_res} eV (resonans)")
    ax2.plot(ts, d_off[:, well].sum(1) * dx, label=f"E = {E_off} eV (ej resonans)")
    ax2.set_xlabel("t [fs]"); ax2.set_ylabel("P(i brunnen)"); ax2.legend()
    fig.tight_layout()
    fig.savefig("snapshots.png", dpi=120)

    # Animation: båda energierna i samma figur
    fig, ax = plt.subplots(figsize=(8, 4))
    l_res, = ax.plot(x[view], d_res[0][view], label=f"E = {E_res} eV (resonans)")
    l_off, = ax.plot(x[view], d_off[0][view], label=f"E = {E_off} eV (ej resonans)")
    axV = ax.twinx(); axV.plot(x[view], V_well[view], "k", lw=1); axV.set_ylabel("V [eV]")
    ax.set_ylim(0, 1.1 * max(d_res[:, view].max(), d_off[:, view].max()))
    ax.set_xlabel("x [nm]"); ax.set_ylabel(r"$|\psi|^2$"); ax.legend(loc="upper left")
    title = ax.set_title("")

    def update(i):
        l_res.set_ydata(d_res[i][view]); l_off.set_ydata(d_off[i][view])
        title.set_text(f"t = {ts[i]:.0f} fs")
        return l_res, l_off, title

    anim = FuncAnimation(fig, update, frames=len(ts), interval=40)
    anim.save("fordrojning.gif", writer=PillowWriter(fps=25))
    plt.show()
