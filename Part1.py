import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp


#Parameters
Cm = 1.0
gK = 36.0
gNa = 120.0
gL = 0.3
VK = -12.0
VNa = 115.0
VL = 10.0

#Alpha and beta functions
def vtrap(x, y):
    """Compute x / (exp(x / y) - 1), including the removable limit at x=0."""
    z = x / y
    if abs(z) < 1e-7:
        return y * (1.0 - z / 2.0)
    return x / np.expm1(z)


def alpha_m(V):
    return vtrap(25.0 - V, 10.0) / 10.0


def beta_m(V):
    return 4.0 * np.exp(-V / 18.0)


def alpha_h(V):
    return 0.07 * np.exp(-V / 20.0)


def beta_h(V):
    return 1.0 / (1.0 + np.exp((30.0 - V) / 10.0))


def alpha_n(V):
    return vtrap(10.0 - V, 10.0) / 100.0


def beta_n(V):
    return 0.125 * np.exp(-V / 80.0)


#Hodgkin-Huxley equations
def hh_rhs(t, y, I_ext):
    V, n, m, h = y
    dVdt = (
        gK * n**4 * (VK - V)
        + gNa * m**3 * h * (VNa - V)
        + gL * (VL - V)
        + I_ext
    ) / Cm
    dndt = alpha_n(V) * (1.0 - n) - beta_n(V) * n
    dmdt = alpha_m(V) * (1.0 - m) - beta_m(V) * m
    dhdt = alpha_h(V) * (1.0 - h) - beta_h(V) * h
    return [dVdt, dndt, dmdt, dhdt]


def simulate(I_ext, y0, T=200.0):
    t_eval = np.linspace(0.0, T, 5000)
    solution = solve_ivp(
        lambda t, y: hh_rhs(t, y, I_ext),
        t_span=(0.0, T),
        y0=y0,
        method="RK45",
        t_eval=t_eval,
        rtol=1e-8,
        atol=1e-10,
    )

    if not solution.success:
        raise RuntimeError(solution.message)

    return solution.t, solution.y


def plot_timeseries(t, y, title, output_path):
    V, n, m, h = y

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

    axes[0].plot(t, V, label="V(t)", color="black")
    axes[0].set_xlabel("Time (ms)")
    axes[0].set_ylabel("V (mV)")
    axes[0].legend(loc="best")

    axes[1].plot(t, m, label="m(t)", color="tab:blue")
    axes[1].plot(t, h, label="h(t)", color="tab:green")
    axes[1].plot(t, n, label="n(t)", color="tab:red")
    axes[1].set_xlabel("Time (ms)")
    axes[1].set_ylabel("Gating variables")
    axes[1].legend(loc="best")
    axes[1].set_ylim(-0.05, 1.25)

    for ax in axes:
        ax.tick_params(axis="x", which="both", labelbottom=True)
        ax.tick_params(axis="y", which="both", labelleft=True)

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def print_summary(case, t, y):
    V, n, m, h = y
    print(case["name"])
    print(f"  I_ext = {case['I_ext']}")
    print(f"  initial condition [V, n, m, h] = {case['y0']}")
    print(f"  saved plot: {case['output']}")
    print(f"  V min/max: {V.min():.3f} mV / {V.max():.3f} mV")
    print(f"  m min/max: {m.min():.3f} / {m.max():.3f}")
    print(f"  h min/max: {h.min():.3f} / {h.max():.3f}")
    print(f"  n min/max: {n.min():.3f} / {n.max():.3f}")
    print()


def run_problem(case):
    t, y = simulate(case["I_ext"], case["y0"])
    plot_timeseries(t, y, case["title"], case["output"])
    print_summary(case, t, y)


def problem_1():
    case = {
        "name": "Part 1, Problem 1",
        "I_ext": 5.2,
        "y0": [0.0, 0.35, 0.06, 0.6],
        "title": "Part 1, Problem 1: I_ext = 5.2",
        "output": "part1_problem1_timeseries.png",
    }
    run_problem(case)


def problem_2():
    case = {
        "name": "Part 1, Problem 2",
        "I_ext": 5.2,
        "y0": [70.0, 0.25, 0.07, 0.65],
        "title": "Part 1, Problem 2: I_ext = 5.2",
        "output": "part1_problem2_timeseries.png",
    }
    run_problem(case)


def problem_3():
    case = {
        "name": "Part 1, Problem 3",
        "I_ext": 6.8,
        "y0": [0.0, 0.35, 0.06, 0.6],
        "title": "Part 1, Problem 3: I_ext = 6.8",
        "output": "part1_problem3_timeseries.png",
    }
    run_problem(case)


def problem_4():
    case = {
        "name": "Part 1, Problem 4",
        "I_ext": 6.8,
        "y0": [70.0, 0.15, 0.02, 0.4],
        "title": "Part 1, Problem 4: I_ext = 6.8",
        "output": "part1_problem4_timeseries.png",
    }
    run_problem(case)


def problem_5():
    case = {
        "name": "Part 1, Problem 5",
        "I_ext": 6.8,
        "y0": [70.0, 0.25, 0.02, 1.2],
        "title": "Part 1, Problem 5: I_ext = 6.8, h(0) outside [0, 1]",
        "output": "part1_problem5_timeseries.png",
    }
    run_problem(case)


def main():
    problem_1()
    problem_2()
    problem_3()
    problem_4()
    problem_5()


if __name__ == "__main__":
    main()
