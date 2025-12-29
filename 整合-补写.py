# -*- coding: utf-8 -*-
# 只输出最优点，所有原有物理量等高线都保留，并以最优点f_i画F(f)=0紫红色虚线

import numpy as np
import matplotlib.pyplot as plt
import scipy.constants as const
from scipy.optimize import NonlinearConstraint, differential_evolution
import math
import multiprocessing
from joblib import Parallel, delayed
from tqdm import tqdm
import time
from matplotlib.lines import Line2D
from functools import lru_cache
import csv
from scipy.interpolate import PchipInterpolator
import os

MU0 = 4e-7 * np.pi
eV = const.eV
keV = 1e3 * eV

kappa = 1.4
delta = -0.5
Z_eff = 1.5
alpha_T = 1.5
alpha_n = 0.3
M = 2.5
H_NA = 2.0
H_89 = 1.4
H_98 = 1.0
q_95 = 3.5
A=3.3

C_B = 5.28e-43
E_alpha = 3.5 #MeV
C_alpha = (1.02946e-38, 6.661, 1.5136e-2, 7.5189e-2, 4.6064e-3, 1.35e-2, -1.0675e-4, 1.366e-5)
neta_00 = 1.66e-9
lnLambda = 17

impurity='Ar'  # 'Ne' 或 'N'

if impurity=='Ne':
    Z=10
    COOLING_CURVE_FILE = 'ne_extracted.txt'  # 冷却曲线数据文件
elif impurity=='N':
    Z=7
    COOLING_CURVE_FILE = 'n_extracted.txt'  # 冷却曲线数据文件
elif impurity=='Ar':
    Z=18
    COOLING_CURVE_FILE = 'ar_extracted.txt'  # 冷却曲线数据文件

flag = 1 # 1: ITER H98(y,2) ; 0: L-mode H89

    
MAX_CORES = 16               
RUN_particle_equmlibrium = True

x0 = np.array( [ 2.1,  6,  3.2, 13,  2.47])

Q_exp = 30.0
P_exp = 500.0  # MW


Q_tol = 1e-3   
Q_min = Q_exp - Q_tol
Q_max = Q_exp + Q_tol

bounds = [
    (0.1, 13),
    (1, 20.0), 
    (4, 4),     
    (12.0, 15.0),   
    (0.0, 20.0)    
]

f_GW_max = 0.8

grid_T_points = 1000
grid_n_points = 1000

T_min = 1.0
T_max = 10.0
n_min = 0.1e20
n_max = 10e20

def objective_opt(x):
    n_avg_20, T_avg, R_val, B_val, P_ext_val = x
    a = R_val / A
    epsilon = a / R_val
    I_p_MA = np.pi * a**2 * B_val / (MU0 * R_val * q_95) * (1 + kappa**2 * (1 + 2*delta**2 - 1.2*delta**3)) * (1.17 - 0.65*epsilon) / (1 - epsilon**2)**2 * 1e-6
    V = 2.0 * np.pi**2 * R_val * a**2 * kappa
    Q, dw_dt, n_GW, P_tran, P_LH_val, beta_N, P_alpha_val = physics_calculator_for_opt_cached( (n_avg_20, T_avg, R_val, B_val, P_ext_val) )
    return P_tran*B_val/R_val
#freiburg

OUTPUT_PLOT_FILENAME = impurity+'Q={%d}.png' % Q_exp
OUTPUT_CSV_FILENAME = 'all_outputs_summary.csv' 
GL10_POINTS = np.array([
    -0.9739065285171717, -0.8650633666889845, -0.6794095682990244,
    -0.4333953941292472, -0.1488743389816312, 0.1488743389816312,
    0.4333953941292472, 0.6794095682990244, 0.8650633666889845,
    0.9739065285171717
], dtype=np.float64)
GL10_WEIGHTS = np.array([
    0.0666713443086881, 0.1494513491505806, 0.2190863625159820,
    0.2692667193099964, 0.2955242247147529,
    0.2955242247147529, 0.2692667193099964,
    0.2190863625159820, 0.1494513491505806,
    0.0666713443086881
], dtype=np.float64)

_GL10_POINTS, _GL10_WEIGHTS = None, None
def gl10_points_weights():
    global _GL10_POINTS, _GL10_WEIGHTS
    if _GL10_POINTS is None or _GL10_WEIGHTS is None:
        _GL10_POINTS = GL10_POINTS.copy()
        _GL10_WEIGHTS = GL10_WEIGHTS.copy()
    return _GL10_POINTS, _GL10_WEIGHTS

# 读取数据并排序
Te_arr, Lz_arr = np.loadtxt(COOLING_CURVE_FILE, unpack=True)
# 合并重复Te，用平均法
Te_unique = np.unique(Te_arr)
Lz_unique = np.array([Lz_arr[Te_arr==t].mean() for t in Te_unique])

log_Te = np.log10(Te_unique)
log_Lz = np.log10(Lz_unique)

assert np.all(np.diff(log_Te) > 0)

f = PchipInterpolator(log_Te, log_Lz, extrapolate=True)

def get_Lz(Te_input):
    log_Te = np.log10(np.asarray(Te_input))  
    return 10 ** f(log_Te)

def line_radiation_density(T0, n0, f_z):
    t_points, weights = gl10_points_weights()
    integral = 0.0
    for i in range(len(t_points)):
        t = (t_points[i] + 1) / 2.0
        w = weights[i] / 2.0
        n_r = n0 * (1 - t)**alpha_n
        T_r = T0 * (1 - t)**alpha_T * 1e3# 转换为 eV
        integrand = n_r**2*get_Lz(T_r)
        integral += w * integrand
    return f_z * integral *1e-6


def line_radiation_density(T0, n0, f_z):
    return f_z * (n0/(1+alpha_n))**2 * get_Lz(T0/(1+alpha_T) * 1e3) * 1e-6 # T0 转换为 eV


def fi(n0,T0,R_val,a_val, B_val,I_p_MA_val,P_ext_val,Z=Z):
    V_val = 2.0 * math.pi**2 * R_val * a_val**2 * kappa
    n_avg = n0 / (1 + alpha_n)
    p_alpha = alpha_power_density(n0, T0)
    p_ohm_density = ohmic_power_density(T0, R_val, a_val, I_p_MA_val, V_val)
    P_ohm_total = p_ohm_density * V_val
    def F(f):
        p_tot_density =  p_alpha * (f ** 2) + p_ohm_density + P_ext_val / V_val
        tau_E = confinement_time(
            n_avg, p_tot_density * V_val,  P_ohm_total,
            R_val, a_val, B_val, I_p_MA_val,
        )
        lhs = ((1.0 - Z) * f - (Z_eff - Z)) / (2.0 * Z - 4.0)
        rhs = 4.15 * tau_E * (f ** 2) * p_alpha / (E_alpha*eV*n_avg)
        return lhs - rhs
    a_f, b_f = 2-Z_eff, (Z_eff-Z)/(1-Z)
    Fa, Fb = F(a_f), F(b_f)
    if Fa == 0.0:
        return a_f
    if Fb == 0.0:
        return b_f
    if not (Fa * Fb < 0.0):
        eps = 1e-12
        Fa2, Fb2 = F(a_f + eps), F(b_f - eps)
        if Fa2 == 0.0:
            return a_f + eps
        if Fb2 == 0.0:
            return b_f - eps
        if not (Fa2 * Fb2 < 0.0):
            raise RuntimeError("方程在 [0, 1] 端点未变号，无法用二分法。请检查参数设置或初值。")
        a_f, b_f, Fa, Fb = a_f + eps, b_f - eps, Fa2, Fb2
    tol = 1e-8
    max_iter = 200
    for _ in range(max_iter):
        m = 0.5 * (a_f + b_f)
        Fm = F(m)
        if abs(Fm) < tol or (b_f - a_f) < tol:
            return m
        if Fa * Fm < 0.0:
            b_f, Fb = m, Fm
        else:
            a_f, Fa = m, Fm
    raise RuntimeError("求解 f_i 未在最大迭代步内收敛，请检查输入参数或放宽容差。")

def brem_radiation_power_density(n0, T0):
    return C_B * Z_eff * n0**2 * math.sqrt(T0) / (1 + 2*alpha_n + 0.5*alpha_T)

def alpha_power_density(n0, T0):
    t_points, weights = gl10_points_weights()
    integral = 0.0
    E_alpha_quarter = E_alpha / 4.0
    C_alpha0 = C_alpha[0]
    C1 = C_alpha[1]; C2 = C_alpha[2]; C3 = C_alpha[3]; C4 = C_alpha[4]
    C5 = C_alpha[5]; C6 = C_alpha[6]; C7 = C_alpha[7]
    for i in range(len(t_points)):
        t = (t_points[i] + 1) / 2.0
        w = weights[i] / 2.0
        n_r = n0 * (1 - t)**alpha_n
        T_r = T0 * (1 - t)**alpha_T
        xi = C1 / (T_r**(1.0/3.0))
        numerator = C2*T_r + C4*T_r**2 + C6*T_r**3
        denominator = 1 + C3*T_r + C5*T_r**2 + C7*T_r**3
        zeta = 1 - numerator/denominator
        exp_val = math.exp(-3 * (zeta**(1.0/3.0)) * xi)
        integrand = E_alpha_quarter * n_r**2 * C_alpha0 * xi**2 * (zeta**(-5.0/6.0)) * exp_val
        integral += w * integrand
    return integral

def ohmic_power_density(T0, R_val, a_val, I_p_MA_val, V_val):
    t_points, weights = gl10_points_weights()
    Sp = math.pi * a_val**2 * kappa
    integral = 0.0
    A_ratio = R_val / a_val
    A_ratio_sqrt = math.sqrt(A_ratio)
    for i in range(len(t_points)):
        r = (t_points[i] + 1) / 2.0
        w = weights[i] / 2.0
        T_r = T0 * (1 - r**2)**alpha_T
        gamma_NC = 1.0 / (1.0 - 1.95 / A_ratio_sqrt * r**0.5 + 0.95 / A_ratio * r)
        integrand = (T_r**1.5) / gamma_NC * r
        integral += w * integrand
    eta = 2.0 * Sp / (neta_00 * Z_eff * lnLambda) * integral
    return 2.0 * math.pi * R_val / eta * I_p_MA_val**2 * 1e6 / V_val

def tran_power_density(n0, T0, tau_E):
    return 3.0 * n0 * T0 / (tau_E * (1 + alpha_T + alpha_n)) * keV / 1e6

def beta_th(n0, T0, B_val, I_p_MA_val, a_val):
    p_ave = 2 * n0 * T0 / (1 + alpha_n + alpha_T)
    beta = p_ave * keV / (B_val**2 / (2 * MU0))
    return beta / (I_p_MA_val / (a_val * B_val)) * 1e2

def confinement_time(n_avg, P_total, P_ohm, R_val, a_val, B_val, I_p_MA_val):
    n_crit = 0.65 * math.sqrt(M) * B_val / (q_95 * R_val) * 1e20
    n_19_eff = min(n_avg, n_crit) / 1e19
    tau_omega = 0.007 * H_NA * n_19_eff * kappa * a_val * R_val**2 * q_95
    n_20 = n_avg / 1e20
    if flag == 1:
        tau_heat = 0.0562 * H_98 * I_p_MA_val**0.93 * B_val**0.15 * (n_20 * 10)**0.41 * M**0.19 * R_val**1.39 * a_val**0.58 * kappa**0.78 * P_total**(-0.69)
    else:
        tau_heat = 0.048 * H_89 * (I_p_MA_val)**0.85 * B_val**0.2 * n_20**0.1 * M**0.5 * R_val**1.2 * a_val**0.3 * kappa**0.5 * P_total**(-0.5)
    ratio = P_ohm / P_total if P_total > 0 else 0.0
    return ratio * tau_omega + (1.0 - ratio) * tau_heat

def P_LH(nave, R_val, a_val, B_val):
    S = 4.0 * math.pi**2 * a_val * R_val
    return 4.46e-16 * nave**0.717 * B_val**0.803 * S**0.941 / M

def synchrotron_radiation_power(nave, Tave, R_val, a_val, B_val, r_syn=0.7, beta_T_syn=2):
    n0 = nave * (1 + alpha_n)
    T0 = Tave * (1 + alpha_T)
    p_a0 = 6.036e-17 * a_val * n0 / B_val
    K_factor = (alpha_n + 3.87*alpha_T + 1.46)**(-0.79) * (1.98 + alpha_T)**1.36 * \
               beta_T_syn**2.14 * (beta_T_syn**1.53 + 1.87*alpha_T - 0.16)**(-1.33)
    G_A_factor = 0.93 * (1 + 0.85 * math.exp(-0.82 * R_val / a_val))
    term1 = (1 - r_syn)**0.62
    term2 = (1 + 0.12 * (T0 / p_a0**0.41) * (1 - r_syn)**0.41)**1.51
    coeff = 3.84 * 10**(-9.6)
    P_syn = coeff * term1 / term2 * R_val * a_val**1.38 * kappa**0.79 * B_val**2.62 * n0**0.38 * T0 * (16 + T0)**2.61 * K_factor * G_A_factor
    return P_syn / 1e6  # MW

def beta_alpha_full(n0, T0, R_val, a_val, B_val, I_p_MA_val, V_val):
    t_points, weights = gl10_points_weights()
    nave = n0 / (1 + alpha_n)
    C_taualpha = 9.92e18
    integral = 0.0
    C1 = C_alpha[1]; C2 = C_alpha[2]; C3 = C_alpha[3]; C4 = C_alpha[4]
    C5 = C_alpha[5]; C6 = C_alpha[6]; C7 = C_alpha[7]; C0 = C_alpha[0]
    lnL = lnLambda
    for i in range(len(t_points)):
        r = (t_points[i] + 1) / 2.0
        w = weights[i] / 2.0
        n_r = n0 * (1 - r)**alpha_n
        T_r = T0 * (1 - r)**alpha_T
        U_alpha = 1 - T_r/50.0 + 0.37 * (T_r/50.0)**(7.0/4.0)
        xi = C1 / (T_r**(1.0/3.0))
        numerator = C2*T_r + C4*T_r**2 + C6*T_r**3
        denominator = 1 + C3*T_r + C5*T_r**2 + C7*T_r**3
        zeta = 1 - numerator/denominator
        exp_val = math.exp(-3 * (zeta**(1.0/3.0)) * xi)
        p_He_val = (C_taualpha / 6.0) * n_r * T_r**1.5 / lnL * U_alpha * E_alpha  * C0 * xi**2 * (zeta**(-5.0/6.0)) * exp_val * 1e6
        integral += w * p_He_val
    beta = integral / (B_val**2 / (2.0 * MU0)) / (I_p_MA_val / (a_val * B_val)) * 1e2
    return beta

# 额外三个时间尺度
def tau_CR(T_avg, R,A):
    a=R/A
    T0 = T_avg * (1 + alpha_T)
    t_points, weights = gl10_points_weights()
    integral = 0.0
    for i in range(len(t_points)):
        r = (t_points[i] + 1) / 2.0
        w = weights[i] / 2.0
        T_r = T0 * (1 - r)**alpha_T
        gamma_NC_invers = (1 - 1.95/(A**0.5) * r**0.25 + 0.95/A * r**0.5)
        integrand = gamma_NC_invers * (T_r**1.5)
        integral += w * integrand
    eta_invers = (neta_00 * Z_eff * lnLambda)**(-1) * integral
    return MU0 * a**2 * eta_invers

def nu_eff(n_avg, T_avg,R):
    n_avg_19 = n_avg / 1e19
    return 0.1 * Z_eff * n_avg_19 * R / (T_avg**2)

def tau_ie(Tavg, navg, R, A):
    return 1.175e18 * M * Tavg**1.5 / (navg * Z_eff**2)

def tau_sd(
    T_e: float,         
    n_e: float,         
):
    E_alpha_keV = 3500.0  # Alpha particle energy [keV]
    e = 1.602176634e-19       # elementary charge [C]
    epsilon0 = 8.8541878128e-12  # vacuum permittivity [F/m]
    Z_alpha = 2  # Alpha particle charge number
    m_e=const.m_e  # Electron mass [kg]
    m_p=const.m_p  # Proton mass [kg]
    m_alpha = 6.644657230e-27  # Alpha particle mass [kg]
    # Speeds
    v_alpha = math.sqrt(2.0 * keV * E_alpha_keV / m_alpha)
    v_Te = math.sqrt(2.0 * keV * T_e / m_e)

    # Critical energy Ec
    Ec_pref = (3.0 * math.sqrt(math.pi) / 4.0) ** (2.0 / 3.0)
    Ec = Ec_pref * (1.0 + m_alpha / (M * m_p)) ** (2.0 / 3.0) * (m_alpha / m_e) ** (1.0 / 3.0) * keV * T_e
    # Frequency ν_ae
    coeff = (Z_alpha**2 * e**4 * lnLambda) / (4.0 * math.pi * (epsilon0**2) * m_e * m_alpha)
    denom = (v_alpha**3 + 1.3 * v_Te**3)
    nu_ae = coeff * n_e / denom

    # omega_0
    omega0 = math.sqrt(keV * E_alpha_keV / Ec)

    # tau_slo
    tau = (1.0 / (3.0 * nu_ae)) * math.log(1.0 + omega0**3)

    return tau

def calculate_point_parametric(n_avg, T_avg, R_val, B_val, P_ext_val, a_val, I_p_MA_val, V_val):
    n0 = n_avg * (1 + alpha_n)
    T0 = T_avg * (1 + alpha_T)
    if RUN_particle_equmlibrium:
        f_i = fi(n0,T0,R_val,a_val,B_val,I_p_MA_val,P_ext_val)
        f_alpha  =((1.0 - Z) * f_i - (Z_eff - Z)) / (2.0 * Z - 4.0)
        f_Z=(1-2*f_alpha-f_i)/Z
        CW=1-1/2*(f_alpha+(Z-1)*f_Z)
    else:
        CW=1
        f_i=1
    p_alpha = alpha_power_density(n0, T0)* f_i**2
    p_ohm = ohmic_power_density(T0, R_val, a_val, I_p_MA_val, V_val)
    p_ext = P_ext_val / V_val
    P_alpha = p_alpha * V_val
    P_ohm = p_ohm * V_val

    P_lin = line_radiation_density(T0, n0, f_Z)*V_val

    P_heat = P_alpha + P_ohm + P_ext_val
    tau_E = confinement_time(n_avg, P_heat, P_ohm, R_val, a_val, B_val, I_p_MA_val)
    p_tran = tran_power_density(n0, T0, tau_E)* CW
    p_brem = brem_radiation_power_density(n0, T0)
    P_syn = synchrotron_radiation_power(n_avg, T_avg, R_val, a_val, B_val)
    P_tran = p_tran * V_val
    P_brem = p_brem * V_val
    dw_dt = P_alpha + P_ohm + P_ext_val - P_brem - P_tran - P_syn - P_lin
    P_fus = 5.0 * P_alpha
    Q = P_fus / (P_ohm + P_ext_val) if (P_ohm + P_ext_val) > 1e-12 else 0.0
    beta_th_val = beta_th(n0, T0, B_val, I_p_MA_val, a_val)*CW
    beta_alpha_val = beta_alpha_full(n0, T0, R_val, a_val, B_val, I_p_MA_val, V_val)
    beta_N_val = beta_th_val + beta_alpha_val
    P_LH_val = P_LH(n_avg, R_val, a_val, B_val)
    n_GW = I_p_MA_val / (math.pi * a_val**2)
    return Q, dw_dt, n_GW, P_tran, P_LH_val, beta_N_val, tau_E, P_alpha, P_ohm, P_brem, P_syn, P_lin

def _round_tuple(x, ndigits=12):
    return tuple(round(float(v), ndigits) for v in x)

@lru_cache(maxsize=16384)
def physics_calculator_for_opt_cached(x_tuple):
    n_avg_20, T_avg, R_val, B_val, P_ext_val = x_tuple
    n_avg = n_avg_20 * 1e20
    A = 3.3
    a_val = R_val / A
    epsilon_val = a_val / R_val
    I_p_MA_val = (math.pi * a_val**2 * B_val / (MU0 * R_val * q_95) *
                  (1 + kappa**2 * (1 + 2*delta**2 - 1.2*delta**3)) *
                  (1.17 - 0.65 * epsilon_val) / (1 - epsilon_val**2)**2 * 1e-6)
    V_val = 2.0 * math.pi**2 * R_val * a_val**2 * kappa
    res = calculate_point_parametric(n_avg, T_avg, R_val, B_val, P_ext_val, a_val, I_p_MA_val, V_val)
    return res[0], res[1], res[2], res[3], res[4], res[5], res[7]

def physics_calculator_for_opt(x):
    return physics_calculator_for_opt_cached(_round_tuple(x))

def constraints_vec(x):
    try:
        Q, dw_dt, n_GW, P_tran, P_LH_val, beta_N, P_alpha = physics_calculator_for_opt(x)
        c = np.empty(8, dtype=float)
        c[0] = 1e-5 - dw_dt
        c[1] = dw_dt + 1e-5
        c[2] = Q - Q_min
        c[3] = Q_max - Q
        c[4] = f_GW_max * n_GW - x[0]
        c[5] = P_LH_val - P_tran
        c[6] = 3.0 - beta_N
        c[7] = 5*P_alpha - P_exp
        #c[8] = 100+1e-3 - P_alpha
        return c
    except Exception:
        return np.full(8, -1.0, dtype=float)

nlc = NonlinearConstraint(
    fun=constraints_vec,
    lb=np.zeros(8, dtype=float),
    ub=np.full(8, np.inf, dtype=float)
)

def main():
    try:
        multiprocessing.freeze_support()
    except Exception:
        pass

    print("开始执行优化（Differential Evolution + NonlinearConstraint），请稍候...")
    opt_start = time.time()
    workers_setting = -1

    de_result = differential_evolution(
        func=objective_opt,
        bounds=bounds,
        constraints=(nlc,),
        strategy='best1bin',
        maxiter=50000,
        popsize=20,
        tol=1e-6,
        mutation=(0.5, 1.0),
        recombination=0.7,
        polish=True,
        updating='deferred',
        workers=workers_setting
    )

    opt_end = time.time()
    print(f"优化阶段用时：{opt_end - opt_start:.2f} 秒")
    print(f"DE success={de_result.success}, message={de_result.message}")
    if not de_result.success:
        print(f"优化未成功完成，请重新输入参数, message={de_result.message}。")
        return
    best_x = de_result.x
    n_max_Q_20, T_max_Q, R_opt, B_opt, P_ext_opt = best_x
    n_max_Q = n_max_Q_20 * 1e20
    R = R_opt
    B = B_opt
    P_ext = P_ext_opt
    A = 3.3
    a = R / A
    epsilon = a / R
    I_p_MA = np.pi * a**2 * B / (MU0 * R * q_95) * (1 + kappa**2 * (1 + 2*delta**2 - 1.2*delta**3)) * (1.17 - 0.65*epsilon) / (1 - epsilon**2)**2 * 1e-6
    V = 2.0 * np.pi**2 * R * a**2 * kappa

    Q_opt_val, dw_dt_opt_val, n_GW_opt_val, P_tran_opt_val, P_LH_opt_val, beta_N_opt_val, tau_E_opt_val, P_alpha_opt_val, P_ohm_opt_val, P_brem_opt_val, P_syn_opt_val, P_lin_opt_val = \
        calculate_point_parametric(n_max_Q, T_max_Q, R, B, P_ext, a, I_p_MA, V)

    n_crit_val = 0.65 * math.sqrt(M) * B / (q_95 * R) * 1e20
    tau_CR_val = tau_CR(T_max_Q, R,A)
    nu_eff_val = nu_eff(n_max_Q, T_max_Q,R)
    tau_ie_val = tau_ie(T_max_Q, n_max_Q,R,A)
    tau_sd_val = tau_sd(T_max_Q, n_max_Q)

    n0T0tauE=(1+alpha_n)*(1+alpha_T)*n_max_Q*T_max_Q*tau_E_opt_val

    # 最优点的f_i, 用于后续F(f)等高线
    n0_best = n_max_Q * (1 + alpha_n)
    T0_best = T_max_Q * (1 + alpha_T)
    f_i_best = fi(n0_best, T0_best, R, a, B, I_p_MA,P_ext,Z)
    print("最优点f_i（用于画F(f)等高线）：", f_i_best)

    # CSV输出
    csv_headers = [
        "Q", "R", "a", "B", "I_p_MA", "P_ext", "<n>_20", "<T>_keV",
        "n0T0tauE", "P_fus", "V", "P_tran", "P_LH", "P_alpha", "P_ohm",
        "P_brem", "P_syn", "P_lin", "tau_E", "beta_N", "f_GW", "n_crit","f_i",
        "tau_CR", "nu_eff", "tau_ie", "tau_SD", "imp", "dW/dt", "P_tran B/R"
    ]

    csv_row = [
        Q_opt_val,       # Q
        R,               # R
        a,               # a
        B,               # B
        I_p_MA,          # I_p_MA
        P_ext,           # P_ext
        n_max_Q_20,      # <n>_20
        T_max_Q,         # <T>_keV
        n0T0tauE,        # n0T0tauE
        5.0 * P_alpha_opt_val,   # P_fus (fusion power)
        V,               # V
        P_tran_opt_val,  # P_tran
        P_LH_opt_val,    # P_LH
        P_alpha_opt_val, # P_alpha
        P_ohm_opt_val,   # P_ohm
        P_brem_opt_val,  # P_brem
        P_syn_opt_val,   # P_syn
        P_lin_opt_val,   # P_lin
        tau_E_opt_val,   # tau_E
        beta_N_opt_val,  # beta_N
        n_max_Q_20 / n_GW_opt_val, # f_GW
        n_crit_val,      # n_crit
        f_i_best,        # f_i
        tau_CR_val,      # tau_CR
        nu_eff_val,      # nu_eff
        tau_ie_val,      # tau_ie
        tau_sd_val,      # tau_SD
        impurity,        # imp
        dw_dt_opt_val,   # dW/dt
        P_tran_opt_val * B / R  # P_tran B/R
    ]

    file_exists = os.path.exists(OUTPUT_CSV_FILENAME)
    with open(OUTPUT_CSV_FILENAME, "a", newline='', encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(csv_headers)
        writer.writerow(csv_row)
    print(f"\n最优点物理量已写入 {OUTPUT_CSV_FILENAME}")

    T_vals = np.linspace(T_min, T_max, grid_T_points)
    n_vals = np.linspace(n_min, n_max, grid_n_points)
    T_grid, N_grid = np.meshgrid(T_vals, n_vals)
    num_cores = min(multiprocessing.cpu_count(), MAX_CORES)
    print(f"\n使用 {num_cores} 个 CPU 核心并行计算网格（分辨率：T {grid_T_points} x n {grid_n_points}）")
    def calculate_grid_point(i, j, n_vals, T_vals, R, B, P_ext, a, I_p_MA, V):
        n_avg = n_vals[i]
        T_avg = T_vals[j]
        results = calculate_point_parametric(n_avg, T_avg, R, B, P_ext, a, I_p_MA, V)
        return i, j, results

    tasks = [(i, j) for i in range(len(n_vals)) for j in range(len(T_vals))]
    total_tasks = len(tasks)
    batch_size = 10000
    results = []
    print("开始并行计算网格点（分批）...")
    with tqdm(total=total_tasks, desc="计算进度", unit="点") as pbar:
        for start_idx in range(0, total_tasks, batch_size):
            batch = tasks[start_idx:start_idx + batch_size]
            batch_results = Parallel(n_jobs=num_cores, backend='loky', prefer='processes')(
                delayed(calculate_grid_point)(task[0], task[1], n_vals, T_vals, R, B, P_ext, a, I_p_MA, V) for task in batch
            )
            results.extend(batch_results)
            pbar.update(len(batch))

    dw_dt_grid = np.zeros_like(T_grid)
    P_fus_grid = np.zeros_like(T_grid)
    Q_grid = np.zeros_like(T_grid)
    beta_N_grid = np.zeros_like(T_grid)
    tau_E_grid = np.zeros_like(T_grid)
    P_alpha_grid = np.zeros_like(T_grid)
    P_ohm_grid = np.zeros_like(T_grid)
    P_brem_grid = np.zeros_like(T_grid)
    P_tran_grid = np.zeros_like(T_grid)
    P_loos_LH_grid = np.zeros_like(T_grid)
    P_syn_grid = np.zeros_like(T_grid)
    print("正在整理并填充计算结果到网格数组...")
    for i, j, vals in tqdm(results, desc="整理结果", unit="点"):
        Q_val, dw_dt, n_GW, P_tran, P_LH_val, beta_N_val, tau_E_val, P_alpha, P_ohm, P_brem, P_syn, P_lin = vals
        dw_dt_grid[i, j] = dw_dt
        P_fus_grid[i, j] = 5.0 * P_alpha
        Q_grid[i, j] = Q_val
        beta_N_grid[i, j] = beta_N_val
        tau_E_grid[i, j] = tau_E_val
        P_alpha_grid[i, j] = P_alpha
        P_ohm_grid[i, j] = P_ohm
        P_brem_grid[i, j] = P_brem
        P_tran_grid[i, j] = P_tran
        P_loos_LH_grid[i, j] = P_tran - P_LH_val
        P_syn_grid[i, j] = P_syn

    # F(f)等高线：网格上全部用最优点的f_i_best
    print("正在计算 F(f)=0 等高线网格（f固定为最优点f_i）...")
    Ff_grid = np.zeros_like(T_grid)
    for i in tqdm(range(len(n_vals)), desc="F(f) n"):
        for j in range(len(T_vals)):
            n_avg = n_vals[i]
            T_avg = T_vals[j]
            n0 = n_avg * (1 + alpha_n)
            T0 = T_avg * (1 + alpha_T)
            p_alpha_l = alpha_power_density(n0, T0)
            V_val_l = V
            p_ohm_density_l = ohmic_power_density(T0, R, a, I_p_MA, V_val_l)
            P_ohm_total_l = p_ohm_density_l * V_val_l
            p_tot_density_l = p_alpha_l * (f_i_best**2) + p_ohm_density_l + P_ext / V_val_l
            tau_E_l = confinement_time(n_avg, p_tot_density_l * V_val_l, P_ohm_total_l, R, a, B, I_p_MA)
            lhs = ((1.0 - Z) * f_i_best - (Z_eff - Z)) / (2.0 * Z - 4.0)
            rhs = 4.15 * tau_E_l * (f_i_best**2) * p_alpha_l / (E_alpha*eV*n_avg)
            Ff_grid[i, j] = lhs - rhs

    # 原有+Ff=0画图，全保留
    plt.figure(figsize=(11, 8.5), dpi=150)
    plt.rcParams.update({
        'font.family': 'serif',
        'mathtext.fontset': 'stix',
        'axes.labelsize': 14,
        'axes.titlesize': 16,
        'xtick.direction': 'in',
        'ytick.direction': 'in'
    })
    plt.xlim(T_min, T_max)
    plt.ylim(n_min/1e20, n_max/1e20)
    plt.xlabel(r'$<T_e>$ (keV)')
    plt.ylabel(r'$<n_e>$ ($10^{20}$ m$^{-3}$)')
    plt.title(r'$a/R=%.2f/%.2f$, $B=%.2f$T, $I_p=%.2f$MA, $P_{ext}=%.2f$MW' % (a, R, B, I_p_MA, P_ext), pad=20)

    dW0_contour = plt.contour(T_grid, N_grid/1e20, dw_dt_grid, levels=[0], colors='k', linewidths=2.0)
    plt.contourf(T_grid, N_grid/1e20, dw_dt_grid, levels=[-400, 0, 400], colors=['blue', 'red'], alpha=0.1)
    plt.clabel(dW0_contour, [0], fmt='dW/dt=%.1f', fontsize=12, inline=True)

    fusion_levels = [30,75,150,300,500,1200,2400]
    P_contour = plt.contour(T_grid, N_grid/1e20, P_fus_grid, levels=fusion_levels, colors='darkorange', linewidths=1.2)
    plt.clabel(P_contour, fusion_levels, fmt='%d MW', fontsize=9, inline=True)

    Q_levels = [1, 2, 5, 10, 30, 67, 160, 320]
    Q_contour = plt.contour(T_grid, N_grid/1e20, Q_grid, levels=Q_levels, colors='forestgreen', linewidths=1.2)
    plt.clabel(Q_contour, Q_levels, fmt='%d', fontsize=9, inline=True)

    P_loos_LH_contour = plt.contour(T_grid, N_grid/1e20, P_loos_LH_grid, levels=[0, 40], colors='purple', linestyles='--', linewidths=1.2)
    plt.clabel(P_loos_LH_contour, [0, 40], fmt='%d', fontsize=9, inline=True)

    n_G = I_p_MA / (np.pi * a**2)
    plt.axhline(y=n_G, color='r', linestyle='--', linewidth=2.0, label='Greenwald Limit')
    beta_contour = plt.contour(T_grid, N_grid/1e20, beta_N_grid, levels=[3], colors='r', linewidths=1.5)
    plt.clabel(beta_contour, [3], fmt='$\\beta_N=3$', fontsize=12)

    plt.scatter(T_max_Q, n_max_Q/1e20, s=120, c='cyan', marker='*', edgecolor='blue', label=f'Max $Q={Q_opt_val:.2f}$')

    plt.contour(
        T_grid, N_grid/1e20, Ff_grid, levels=[0], colors="magenta", linewidths=2.0
    )

    legend_elements = [
        Line2D([0], [0], color='k', lw=2, label=r'Power Balance ($dW/dt=0$)'),
        Line2D([0], [0], color='darkorange', lw=2, label=r'$P_{fus}$[MW]'),
        Line2D([0], [0], color='forestgreen', lw=2, label=r'$Q$'),
        Line2D([0], [0], color='r', lw=2, label=r'$\beta_N=3$'),
        Line2D([0], [0], color='r', linestyle='--', lw=2, label=r'$n_{GW}$'),
        Line2D([0], [0], marker='*', color='cyan', markeredgecolor='blue', markersize=10, lw=0, label=f'Max Q={Q_opt_val:.2f}'),
        Line2D([0], [0], color='purple', linestyle='--', lw=2, label=r'$P_{loss}-P_{LH}=0$'),
        Line2D([0], [0], color='magenta', lw=2, label=r'F(f)=0, $f={:.2f}\%$'.format(f_i_best*100))
    ]
    plt.legend(handles=legend_elements, loc='upper right', fontsize=10, framealpha=0.9)
    plt.grid(linestyle='--', alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_PLOT_FILENAME, dpi=300, bbox_inches='tight')
    print("\n脚本执行完毕。输出图片：", OUTPUT_PLOT_FILENAME)

if __name__ == '__main__':
    print(tran_power_density(2.76e20, 18.8, 0.94)*0.93*155)
    print(tran_power_density(2.76e20, 18.8, 0.94)*0.93*155*11/4.55)
    main()
