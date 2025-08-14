# -*- coding: utf-8 -*-
"""
Pure PyTorch implementation of POT's conditional gradient solver
Reproduces exactly the behavior of POT's cg() function
"""

import torch
import numpy as np
from typing import Callable, Optional, Union, Tuple, Dict, Any
from pot_gpu.emd_torch_gpu import emd_torch

def solve_1d_linesearch_quad(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    Solve 1D quadratic line search problem: min_{0≤x≤1} ax² + bx + c
    
    Parameters
    ----------
    a, b : torch.Tensor
        Coefficients of the quadratic function
        
    Returns
    -------
    x : torch.Tensor
        Optimal step size
    """
    device = a.device
    dtype = a.dtype
    
    if a > 0:  # convex case
        minimum = torch.clamp(-b / (2.0 * a), min=0.0, max=1.0)
        return minimum
    else:  # non-convex case
        if a + b < 0:
            return torch.tensor(1.0, device=device, dtype=dtype)
        else:
            return torch.tensor(0.0, device=device, dtype=dtype)


def solve_gromov_linesearch(
    G: torch.Tensor,
    deltaG: torch.Tensor, 
    cost_G: torch.Tensor,
    C1: torch.Tensor,
    C2: torch.Tensor,
    M: torch.Tensor,
    reg: float,
    alpha_min: Optional[float] = None,
    alpha_max: Optional[float] = None,
    symmetric: bool = False,
    **kwargs
) -> Tuple[torch.Tensor, int, torch.Tensor]:
    """
    Solve linesearch for Gromov-Wasserstein problems
    
    Parameters
    ----------
    G : torch.Tensor, shape (ns, nt)
        Current transport map
    deltaG : torch.Tensor, shape (ns, nt)  
        Direction from conditional gradient
    cost_G : torch.Tensor
        Current cost value
    C1 : torch.Tensor, shape (ns, ns)
        Structure matrix source domain
    C2 : torch.Tensor, shape (nt, nt)
        Structure matrix target domain
    M : torch.Tensor, shape (ns, nt)
        Feature cost matrix
    reg : float
        Regularization parameter
    alpha_min, alpha_max : float, optional
        Bounds on step size
    symmetric : bool, optional
        Whether structures are symmetric
        
    Returns
    -------
    alpha : torch.Tensor
        Optimal step size
    fc : int  
        Number of function calls (always 1 for quadratic)
    cost_G : torch.Tensor
        Updated cost value
    """
    # Compute quadratic coefficients
    dot = torch.matmul(torch.matmul(C1, deltaG), C2.T)
    a = -reg * torch.sum(dot * deltaG)
    
    if symmetric:
        b = torch.sum(M * deltaG) - 2 * reg * torch.sum(dot * G)
    else:
        b = torch.sum(M * deltaG) - reg * (
            torch.sum(dot * G) + torch.sum(torch.matmul(torch.matmul(C1, G), C2.T) * deltaG)
        )
    
    # Solve 1D quadratic problem
    alpha = solve_1d_linesearch_quad(a, b)
    
    # Apply bounds if specified
    if alpha_min is not None or alpha_max is not None:
        alpha_min = alpha_min if alpha_min is not None else float('-inf')
        alpha_max = alpha_max if alpha_max is not None else float('inf')
        alpha = torch.clamp(alpha, min=alpha_min, max=alpha_max)
    
    # Update cost using quadratic function
    cost_G = cost_G + a * (alpha**2) + b * alpha
    
    return alpha, 1, cost_G


def line_search_armijo(
    f: Callable,
    xk: torch.Tensor,
    pk: torch.Tensor,
    gfk: torch.Tensor,
    old_fval: torch.Tensor,
    args: tuple = (),
    c1: float = 1e-4,
    alpha0: float = 0.99,
    alpha_min: float = 0.0,
    alpha_max: Optional[float] = None,
    **kwargs
) -> Tuple[torch.Tensor, int, torch.Tensor]:
    """
    Armijo line search for PyTorch tensors
    
    Parameters
    ----------
    f : Callable
        Objective function
    xk : torch.Tensor
        Current point
    pk : torch.Tensor  
        Search direction
    gfk : torch.Tensor
        Gradient at current point
    old_fval : torch.Tensor
        Function value at current point
    c1 : float
        Armijo condition parameter
    alpha0 : float
        Initial step size
    alpha_min : float
        Minimum step size
    alpha_max : float, optional
        Maximum step size
        
    Returns
    -------
    alpha : torch.Tensor
        Step size
    fc : int
        Number of function calls
    fa : torch.Tensor
        Function value at alpha
    """
    device = xk.device
    dtype = xk.dtype
    
    if alpha_max is None:
        alpha_max = float('inf')
    
    fc = 0
    alpha = torch.tensor(alpha0, device=device, dtype=dtype)
    
    # Armijo condition: f(xk + alpha*pk) <= f(xk) + c1*alpha*gfk.T*pk
    derphi0 = torch.sum(pk * gfk)  # Directional derivative
    
    # Simple Armijo backtracking
    while True:
        fc += 1
        alpha_clipped = torch.clamp(alpha, min=alpha_min, max=alpha_max)
        
        # Evaluate function at new point
        fa = f(xk + alpha_clipped * pk, *args)
        
        # Check Armijo condition
        armijo_condition = old_fval + c1 * alpha_clipped * derphi0
        
        if fa <= armijo_condition or alpha_clipped <= alpha_min:
            return alpha_clipped, fc, fa
        
        # Backtrack
        alpha = alpha * 0.5
        
        if alpha < alpha_min:
            return torch.tensor(alpha_min, device=device, dtype=dtype), fc, fa


def torch_emd_solver(a, b, M, numItermax=100000, log=False, verbose=False):
    """
    EMD solver using native PyTorch GPU implementation
    """
    # Use our native PyTorch EMD solver
    result = emd_torch(a, b, M, numItermax=numItermax, log=log)

    if log:
        return result  # Already returns tuple (T, log_dict)
    else:
        T, _ = result
        return T


def generic_conditional_gradient(
    a: torch.Tensor,
    b: torch.Tensor,
    M: torch.Tensor,
    f: Callable,
    df: Callable,
    reg1: float,
    reg2: Optional[float],
    lp_solver: Callable,
    line_search: Callable,
    G0: Optional[torch.Tensor] = None,
    numItermax: int = 200,
    stopThr: float = 1e-9,
    stopThr2: float = 1e-9,
    verbose: bool = False,
    log: bool = False,
    **kwargs
) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict]]:
    """
    Pure PyTorch implementation of POT's generic conditional gradient solver
    
    Parameters
    ----------
    a : torch.Tensor, shape (ns,)
        Source distribution
    b : torch.Tensor, shape (nt,)
        Target distribution  
    M : torch.Tensor, shape (ns, nt)
        Cost matrix
    f : Callable
        Regularization function
    df : Callable
        Gradient of regularization function
    reg1 : float
        Regularization parameter
    reg2 : float, optional
        Entropic regularization parameter
    lp_solver : Callable
        Linear program solver for direction finding
    line_search : Callable
        Line search function
    G0 : torch.Tensor, optional
        Initial guess
    numItermax : int
        Maximum number of iterations
    stopThr : float
        Relative stopping threshold
    stopThr2 : float  
        Absolute stopping threshold
    verbose : bool
        Print information
    log : bool
        Return log dictionary
        
    Returns
    -------
    G : torch.Tensor
        Optimal transport plan
    log : dict, optional
        Log dictionary if log=True
    """
    device = a.device
    dtype = a.dtype
    
    loop = True
    
    if log:
        log_dict = {"loss": []}
    
    # Initialize transport plan
    if G0 is None:
        G = torch.outer(a, b)
    else:
        G = G0.clone()
    
    # Define cost function
    if reg2 is None:
        def cost(G_):
            return torch.sum(M * G_) + reg1 * f(G_)
    else:
        def cost(G_):
            # Add small epsilon to avoid log(0)
            epsilon = 1e-16
            G_safe = torch.clamp(G_, min=epsilon)
            return torch.sum(M * G_) + reg1 * f(G_) + reg2 * torch.sum(G_safe * torch.log(G_safe))
    
    cost_G = cost(G)
    if log:
        log_dict["loss"].append(cost_G.item())
    
    df_G = None
    it = 0
    
    if verbose:
        print(f"{'It.':<5s}|{'Loss':<12s}|{'Relative loss':<13s}|{'Absolute loss':<13s}")
        print("-" * 48)
        print(f"{it:<5d}|{cost_G.item():<12.4e}|{'0.0000e+00':<13s}|{'0.0000e+00':<13s}")
    
    while loop:
        it += 1
        old_cost_G = cost_G
        
        # Problem linearization  
        if df_G is None:
            df_G = df(G)
        
        Mi = M + reg1 * df_G
        
        if reg2 is not None:
            epsilon = 1e-16
            G_safe = torch.clamp(G, min=epsilon)
            Mi = Mi + reg2 * (1 + torch.log(G_safe))
        
        # Solve linear program
        result = lp_solver(a, b, Mi, **kwargs)
        if isinstance(result, tuple):
            Gc, innerlog_ = result
        else:
            Gc = result
            innerlog_ = {}
        
        # Line search
        deltaG = Gc - G
        
        res_line_search = line_search(cost, G, deltaG, Mi, cost_G, df_G, **kwargs)
        
        if len(res_line_search) == 3:
            # Line search doesn't update gradient
            alpha, fc, cost_G = res_line_search
            df_G = None
        else:
            # Line search updates gradient directly
            alpha, fc, cost_G, df_G = res_line_search
        
        # Update solution
        G = G + alpha * deltaG
        
        # Test convergence
        if it >= numItermax:
            loop = False
        
        abs_delta_cost_G = torch.abs(cost_G - old_cost_G)
        relative_delta_cost_G = abs_delta_cost_G / torch.abs(cost_G) if cost_G != 0.0 else float('nan')
        
        if relative_delta_cost_G < stopThr or abs_delta_cost_G < stopThr2:
            loop = False
        
        if log:
            log_dict["loss"].append(cost_G.item())
        
        if verbose:
            if it % 20 == 0:
                print(f"{'It.':<5s}|{'Loss':<12s}|{'Relative loss':<13s}|{'Absolute loss':<13s}")
                print("-" * 48)
            print(f"{it:<5d}|{cost_G.item():<12.4e}|{relative_delta_cost_G.item():<13.4e}|{abs_delta_cost_G.item():<13.4e}")
    
    if log:
        if 'innerlog_' in locals():
            log_dict.update(innerlog_)
        return G, log_dict
    else:
        return G


def torch_cg(
    a: torch.Tensor,
    b: torch.Tensor,
    M: torch.Tensor,
    reg: float,
    f: Callable,
    df: Callable,
    G0: Optional[torch.Tensor] = None,
    line_search: Optional[Callable] = None,
    numItermax: int = 200,
    numItermaxEmd: int = 100000,
    stopThr: float = 1e-9,
    stopThr2: float = 1e-9,
    verbose: bool = False,
    log: bool = False,
    **kwargs
) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict]]:
    """
    Pure PyTorch implementation of POT's conditional gradient solver
    
    Parameters
    ----------
    a : torch.Tensor, shape (ns,)
        Source distribution
    b : torch.Tensor, shape (nt,)
        Target distribution
    M : torch.Tensor, shape (ns, nt)
        Cost matrix
    reg : float
        Regularization parameter
    f : Callable
        Regularization function
    df : Callable
        Gradient of regularization function
    G0 : torch.Tensor, optional
        Initial guess
    line_search : Callable, optional
        Line search function
    numItermax : int
        Maximum iterations
    numItermaxEmd : int
        Maximum iterations for EMD
    stopThr : float
        Relative stopping threshold
    stopThr2 : float
        Absolute stopping threshold
    verbose : bool
        Print information
    log : bool
        Return log dictionary
        
    Returns
    -------
    G : torch.Tensor
        Optimal transport plan
    log : dict, optional
        Log dictionary if log=True
    """
    if line_search is None:
        def line_search_fn(cost, G, deltaG, Mi, cost_G, df_G, **kwargs):
            return line_search_armijo(cost, G, deltaG, df_G, cost_G, **kwargs)
        line_search = line_search_fn
    
    def lp_solver(a, b, M, **kwargs):
        return torch_emd_solver(a, b, M, **kwargs)
    
    return generic_conditional_gradient(
        a, b, M, f, df, reg, None, lp_solver, line_search,
        G0=G0, numItermax=numItermax, stopThr=stopThr, stopThr2=stopThr2,
        verbose=verbose, log=log, **kwargs
    )
