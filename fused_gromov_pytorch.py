# -*- coding: utf-8 -*-
"""
Pure PyTorch implementation of Fused Gromov-Wasserstein
Reproduces exactly POT's behavior using PyTorch conditional gradient solver
"""

import torch
from typing import Optional, Union, Tuple, Dict
from .torch_cg_solver import (
    torch_cg, 
    solve_gromov_linesearch,
    generic_conditional_gradient,
    torch_emd_solver
)


def _transform_matrix(C1: torch.Tensor, C2: torch.Tensor, loss_fun: str = 'square_loss') -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Transform structure matrices according to POT's exact implementation
    
    For square_loss: L(a, b) = |a - b|^2 = f1(a) + f2(b) - h1(a) * h2(b)
    with: f1(a) = a^2, f2(b) = b^2, h1(a) = a, h2(b) = 2*b
    """
    if loss_fun == 'square_loss':
        fC1 = C1**2
        fC2 = C2**2
        hC1 = C1
        hC2 = 2 * C2
    else:
        raise ValueError(f"Unknown loss_fun: {loss_fun}")
    
    return fC1, fC2, hC1, hC2


def init_matrix(C1: torch.Tensor, C2: torch.Tensor, p: torch.Tensor, q: torch.Tensor, 
                loss_fun: str = 'square_loss') -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Initialize matrices for Gromov-Wasserstein computation following POT's exact implementation
    
    Parameters
    ----------
    C1 : torch.Tensor, shape (ns, ns)
        Structure matrix in source domain
    C2 : torch.Tensor, shape (nt, nt)  
        Structure matrix in target domain
    p : torch.Tensor, shape (ns,)
        Source distribution
    q : torch.Tensor, shape (nt,)
        Target distribution
    loss_fun : str
        Loss function ('square_loss')
        
    Returns
    -------
    constC : torch.Tensor, shape (ns, nt)
        Constant matrix
    hC1 : torch.Tensor, shape (ns, ns)
        Transformed C1
    hC2 : torch.Tensor, shape (nt, nt)
        Transformed C2
    """
    fC1, fC2, hC1, hC2 = _transform_matrix(C1, C2, loss_fun)
    
    # constC1 = fC1 @ p.reshape(-1, 1) @ ones(1, len(q))
    constC1 = torch.matmul(
        torch.matmul(fC1, p.reshape(-1, 1)), 
        torch.ones(1, len(q), device=C1.device, dtype=C1.dtype)
    )
    
    # constC2 = ones(len(p), 1) @ q.reshape(1, -1) @ fC2.T
    constC2 = torch.matmul(
        torch.ones(len(p), 1, device=C1.device, dtype=C1.dtype),
        torch.matmul(q.reshape(1, -1), fC2.T)
    )
    
    constC = constC1 + constC2
    
    return constC, hC1, hC2


def tensor_product(constC: torch.Tensor, hC1: torch.Tensor, hC2: torch.Tensor, T: torch.Tensor) -> torch.Tensor:
    """
    Compute tensor product for Gromov-Wasserstein gradient following POT's exact implementation
    
    Parameters
    ----------
    constC : torch.Tensor, shape (ns, nt)
        Constant term
    hC1 : torch.Tensor, shape (ns, ns)
        Transformed structure matrix C1
    hC2 : torch.Tensor, shape (nt, nt)
        Transformed structure matrix C2  
    T : torch.Tensor, shape (ns, nt)
        Transport plan
        
    Returns
    -------
    tens : torch.Tensor, shape (ns, nt)
        Tensor product result following POT's formulation
    """
    # POT formula: tens = constC - hC1 @ T @ hC2.T
    A = -torch.matmul(torch.matmul(hC1, T), hC2.T)
    tens = constC + A
    return tens


def gw_loss(constC: torch.Tensor, hC1: torch.Tensor, hC2: torch.Tensor, T: torch.Tensor) -> torch.Tensor:
    """
    Compute Gromov-Wasserstein loss following POT's exact implementation
    """
    tens = tensor_product(constC, hC1, hC2, T)
    return torch.sum(tens * T)


def gw_grad(constC: torch.Tensor, hC1: torch.Tensor, hC2: torch.Tensor, T: torch.Tensor) -> torch.Tensor:
    """
    Compute gradient of Gromov-Wasserstein loss following POT's exact implementation
    """
    return 2 * tensor_product(constC, hC1, hC2, T)


def fused_gromov_wasserstein_torch(
    M: torch.Tensor,
    C1: torch.Tensor, 
    C2: torch.Tensor,
    p: torch.Tensor,
    q: torch.Tensor,
    loss_fun: str = 'square_loss',
    alpha: float = 0.5,
    armijo: bool = False,
    G0: Optional[torch.Tensor] = None,
    log: bool = False,
    numItermax: int = 200,
    stopThr: float = 1e-9,
    verbose: bool = False,
    **kwargs
) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict]]:
    """
    Pure PyTorch implementation of Fused Gromov-Wasserstein
    
    Parameters
    ----------
    M : torch.Tensor, shape (ns, nt)
        Feature cost matrix
    C1 : torch.Tensor, shape (ns, ns)
        Structure matrix in source domain
    C2 : torch.Tensor, shape (nt, nt)
        Structure matrix in target domain
    p : torch.Tensor, shape (ns,)
        Source distribution
    q : torch.Tensor, shape (nt,)
        Target distribution
    loss_fun : str
        Loss function
    alpha : float
        Trade-off parameter (0=GW, 1=Wasserstein)
    armijo : bool
        Use Armijo line search
    G0 : torch.Tensor, optional
        Initial transport plan
    log : bool
        Return log
    numItermax : int
        Maximum iterations
    stopThr : float
        Stopping threshold
    verbose : bool
        Print information
        
    Returns
    -------
    T : torch.Tensor
        Optimal transport plan
    log : dict, optional
        Log dictionary if log=True
    """
    device = M.device
    dtype = M.dtype
    
    # Initialize transformed matrices following POT's exact implementation
    constC, hC1, hC2 = init_matrix(C1, C2, p, q, loss_fun)
    
    # Define regularization function and gradient
    def f(G):
        return gw_loss(constC, hC1, hC2, G)
    
    def df(G):
        return gw_grad(constC, hC1, hC2, G)
    
    if armijo:
        # Use Armijo line search (generic)
        line_search = None  # Will use default Armijo
    else:
        # Use specialized Gromov line search (quadratic)
        def line_search(cost, G, deltaG, Mi, cost_G, df_G, **kwargs):
            return solve_gromov_linesearch(
                G, deltaG, cost_G, hC1, hC2, (1 - alpha) * M, alpha, 
                symmetric=False, **kwargs
            )
    
    # EMD solver for linear subproblems  
    def lp_solver(a, b, Mi, **kwargs):
        # Filter out FGW-specific kwargs that EMD doesn't accept
        emd_kwargs = {k: v for k, v in kwargs.items() 
                     if k in ['numItermax', 'log', 'verbose']}
        return torch_emd_solver(a, b, Mi, **emd_kwargs)
    
    # Cost function: (1-alpha) * Wasserstein + alpha * Gromov-Wasserstein (POT formulation)
    def cost_fun(G):
        return (1 - alpha) * torch.sum(M * G) + alpha * f(G)
    
    # Gradient function
    def df_fun(G):
        return (1 - alpha) * M + alpha * df(G)
    
    # Solve using conditional gradient
    result = generic_conditional_gradient(
        p, q, (1 - alpha) * M, f, df, alpha, None,
        lp_solver, line_search, G0=G0,
        numItermax=numItermax, stopThr=stopThr, stopThr2=stopThr,
        verbose=verbose, log=log, **kwargs
    )
    
    return result


def fused_gromov_wasserstein2_torch(
    M: torch.Tensor,
    C1: torch.Tensor,
    C2: torch.Tensor, 
    p: torch.Tensor,
    q: torch.Tensor,
    loss_fun: str = 'square_loss',
    alpha: float = 0.5,
    armijo: bool = False,
    G0: Optional[torch.Tensor] = None,
    log: bool = False,
    numItermax: int = 200,
    stopThr: float = 1e-9,
    verbose: bool = False,
    **kwargs
) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict]]:
    """
    Compute Fused Gromov-Wasserstein distance
    
    Returns the FGW distance instead of the transport plan
    """
    # Get optimal transport plan
    if log:
        T, log_dict = fused_gromov_wasserstein_torch(
            M, C1, C2, p, q, loss_fun=loss_fun, alpha=alpha,
            armijo=armijo, G0=G0, log=True, numItermax=numItermax,
            stopThr=stopThr, verbose=verbose, **kwargs
        )
    else:
        T = fused_gromov_wasserstein_torch(
            M, C1, C2, p, q, loss_fun=loss_fun, alpha=alpha,
            armijo=armijo, G0=G0, log=False, numItermax=numItermax,
            stopThr=stopThr, verbose=verbose, **kwargs
        )
    
    # Compute FGW distance
    constC, hC1, hC2 = init_matrix(C1, C2, p, q, loss_fun)
    
    # Distance = (1-alpha) * <M, T> + alpha * GW_loss(T) (POT formulation)
    wasserstein_cost = torch.sum(M * T)
    gw_cost = gw_loss(constC, hC1, hC2, T)
    fgw_dist = (1 - alpha) * wasserstein_cost + alpha * gw_cost
    
    if log:
        log_dict['fgw_dist'] = fgw_dist.item()
        return fgw_dist, log_dict
    else:
        return fgw_dist


def gromov_wasserstein_torch(
    C1: torch.Tensor,
    C2: torch.Tensor,
    p: torch.Tensor,
    q: torch.Tensor,
    loss_fun: str = 'square_loss',
    armijo: bool = False,
    G0: Optional[torch.Tensor] = None,
    log: bool = False,
    numItermax: int = 200,
    stopThr: float = 1e-9,
    verbose: bool = False,
    **kwargs
) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict]]:
    """
    Pure PyTorch Gromov-Wasserstein (FGW with alpha=0)
    """
    ns, nt = len(p), len(q)
    M = torch.zeros(ns, nt, device=C1.device, dtype=C1.dtype)
    
    return fused_gromov_wasserstein_torch(
        M, C1, C2, p, q, loss_fun=loss_fun, alpha=0.0,
        armijo=armijo, G0=G0, log=log, numItermax=numItermax,
        stopThr=stopThr, verbose=verbose, **kwargs
    )


def gromov_wasserstein2_torch(
    C1: torch.Tensor,
    C2: torch.Tensor,
    p: torch.Tensor,
    q: torch.Tensor,
    loss_fun: str = 'square_loss',
    armijo: bool = False,
    G0: Optional[torch.Tensor] = None,
    log: bool = False,
    numItermax: int = 200,
    stopThr: float = 1e-9,
    verbose: bool = False,
    **kwargs
) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict]]:
    """
    Pure PyTorch Gromov-Wasserstein distance (FGW2 with alpha=0)
    """
    ns, nt = len(p), len(q)
    M = torch.zeros(ns, nt, device=C1.device, dtype=C1.dtype)
    
    return fused_gromov_wasserstein2_torch(
        M, C1, C2, p, q, loss_fun=loss_fun, alpha=0.0,
        armijo=armijo, G0=G0, log=log, numItermax=numItermax,
        stopThr=stopThr, verbose=verbose, **kwargs
    )
