# -*- coding: utf-8 -*-
"""
POT GPU - Pure PyTorch implementation of Fused Gromov-Wasserstein
Exact reproduction of POT's algorithms using native PyTorch operations
"""

import torch
from typing import Optional, Union, Tuple, Dict
from .fused_gromov_pytorch import (
    fused_gromov_wasserstein_torch,
    fused_gromov_wasserstein2_torch,
    gromov_wasserstein_torch,
    gromov_wasserstein2_torch
)


def fused_gromov_wasserstein(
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
    Computes the FGW transport between two graphs using pure PyTorch
    
    This function reproduces exactly POT's fused_gromov_wasserstein behavior
    but using native PyTorch operations for GPU acceleration.
    
    Parameters
    ----------
    M : torch.Tensor, shape (ns, nt)
        Feature cost matrix between samples
    C1 : torch.Tensor, shape (ns, ns)
        Metric cost matrix in the source space
    C2 : torch.Tensor, shape (nt, nt)
        Metric cost matrix in the target space
    p : torch.Tensor, shape (ns,)
        Distribution in the source space
    q : torch.Tensor, shape (nt,)
        Distribution in the target space
    loss_fun : str, optional
        Loss function used for the regularization.
        Currently only 'square_loss' is supported.
    alpha : float, optional
        Trade-off parameter (0 ≤ α ≤ 1)
        When α=0: pure Gromov-Wasserstein
        When α=1: pure Wasserstein  
    armijo : bool, optional
        Use Armijo linesearch instead of exact quadratic line search
    G0 : torch.Tensor, shape (ns, nt), optional
        Initial guess for the transport matrix
    log : bool, optional
        Record log if True
    numItermax : int, optional
        Maximum number of iterations
    stopThr : float, optional
        Stop threshold on relative loss decrease
    verbose : bool, optional
        Print information along iterations
        
    Returns
    -------
    T : torch.Tensor, shape (ns, nt)
        Optimal transportation matrix for the given parameters
    log : dict, optional
        Log dictionary returned only if log==True
        
    Examples
    --------
    >>> # Load test matrices
    >>> data = torch.load('fgw_matrices.pt')
    >>> M, C1, C2, p, q = data['M'], data['C1'], data['C2'], data['p'], data['q']
    >>> # Compute FGW transport plan
    >>> T = fused_gromov_wasserstein(M, C1, C2, p, q, alpha=0.1)
    >>> print(f"Transport plan shape: {T.shape}")
    """
    return fused_gromov_wasserstein_torch(
        M, C1, C2, p, q, loss_fun=loss_fun, alpha=alpha,
        armijo=armijo, G0=G0, log=log, numItermax=numItermax,
        stopThr=stopThr, verbose=verbose, **kwargs
    )


def fused_gromov_wasserstein2(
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
    Computes the FGW distance between two graphs using pure PyTorch
    
    This function reproduces exactly POT's fused_gromov_wasserstein2 behavior
    but using native PyTorch operations for GPU acceleration.
    
    Parameters
    ----------
    M : torch.Tensor, shape (ns, nt)
        Feature cost matrix between samples
    C1 : torch.Tensor, shape (ns, ns)  
        Metric cost matrix in the source space
    C2 : torch.Tensor, shape (nt, nt)
        Metric cost matrix in the target space
    p : torch.Tensor, shape (ns,)
        Distribution in the source space
    q : torch.Tensor, shape (nt,)
        Distribution in the target space
    loss_fun : str, optional
        Loss function used for the regularization.
        Currently only 'square_loss' is supported.
    alpha : float, optional
        Trade-off parameter (0 ≤ α ≤ 1)
        When α=0: pure Gromov-Wasserstein distance
        When α=1: pure Wasserstein distance
    armijo : bool, optional
        Use Armijo linesearch instead of exact quadratic line search
    G0 : torch.Tensor, shape (ns, nt), optional
        Initial guess for the transport matrix
    log : bool, optional
        Record log if True
    numItermax : int, optional
        Maximum number of iterations
    stopThr : float, optional
        Stop threshold on relative loss decrease
    verbose : bool, optional
        Print information along iterations
        
    Returns
    -------
    fgw_dist : torch.Tensor
        Fused Gromov-Wasserstein distance
    log : dict, optional
        Log dictionary returned only if log==True
        
    Examples
    --------
    >>> # Load test matrices
    >>> data = torch.load('fgw_matrices.pt')
    >>> M, C1, C2, p, q = data['M'], data['C1'], data['C2'], data['p'], data['q']
    >>> # Compute FGW distance
    >>> dist = fused_gromov_wasserstein2(M, C1, C2, p, q, alpha=0.1)
    >>> print(f"FGW distance: {dist:.8f}")
    """
    return fused_gromov_wasserstein2_torch(
        M, C1, C2, p, q, loss_fun=loss_fun, alpha=alpha,
        armijo=armijo, G0=G0, log=log, numItermax=numItermax,
        stopThr=stopThr, verbose=verbose, **kwargs
    )


def gromov_wasserstein(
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
    Computes the GW transport between two graphs using pure PyTorch
    
    This is equivalent to fused_gromov_wasserstein with alpha=0.
    
    Parameters
    ----------
    C1 : torch.Tensor, shape (ns, ns)
        Metric cost matrix in the source space
    C2 : torch.Tensor, shape (nt, nt)
        Metric cost matrix in the target space
    p : torch.Tensor, shape (ns,)
        Distribution in the source space
    q : torch.Tensor, shape (nt,)
        Distribution in the target space
    loss_fun : str, optional
        Loss function used for the regularization
    armijo : bool, optional
        Use Armijo linesearch
    G0 : torch.Tensor, optional
        Initial guess
    log : bool, optional
        Record log if True
    numItermax : int, optional
        Maximum number of iterations
    stopThr : float, optional
        Stop threshold
    verbose : bool, optional
        Print information
        
    Returns
    -------
    T : torch.Tensor, shape (ns, nt)
        Optimal transportation matrix
    log : dict, optional
        Log dictionary if log==True
    """
    return gromov_wasserstein_torch(
        C1, C2, p, q, loss_fun=loss_fun, armijo=armijo,
        G0=G0, log=log, numItermax=numItermax, stopThr=stopThr,
        verbose=verbose, **kwargs
    )


def gromov_wasserstein2(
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
    Computes the GW distance between two graphs using pure PyTorch
    
    This is equivalent to fused_gromov_wasserstein2 with alpha=0.
    
    Parameters
    ----------
    C1 : torch.Tensor, shape (ns, ns)
        Metric cost matrix in the source space
    C2 : torch.Tensor, shape (nt, nt)
        Metric cost matrix in the target space
    p : torch.Tensor, shape (ns,)
        Distribution in the source space
    q : torch.Tensor, shape (nt,)
        Distribution in the target space
    loss_fun : str, optional
        Loss function used for the regularization
    armijo : bool, optional
        Use Armijo linesearch
    G0 : torch.Tensor, optional
        Initial guess
    log : bool, optional
        Record log if True
    numItermax : int, optional
        Maximum number of iterations
    stopThr : float, optional
        Stop threshold
    verbose : bool, optional
        Print information
        
    Returns
    -------
    gw_dist : torch.Tensor
        Gromov-Wasserstein distance
    log : dict, optional
        Log dictionary if log==True
    """
    return gromov_wasserstein2_torch(
        C1, C2, p, q, loss_fun=loss_fun, armijo=armijo,
        G0=G0, log=log, numItermax=numItermax, stopThr=stopThr,
        verbose=verbose, **kwargs
    )
