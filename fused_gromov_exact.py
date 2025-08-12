"""
Fused Gromov-Wasserstein algorithms for PyTorch GPU acceleration.
Exact implementation matching POT library behavior.
"""

import torch
import numpy as np

# Import POT for EMD subproblems
try:
    import ot
    POT_AVAILABLE = True
except ImportError:
    POT_AVAILABLE = False
    print("Warning: POT not available. Some functions may not work.")


def _transform_matrix_pytorch(C1, C2, loss_fun='square_loss'):
    """
    Transform matrices for square loss as in POT.
    """
    if loss_fun == 'square_loss':
        # f1(a) = a^2, f2(b) = b^2
        # h1(a) = a, h2(b) = 2b
        fC1 = C1 ** 2
        fC2 = C2 ** 2  
        hC1 = C1
        hC2 = 2 * C2
    else:
        raise ValueError(f"Loss function {loss_fun} not supported")
    
    return fC1, fC2, hC1, hC2


def init_matrix_pytorch(C1, C2, p, q, loss_fun='square_loss'):
    """
    Exact implementation of POT init_matrix in PyTorch.
    """
    fC1, fC2, hC1, hC2 = _transform_matrix_pytorch(C1, C2, loss_fun)
    
    # constC1 = fC1 @ p.reshape(-1, 1) @ ones(1, len(q))
    constC1 = torch.mm(
        torch.mm(fC1, p.reshape(-1, 1)), 
        torch.ones((1, len(q)), dtype=p.dtype, device=p.device)
    )
    
    # constC2 = ones(len(p), 1) @ q.reshape(1, -1) @ fC2.T  
    constC2 = torch.mm(
        torch.ones((len(p), 1), dtype=p.dtype, device=p.device),
        torch.mm(q.reshape(1, -1), fC2.T)
    )
    
    constC = constC1 + constC2
    
    return constC, hC1, hC2


def tensor_product_pytorch(constC, hC1, hC2, T):
    """
    Exact implementation of POT tensor_product in PyTorch.
    """
    A = -torch.mm(torch.mm(hC1, T), hC2.T)
    tens = constC + A
    return tens


def gwloss_pytorch(constC, hC1, hC2, T):
    """
    Exact implementation of POT gwloss in PyTorch.
    """
    tens = tensor_product_pytorch(constC, hC1, hC2, T)
    return torch.sum(tens * T)


def gwggrad_pytorch(constC, hC1, hC2, T):
    """
    Exact implementation of POT gwggrad in PyTorch.
    """
    # Gradient is 2 * tensor_product according to POT
    return 2 * tensor_product_pytorch(constC, hC1, hC2, T)


def emd_pytorch(a, b, M):
    """
    EMD solver using POT (temporary conversion to numpy).
    """
    if not POT_AVAILABLE:
        raise ImportError("POT library required for EMD subproblems")
    
    # Convert to numpy for POT
    M_np = M.detach().cpu().numpy()
    a_np = a.detach().cpu().numpy()
    b_np = b.detach().cpu().numpy()
    
    # Solve with POT
    T_np = ot.emd(a_np, b_np, M_np)
    
    # Return as PyTorch
    return torch.from_numpy(T_np).to(M.device).type(M.dtype)


def solve_gromov_linesearch_pytorch(G, deltaG, cost_G, hC1, hC2, M=None, reg=1.0):
    """
    Exact line search for Gromov-Wasserstein as in POT.
    """
    # Compute coefficients of quadratic form
    # f(alpha) = a * alpha^2 + b * alpha + c
    
    # a = reg * <deltaG, hC1 @ deltaG @ hC2.T>  
    a = reg * torch.sum(deltaG * torch.mm(torch.mm(hC1, deltaG), hC2.T))
    
    # b = 2 * reg * <deltaG, hC1 @ G @ hC2.T>
    b = 2 * reg * torch.sum(deltaG * torch.mm(torch.mm(hC1, G), hC2.T))
    
    # Add linear term if M is provided
    if M is not None:
        b += torch.sum(deltaG * M)
    
    # Solve for optimal alpha
    if torch.abs(a) > 1e-12:
        alpha = -b / (2 * a)
        alpha = torch.clamp(alpha, 0, 1)
    else:
        # Linear case
        alpha = torch.tensor(1.0 if b < 0 else 0.0, device=G.device, dtype=G.dtype)
    
    return alpha.item()


def fused_gromov_wasserstein(M, C1, C2, p, q, loss_fun='square_loss', alpha=0.5,
                           G0=None, log=False, max_iter=1000, tol_rel=1e-9, tol_abs=1e-9,
                           verbose=False):
    """
    Exact PyTorch implementation of Fused Gromov-Wasserstein following POT.
    
    Solves the optimization problem:
    min_T  (1-α)⟨T,M⟩ + α⟨L(C1,C2) ⊗ T, T⟩
    s.t.   T1 = p, T^T1 = q, T ≥ 0
    
    Parameters
    ----------
    M : torch.Tensor, shape (ns, nt)
        Metric cost matrix between features across domains
    C1 : torch.Tensor, shape (ns, ns)
        Metric cost matrix in the source space
    C2 : torch.Tensor, shape (nt, nt)
        Metric cost matrix in the target space
    p : torch.Tensor, shape (ns,)
        Distribution in the source space
    q : torch.Tensor, shape (nt,)
        Distribution in the target space
    loss_fun : str
        Loss function ('square_loss')
    alpha : float
        Trade-off parameter (0 <= alpha <= 1)
    G0 : torch.Tensor, optional
        Initial transport plan
    log : bool
        Whether to return log information
    max_iter : int
        Maximum number of iterations
    tol_rel : float
        Relative tolerance for convergence
    tol_abs : float
        Absolute tolerance for convergence
    verbose : bool
        Whether to print progress
        
    Returns
    -------
    T : torch.Tensor, shape (ns, nt)
        Optimal transport plan
    log : dict (if log=True)
        Log dictionary with loss evolution and convergence info
    """
    device = M.device
    dtype = M.dtype
    
    # Handle special cases
    if alpha == 0.0:
        # Classic optimal transport
        T = emd_pytorch(p, q, M)
        if log:
            loss = torch.sum(M * T).item()
            return T, {'loss': [loss], 'niter': 1, 'fgw_dist': loss}
        return T
    
    elif alpha == 1.0:
        # Pure Gromov-Wasserstein - continue with general algorithm
        pass
    
    # General case: Fused Gromov-Wasserstein
    # Initialize matrices
    constC, hC1, hC2 = init_matrix_pytorch(C1, C2, p, q, loss_fun)
    
    # Initialization
    if G0 is None:
        G = torch.outer(p, q)
    else:
        G = G0.clone()
    
    # Tracking variables
    loop = 0
    losses = []
    
    if verbose:
        print("It.  |Loss        |Relative loss|Absolute loss")
        print("------------------------------------------------")
    
    # Main loop
    while loop < max_iter:
        old_G = G.clone()
        
        # Compute current cost
        gw_loss = gwloss_pytorch(constC, hC1, hC2, G)
        lin_loss = torch.sum(M * G)
        current_loss = alpha * gw_loss + (1 - alpha) * lin_loss
        losses.append(current_loss.item())
        
        # Compute gradient
        gw_grad = gwggrad_pytorch(constC, hC1, hC2, G)
        Mi = alpha * gw_grad + (1 - alpha) * M
        
        # Solve linear subproblem (EMD)
        Gc = emd_pytorch(p, q, Mi)
        
        deltaG = Gc - G
        
        # Stopping criterion on duality gap
        gap = torch.sum(deltaG * Mi)
        
        # Display
        if verbose:
            rel_loss = 0.0 if loop == 0 else abs(losses[-1] - losses[-2]) / abs(losses[-2]) if losses[-2] != 0 else 0.0
            abs_loss = 0.0 if loop == 0 else abs(losses[-1] - losses[-2])
            print(f"{loop:5d}|{current_loss:.6e}|{rel_loss:.6e}|{abs_loss:.6e}")
        
        # Stopping criterion - gap must be positive and small for convergence
        if gap >= 0 and gap <= tol_rel:
            if verbose:
                print(f"Convergence: gap = {gap:.2e} <= {tol_rel:.2e}")
            break
        
        # Line search
        alpha_step = solve_gromov_linesearch_pytorch(G, deltaG, current_loss.item(), hC1, hC2, 
                                                   M=(1-alpha)*M, reg=alpha)
        
        # Update
        G = G + alpha_step * deltaG
        
        loop += 1
        
        # Stopping criterion on absolute variation
        if loop > 1:
            abs_change = torch.norm(G - old_G)
            if abs_change <= tol_abs:
                if verbose:
                    print(f"Convergence: absolute change = {abs_change:.2e} <= {tol_abs:.2e}")
                break
    
    # Final computation
    gw_loss_final = gwloss_pytorch(constC, hC1, hC2, G)
    lin_loss_final = torch.sum(M * G)
    fused_loss_final = alpha * gw_loss_final + (1 - alpha) * lin_loss_final
    
    if log:
        log_dict = {
            'loss': losses,
            'niter': loop,
            'fgw_dist': fused_loss_final.item()
        }
        return G, log_dict
    else:
        return G


def fused_gromov_wasserstein2(M, C1, C2, p, q, loss_fun='square_loss', alpha=0.5,
                             G0=None, max_iter=1000, tol_rel=1e-9, tol_abs=1e-9, verbose=False):
    """
    Compute only the Fused Gromov-Wasserstein distance.
    
    Returns
    -------
    fgw_distance : float
        The Fused Gromov-Wasserstein distance
    """
    _, log_dict = fused_gromov_wasserstein(M, C1, C2, p, q, loss_fun, alpha,
                                         G0, True, max_iter, tol_rel, tol_abs, verbose)
    return log_dict['fgw_dist']


# Compatibility aliases
def gromov_wasserstein(C1, C2, p, q, loss_fun='square_loss', G0=None, log=False, 
                      max_iter=1000, tol_rel=1e-9, tol_abs=1e-9, verbose=False):
    """
    Pure Gromov-Wasserstein (alpha=1.0).
    """
    M = torch.zeros((len(p), len(q)), device=p.device, dtype=p.dtype)
    return fused_gromov_wasserstein(M, C1, C2, p, q, loss_fun=loss_fun, alpha=1.0,
                                  G0=G0, log=log, max_iter=max_iter, tol_rel=tol_rel, tol_abs=tol_abs, verbose=verbose)


def gromov_wasserstein2(C1, C2, p, q, loss_fun='square_loss', G0=None,
                       max_iter=1000, tol_rel=1e-9, tol_abs=1e-9, verbose=False):
    """
    Pure Gromov-Wasserstein distance (alpha=1.0).
    """
    M = torch.zeros((len(p), len(q)), device=p.device, dtype=p.dtype)
    return fused_gromov_wasserstein2(M, C1, C2, p, q, loss_fun=loss_fun, alpha=1.0,
                                   G0=G0, max_iter=max_iter, tol_rel=tol_rel, tol_abs=tol_abs, verbose=verbose)
