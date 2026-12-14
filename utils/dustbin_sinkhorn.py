import torch


def log_sinkhorn_iterations(Z: torch.Tensor, log_mu: torch.Tensor, log_nu: torch.Tensor, iters: int) -> torch.Tensor:
    """Perform Sinkhorn Normalization in Log-space for stability"""
    u, v = torch.zeros_like(log_mu), torch.zeros_like(log_nu)
    for _ in range(iters):
        u = log_mu - torch.logsumexp(Z + v.unsqueeze(1), dim=2)
        v = log_nu - torch.logsumexp(Z + u.unsqueeze(2), dim=1)
    return Z + u.unsqueeze(2) + v.unsqueeze(1)

def log_optimal_transport_dust(scores: torch.Tensor, iters: int, device) -> torch.Tensor:
    """Perform Differentiable Optimal Transport in Log-space for stability"""
    # scores = alpha * scores
    b, m, n = scores.shape
    one = scores.new_tensor(1)
    ms, ns = (m * one).to(scores), (n * one).to(scores)
    
    alpha = torch.tensor(3)
    bins0 = alpha.expand(b, m, 1)
    bins1 = alpha.expand(b, 1, n)
    alpha = alpha.expand(b, 1, 1)

    couplings = torch.cat([torch.cat([scores, bins0], -1),
                           torch.cat([bins1, alpha], -1)], 1)
    norm = (ms+ns).log()
    log_mu = torch.cat([norm.expand(m), ns.log()[None] + norm])
    log_nu = torch.cat([norm.expand(n), ms.log()[None] + norm])
    log_mu, log_nu = log_mu[None].expand(b, -1), log_nu[None].expand(b, -1)

    # log_mu = -torch.tensor(m).to(scores).log().expand([m]).expand(b, -1)
    # log_nu = -torch.tensor(n).to(scores).log().expand([n]).expand(b, -1)

    log_mu, log_nu = log_mu.to(device), log_nu.to(device)

    Z = log_sinkhorn_iterations(couplings, log_mu, log_nu, iters)
    # norm = -ns.log()
    Z = Z - norm  # multiply probabilities by M+N
    return Z