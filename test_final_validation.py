"""
Test final de validation de la bibliothèque pot_gpu avec implémentation exacte.
"""

import torch
import numpy as np
import time

# Import pot_gpu
import sys
sys.path.append('/home/erinda/CGI/POT_GPU')
import pot_gpu

# Import POT pour comparaison
try:
    import ot
    print(f"✅ POT available (version {ot.__version__})")
except ImportError:
    print("❌ POT not available")
    exit(1)


def test_pot_gpu_library():
    """
    Test complet de la bibliothèque pot_gpu vs POT.
    """
    print("\n" + "="*80)
    print("🚀 VALIDATION FINALE DE LA BIBLIOTHÈQUE POT_GPU")
    print("="*80)
    
    # Configuration du test
    n1, n2 = 8, 10
    np.random.seed(42)
    torch.manual_seed(42)
    
    # Données de test
    a = np.random.rand(n1)
    a = a / a.sum()
    b = np.random.rand(n2)
    b = b / b.sum()
    
    C1 = np.random.rand(n1, n1)
    C1 = (C1 + C1.T) / 2
    
    C2 = np.random.rand(n2, n2)
    C2 = (C2 + C2.T) / 2
    
    M = np.random.rand(n1, n2)
    
    print(f"📊 Données: M{M.shape}, C1{C1.shape}, C2{C2.shape}")
    
    # Conversion PyTorch
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dtype = torch.float64
    print(f"🖥️  Device: {device}")
    
    M_torch = torch.from_numpy(M).to(device).type(dtype)
    C1_torch = torch.from_numpy(C1).to(device).type(dtype)
    C2_torch = torch.from_numpy(C2).to(device).type(dtype)
    a_torch = torch.from_numpy(a).to(device).type(dtype)
    b_torch = torch.from_numpy(b).to(device).type(dtype)
    
    # Tests pour différents alpha
    test_cases = [
        (0.0, "Transport Optimal Classique"),
        (0.5, "Fused Gromov-Wasserstein"),
        (1.0, "Gromov-Wasserstein Pur")
    ]
    
    results = []
    
    for alpha, description in test_cases:
        print(f"\n📋 Test: {description} (α = {alpha})")
        print("-" * 60)
        
        # POT original
        start_time = time.time()
        if alpha == 1.0:
            T_pot, log_pot = ot.gromov.gromov_wasserstein(C1, C2, a, b, 'square_loss', log=True, verbose=False)
            pot_distance = ot.gromov.gromov_wasserstein2(C1, C2, a, b, 'square_loss', verbose=False)
        elif alpha == 0.0:
            T_pot = ot.emd(a, b, M)
            log_pot = {'niter': 1}
            pot_distance = np.sum(T_pot * M)
        else:
            T_pot, log_pot = ot.gromov.fused_gromov_wasserstein(M, C1, C2, a, b, 'square_loss', alpha=alpha, log=True, verbose=False)
            pot_distance = ot.gromov.fused_gromov_wasserstein2(M, C1, C2, a, b, 'square_loss', alpha=alpha, verbose=False)
        
        pot_time = time.time() - start_time
        
        # POT_GPU
        start_time = time.time()
        if alpha == 1.0:
            T_gpu, log_gpu = pot_gpu.gromov_wasserstein(C1_torch, C2_torch, a_torch, b_torch, log=True)
        else:
            T_gpu, log_gpu = pot_gpu.fused_gromov_wasserstein(M_torch, C1_torch, C2_torch, a_torch, b_torch, 
                                                             alpha=alpha, log=True)
        
        gpu_time = time.time() - start_time
        gpu_distance = log_gpu['fgw_dist']
        
        # Analyse des résultats
        diff = abs(pot_distance - gpu_distance)
        rel_diff = diff / abs(pot_distance) * 100 if pot_distance != 0 else 0
        speedup = pot_time / gpu_time if gpu_time > 0 else float('inf')
        
        # Erreurs marginales
        pot_err1 = np.max(np.abs(T_pot.sum(1) - a))
        pot_err2 = np.max(np.abs(T_pot.sum(0) - b))
        gpu_err1 = torch.max(torch.abs(T_gpu.sum(1) - a_torch)).item()
        gpu_err2 = torch.max(torch.abs(T_gpu.sum(0) - b_torch)).item()
        
        # Plan de transport
        T_pot_torch = torch.from_numpy(T_pot).to(device).type(dtype)
        transport_diff = torch.norm(T_gpu - T_pot_torch).item()
        transport_rel_diff = transport_diff / torch.norm(T_pot_torch).item() * 100
        
        # Évaluation de la qualité
        if rel_diff < 0.1:
            quality = "🟢 EXCELLENTE"
        elif rel_diff < 1.0:
            quality = "🟡 TRÈS BONNE"
        elif rel_diff < 5.0:
            quality = "🟠 BONNE"
        else:
            quality = "🔴 À AMÉLIORER"
        
        # Affichage des résultats
        print(f"⏱️  POT Original: {pot_time:.4f}s, distance: {pot_distance:.8f}")
        print(f"⏱️  POT GPU: {gpu_time:.4f}s, distance: {gpu_distance:.8f}")
        print(f"📈 Speedup: {speedup:.2f}x")
        print(f"📊 Différence: {diff:.8f} ({rel_diff:.2f}%)")
        print(f"🎯 Qualité: {quality}")
        print(f"🔍 Contraintes marginales POT: {pot_err1:.2e}, {pot_err2:.2e}")
        print(f"🔍 Contraintes marginales GPU: {gpu_err1:.2e}, {gpu_err2:.2e}")
        print(f"📋 Itérations POT: {log_pot.get('niter', 'N/A')}")
        print(f"📋 Itérations GPU: {log_gpu.get('niter', 'N/A')}")
        print(f"🗂️  Plan de transport diff: {transport_diff:.6f} ({transport_rel_diff:.2f}%)")
        
        # Stockage des résultats
        results.append({
            'alpha': alpha,
            'description': description,
            'rel_diff': rel_diff,
            'speedup': speedup,
            'quality': quality,
            'gpu_time': gpu_time,
            'pot_time': pot_time
        })
    
    # Résumé final
    print(f"\n" + "="*80)
    print("📋 RÉSUMÉ FINAL")
    print("="*80)
    
    excellent_count = sum(1 for r in results if r['rel_diff'] < 0.1)
    good_count = sum(1 for r in results if r['rel_diff'] < 1.0)
    acceptable_count = sum(1 for r in results if r['rel_diff'] < 5.0)
    
    avg_speedup = np.mean([r['speedup'] for r in results])
    avg_rel_diff = np.mean([r['rel_diff'] for r in results])
    
    print(f"✅ Tests réussis avec excellente précision: {excellent_count}/{len(results)}")
    print(f"✅ Tests réussis avec bonne précision: {good_count}/{len(results)}")
    print(f"✅ Tests réussis avec précision acceptable: {acceptable_count}/{len(results)}")
    print(f"⚡ Speedup moyen: {avg_speedup:.2f}x")
    print(f"📊 Erreur relative moyenne: {avg_rel_diff:.2f}%")
    
    # Conclusion
    if excellent_count == len(results):
        conclusion = "🎉 BIBLIOTHÈQUE PRÊTE POUR PRODUCTION!"
    elif good_count == len(results):
        conclusion = "✅ BIBLIOTHÈQUE VALIDÉE - Excellente qualité"
    elif acceptable_count == len(results):
        conclusion = "✅ BIBLIOTHÈQUE FONCTIONNELLE - Qualité acceptable"
    else:
        conclusion = "⚠️  BIBLIOTHÈQUE À OPTIMISER"
    
    print(f"\n{conclusion}")
    print("="*80)
    
    return results


def performance_benchmark():
    """
    Benchmark de performance sur des tailles variées.
    """
    print(f"\n" + "="*80)
    print("⚡ BENCHMARK DE PERFORMANCE")
    print("="*80)
    
    sizes = [(10, 12), (20, 25), (50, 60)]
    alpha = 0.5
    
    for n1, n2 in sizes:
        print(f"\n📏 Taille: {n1}x{n2}")
        print("-" * 40)
        
        # Données
        np.random.seed(42)
        torch.manual_seed(42)
        
        a = np.random.rand(n1)
        a = a / a.sum()
        b = np.random.rand(n2)
        b = b / b.sum()
        
        C1 = np.random.rand(n1, n1)
        C1 = (C1 + C1.T) / 2
        
        C2 = np.random.rand(n2, n2)
        C2 = (C2 + C2.T) / 2
        
        M = np.random.rand(n1, n2)
        
        # Conversion PyTorch
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        dtype = torch.float64
        
        M_torch = torch.from_numpy(M).to(device).type(dtype)
        C1_torch = torch.from_numpy(C1).to(device).type(dtype)
        C2_torch = torch.from_numpy(C2).to(device).type(dtype)
        a_torch = torch.from_numpy(a).to(device).type(dtype)
        b_torch = torch.from_numpy(b).to(device).type(dtype)
        
        # POT
        start_time = time.time()
        pot_distance = ot.gromov.fused_gromov_wasserstein2(M, C1, C2, a, b, 'square_loss', alpha=alpha, verbose=False)
        pot_time = time.time() - start_time
        
        # POT_GPU
        start_time = time.time()
        gpu_distance = pot_gpu.fused_gromov_wasserstein2(M_torch, C1_torch, C2_torch, a_torch, b_torch, alpha=alpha)
        gpu_time = time.time() - start_time
        
        # Résultats
        speedup = pot_time / gpu_time if gpu_time > 0 else float('inf')
        rel_diff = abs(pot_distance - gpu_distance) / abs(pot_distance) * 100
        
        print(f"⏱️  POT: {pot_time:.4f}s")
        print(f"⏱️  POT_GPU: {gpu_time:.4f}s")
        print(f"📈 Speedup: {speedup:.2f}x")
        print(f"📊 Précision: {rel_diff:.2f}%")


if __name__ == "__main__":
    # Test de validation
    test_results = test_pot_gpu_library()
    
    # Benchmark de performance
    performance_benchmark()
    
    print(f"\n🎯 VALIDATION TERMINÉE")
    print("="*80)
