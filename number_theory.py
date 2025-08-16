"""
Number theory utilities for Liouville function prediction.
"""

import numpy as np
from typing import List, Tuple, Dict
from functools import lru_cache
import math


class NumberTheory:
    """Utilities for number-theoretic computations."""
    
    def __init__(self, max_n: int = 2_000_000):
        """Initialize with precomputed primes up to sqrt(max_n)."""
        self.max_n = max_n
        self.primes = self._sieve_of_eratosthenes(int(math.sqrt(max_n)) + 1)
        self._liouville_cache = {}
        
    def _sieve_of_eratosthenes(self, limit: int) -> List[int]:
        """Generate all primes up to limit using Sieve of Eratosthenes."""
        is_prime = [True] * (limit + 1)
        is_prime[0] = is_prime[1] = False
        
        for i in range(2, int(math.sqrt(limit)) + 1):
            if is_prime[i]:
                for j in range(i * i, limit + 1, i):
                    is_prime[j] = False
                    
        return [i for i in range(2, limit + 1) if is_prime[i]]
    
    @lru_cache(maxsize=100000)
    def prime_factorization(self, n: int) -> Dict[int, int]:
        """Return prime factorization as {prime: exponent}."""
        if n <= 1:
            return {}
            
        factors = {}
        temp_n = n
        
        # Check small primes
        for p in self.primes:
            if p * p > temp_n:
                break
            while temp_n % p == 0:
                factors[p] = factors.get(p, 0) + 1
                temp_n //= p
                
        # If temp_n > 1, it's a prime factor
        if temp_n > 1:
            factors[temp_n] = 1
            
        return factors
    
    def omega(self, n: int) -> int:
        """Count total number of prime factors (with multiplicity)."""
        if n <= 1:
            return 0
        return sum(self.prime_factorization(n).values())
    
    def liouville(self, n: int) -> int:
        """
        Compute Liouville function λ(n).
        λ(n) = (-1)^Ω(n) where Ω(n) is the number of prime factors with multiplicity.
        """
        if n <= 0:
            return 0
        if n == 1:
            return 1
            
        if n in self._liouville_cache:
            return self._liouville_cache[n]
            
        omega_n = self.omega(n)
        result = 1 if omega_n % 2 == 0 else -1
        self._liouville_cache[n] = result
        return result
    
    def liouville_array(self, start: int, end: int) -> np.ndarray:
        """Compute Liouville function for range [start, end)."""
        return np.array([self.liouville(n) for n in range(start, end)])
    
    def is_divisible_by_small_prime(self, n: int, bound: int = 29) -> bool:
        """Check if n is divisible by any prime <= bound."""
        for p in self.primes:
            if p > bound:
                break
            if n % p == 0:
                return True
        return False
    
    def factor_indicator(self, n: int, bound: int = 29) -> int:
        """
        Factor Ulam indicator: 0 if divisible by prime <= bound, else 1.
        """
        return 0 if self.is_divisible_by_small_prime(n, bound) else 1
    
    def compute_difference(self, n: int, bound: int = 29) -> int:
        """
        Compute difference D = L - F where:
        L = (liouville(n) + 1) / 2  (maps -1 -> 0, +1 -> 1)
        F = factor_indicator(n, bound)
        D ∈ {-1, 0, +1}
        """
        liouville_val = self.liouville(n)
        L = 0 if liouville_val == -1 else 1
        F = self.factor_indicator(n, bound)
        return L - F


# Precompute for common usage
_default_nt = None

def get_number_theory(max_n: int = 2_000_000) -> NumberTheory:
    """Get or create a NumberTheory instance."""
    global _default_nt
    if _default_nt is None or _default_nt.max_n < max_n:
        _default_nt = NumberTheory(max_n)
    return _default_nt 