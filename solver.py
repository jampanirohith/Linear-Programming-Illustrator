import numpy as np
from dataclasses import dataclass
from typing import List, Tuple

@dataclass
class LinearProgram:
    """Represents a linear programming problem"""
    
    def __init__(self, c, A_ub, b_ub, A_eq=None, b_eq=None):
        """
        c: Objective function coefficients (minimize c^T x)
        A_ub: Inequality constraint matrix (A_ub @ x <= b_ub)
        b_ub: Inequality constraint RHS
        A_eq: Equality constraint matrix (optional)
        b_eq: Equality constraint RHS (optional)
        """
        self.c = np.array(c, dtype=float)
        self.A_ub = np.array(A_ub, dtype=float)
        self.b_ub = np.array(b_ub, dtype=float)
        self.A_eq = A_eq
        self.b_eq = b_eq
        self.n_vars = len(c)
        self.n_constraints = len(b_ub)
        
    def validate(self):
        """Check problem structure validity"""
        assert self.A_ub.shape[0] == self.b_ub.shape[0], "Constraint dimensions mismatch"
        assert self.A_ub.shape[1] == self.n_vars, "Variable dimensions mismatch"
        print("✓ Problem structure validated")


from scipy.optimize import linprog
import numpy as np

class LPSolver:
    """Wrapper for LP solving using scipy"""
    
    def __init__(self, c, A_ub, b_ub, A_eq=None, b_eq=None):
        self.c = np.array(c, dtype=float)
        self.A_ub = np.array(A_ub, dtype=float) if A_ub is not None else None
        self.b_ub = np.array(b_ub, dtype=float) if b_ub is not None else None
        self.A_eq = A_eq
        self.b_eq = b_eq
        self.result = None
        
    def solve(self):
        """Solve using scipy.linprog"""
        self.result = linprog(
            self.c,
            A_ub=self.A_ub,
            b_ub=self.b_ub,
            A_eq=self.A_eq,
            b_eq=self.b_eq,
            bounds=(0, None),
            method='highs'
        )
        return self.result
    
    def get_solution(self):
        """Return optimal solution"""
        if self.result is None:
            self.solve()
        return {
            'x': self.result.x,
            'objective_value': self.result.fun,
            'success': self.result.success,
            'message': self.result.message
        }