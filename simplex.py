import numpy as np

class SimplexSolver:
    """Implements the simplex algorithm"""
    
    def __init__(self, c, A_ub, b_ub):
        self.c_original = np.array(c, dtype=float)
        self.A_original = np.array(A_ub, dtype=float)
        self.b_original = np.array(b_ub, dtype=float)
        
        self.history = []  # Track algorithm progression
        self.vertices_visited = []
        
    def convert_to_standard_form(self):
        """Convert inequalities to equalities using slack variables"""
        m, n = self.A_original.shape
        
        # Add slack variables
        self.A = np.hstack([self.A_original, np.eye(m)])
        self.b = self.b_original.copy()
        self.c = np.hstack([self.c_original, np.zeros(m)])
        
        return self.A, self.b, self.c
    
    def find_entering_variable(self, c_reduced):
        """Find variable with most negative reduced cost"""
        neg_indices = np.where(c_reduced < -1e-10)[0]
        if len(neg_indices) == 0:
            return None
        return neg_indices[np.argmin(c_reduced[neg_indices])]
    
    def find_leaving_variable(self, entering_col, A_basis, b_basis):
        """Find variable to leave using minimum ratio test"""
        ratios = []
        for i in range(len(b_basis)):
            if A_basis[i, entering_col] > 1e-10:
                ratios.append((b_basis[i] / A_basis[i, entering_col], i))
        
        if not ratios:
            return None  # Unbounded
        return min(ratios)[1]
    
    def solve(self, max_iterations=100):
        """Execute simplex algorithm"""
        self.convert_to_standard_form()
        
        basis = list(range(len(self.b_original), len(self.b_original) + len(self.b_original)))
        iteration = 0
        
        while iteration < max_iterations:
            # Calculate reduced costs
            c_basis = self.c[basis]
            A_basis = self.A[:, basis]
            b_basis = self.b.copy()
            
            # Pricing: find entering variable
            entering = self.find_entering_variable(self.c - np.dot(c_basis, np.linalg.inv(A_basis)) @ self.A)
            
            if entering is None:
                break  # Optimal solution found
            
            # Ratio test: find leaving variable
            leaving_idx = self.find_leaving_variable(entering, A_basis, b_basis)
            
            if leaving_idx is None:
                return None  # Unbounded problem
            
            # Update basis
            basis[leaving_idx] = entering
            iteration += 1
            
            self.history.append({
                'iteration': iteration,
                'basis': basis.copy(),
                'objective_value': np.dot(self.c_original[:len(self.c_original)], 
                                         self._extract_solution(basis))
            })
        
        return self._extract_solution(basis)
    
    def _extract_solution(self, basis):
        """Extract x values from basis"""
        x = np.zeros(len(self.c_original))
        for i, var_idx in enumerate(basis[:len(self.b_original)]):
            if var_idx < len(self.c_original):
                x[var_idx] = self.b[i]
        return x