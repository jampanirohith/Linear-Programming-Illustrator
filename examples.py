import numpy as np

class ExampleProblems:
    """Collection of example LP problems"""
    
    @staticmethod
    def example1_simple_2d():
        """Simple 2D problem"""
        c = [3, 2]  # Maximize 3x + 2y (negate for minimization)
        A_ub = [
            [1, 1],      # x + y ≤ 4
            [2, 1],      # 2x + y ≤ 7
        ]
        b_ub = [4, 7]
        
        return {
            'name': 'Simple 2D Problem',
            'c': c,
            'A_ub': A_ub,
            'b_ub': b_ub,
            'description': 'Maximize 3x + 2y subject to x+y≤4, 2x+y≤7',
            'problem_type': 'maximization'  # ← ADDED THIS LINE
        }
    
    @staticmethod
    def example2_diet_problem():
        """Classic diet optimization problem"""
        # Minimize cost of diet meeting nutritional requirements
        c = [1.0, 0.5]  # Cost per unit of food A, B
        A_ub = [
            [-5, -3],    # Protein requirement (negate for ≤)
            [-2, -4],    # Calcium requirement
        ]
        b_ub = [-20, -16]  # Minimum requirements
        
        return {
            'name': 'Diet Problem',
            'c': c,
            'A_ub': A_ub,
            'b_ub': b_ub,
            'description': 'Minimize cost meeting nutrition constraints',
            'problem_type': 'minimization'  # ← ADDED THIS LINE
        }
    
    @staticmethod
    def example3_production():
        """Production optimization"""
        c = [-40, -30]  # Profit per unit (negate for minimization)
        A_ub = [
            [2, 1],      # Labor constraint
            [1, 2],      # Material constraint
        ]
        b_ub = [100, 80]
        
        return {
            'name': 'Production Problem',
            'c': c,
            'A_ub': A_ub,
            'b_ub': b_ub,
            'description': 'Maximize profit with resource constraints',
            'problem_type': 'maximization'  # ← ADDED THIS LINE
        }