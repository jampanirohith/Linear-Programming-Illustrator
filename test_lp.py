# test_lp.py
import numpy as np
from solver import LPSolver
from examples import ExampleProblems

def test_example1():
    """Test simple 2D problem"""
    prob = ExampleProblems.example1_simple_2d()
    solver = LPSolver(prob['c'], prob['A_ub'], prob['b_ub'])
    sol = solver.get_solution()
    
    print(f"Solution: {sol['x']}")
    print(f"Objective: {sol['objective_value']:.2f}")
    assert sol['success'], "Solver failed"
    print("✓ Test passed")

if __name__ == "__main__":
    test_example1()